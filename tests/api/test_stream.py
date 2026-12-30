"""Unit and integration tests for POST /stream, quota checks, ownership, and usage tracking."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql

from apps.api.auth import AuthError, auth_error_handler
from apps.api.auth.security import create_access_token
from apps.api.config import config
from apps.api.database.setup import get_session
from apps.api.database.tables import Threads, UsageEvents, User
from apps.api.main import app as main_app
from apps.api.main import internal_server_error_handler
from apps.api.stream import stream_router
from apps.api.stream.router import (
    GENERIC_STREAM_ERROR_MESSAGE,
    _extract_tokens_from_checkpoint,
    stream_workflow,
)


class _FakeResult:
    def __init__(self, rows: list[object]) -> None:
        self._rows = rows

    def one(self) -> object:
        assert len(self._rows) == 1
        return self._rows[0]

    def one_or_none(self) -> object | None:
        return self._rows[0] if self._rows else None

    def scalar_one_or_none(self) -> object | None:
        return self._rows[0] if self._rows else None


class _FakeAsyncSession:
    """In-memory async session stub for User, Threads, and UsageEvents queries."""

    def __init__(self) -> None:
        self.users: dict[str, User] = {}
        self.threads: dict[str, Threads] = {}
        self.usage_events: list[UsageEvents] = []
        self.committed = False
        self.rolled_back = False
        self.closed = False
        self.last_insert_sql: str | None = None
        self.last_update_sql: str | None = None
        self.events_log: list[str] = []
        # Optional hook called during ON CONFLICT insert to simulate concurrent creation.
        self.on_thread_insert_race: tuple[str, str] | None = None

    def add(self, obj: object) -> None:
        if isinstance(obj, UsageEvents):
            self.usage_events.append(obj)
            self.events_log.append("usage_recorded")

    async def execute(self, stmt) -> _FakeResult:  # type: ignore[no-untyped-def]
        if getattr(stmt, "is_insert", False):
            compiled = stmt.compile(dialect=postgresql.dialect())
            self.last_insert_sql = str(compiled)
            params = compiled.params
            tid = params["thread_id"]
            uid = params["user_id"]
            title = params["title"]

            if self.on_thread_insert_race is not None:
                race_tid, race_uid = self.on_thread_insert_race
                if race_tid not in self.threads:
                    self.threads[race_tid] = Threads(
                        thread_id=race_tid,
                        user_id=race_uid,
                        title="Concurrent winner",
                        created_at=datetime.now(UTC),
                        updated_at=datetime.now(UTC),
                    )
                self.on_thread_insert_race = None

            if tid not in self.threads:
                now = datetime.now(UTC)
                self.threads[tid] = Threads(
                    thread_id=tid,
                    user_id=uid,
                    title=title,
                    created_at=now,
                    updated_at=now,
                )
            return _FakeResult([])

        if getattr(stmt, "is_update", False):
            compiled = stmt.compile(dialect=postgresql.dialect())
            self.last_update_sql = str(compiled)
            tid = compiled.params.get("thread_id_1")
            if tid in self.threads:
                self.threads[tid].updated_at = datetime.now(UTC)
            self.events_log.append("thread_updated_at_set")
            return _FakeResult([])

        col_desc = stmt.column_descriptions[0]
        entity = col_desc.get("entity")
        expr = col_desc.get("expr")

        if entity is User:
            user_id = stmt._where_criteria[0].right.value
            user = self.users.get(user_id)
            return _FakeResult([user] if user is not None else [])

        if col_desc.get("name") == "input_used":
            criteria = list(stmt._where_criteria)
            user_id = criteria[0].right.value
            window_start = criteria[1].right.value
            in_total = sum(
                ev.input_token_count
                for ev in self.usage_events
                if ev.user_id == user_id and ev.created_at >= window_start
            )
            out_total = sum(
                ev.output_token_count
                for ev in self.usage_events
                if ev.user_id == user_id and ev.created_at >= window_start
            )
            return _FakeResult(
                [SimpleNamespace(input_used=in_total, output_used=out_total)]
            )

        if expr is Threads.user_id:
            thread_id = stmt._where_criteria[0].right.value
            thread = self.threads.get(thread_id)
            return _FakeResult([thread.user_id] if thread is not None else [])

        raise AssertionError(f"Unsupported statement in fake session: {stmt}")

    async def commit(self) -> None:
        self.committed = True
        self.events_log.append("session_committed")

    async def rollback(self) -> None:
        self.rolled_back = True

    async def close(self) -> None:
        self.closed = True
        self.events_log.append("session_closed")


class _FakeSessionContext:
    def __init__(self, session: _FakeAsyncSession) -> None:
        self._session = session

    async def __aenter__(self) -> _FakeAsyncSession:
        return self._session

    async def __aexit__(self, *_args) -> None:
        await self._session.close()


def _make_app(fake_session: _FakeAsyncSession) -> FastAPI:
    app = FastAPI()
    app.add_exception_handler(AuthError, auth_error_handler)
    app.add_exception_handler(Exception, internal_server_error_handler)
    app.include_router(stream_router)

    async def _override_session():
        yield fake_session

    app.dependency_overrides[get_session] = _override_session
    return app


def _seed_user(session: _FakeAsyncSession, user_id: str | None = None) -> User:
    uid = user_id or str(uuid4())
    user = User(
        user_id=uid,
        user_name="tester",
        email=f"{uid}@example.com",
        password_hash="hashed",
        google_sub=None,
    )
    session.users[uid] = user
    return user


def _seed_thread(
    session: _FakeAsyncSession,
    user_id: str,
    thread_id: str | None = None,
    title: str = "Existing thread",
    updated_at: datetime | None = None,
) -> Threads:
    tid = thread_id or str(uuid4())
    ts = updated_at or datetime(2026, 12, 20, 10, 0, tzinfo=UTC)
    thread = Threads(
        thread_id=tid,
        user_id=user_id,
        title=title,
        created_at=ts,
        updated_at=ts,
    )
    session.threads[tid] = thread
    return thread


def _seed_usage(
    session: _FakeAsyncSession,
    user_id: str,
    thread_id: str,
    in_tokens: int,
    out_tokens: int,
    created_at: datetime | None = None,
) -> UsageEvents:
    ev = UsageEvents(
        usage_event_id=str(uuid4()),
        user_id=user_id,
        thread_id=thread_id,
        input_token_count=in_tokens,
        output_token_count=out_tokens,
        created_at=created_at or datetime.now(UTC),
    )
    session.usage_events.append(ev)
    return ev


def _auth_cookies(user: User) -> dict[str, str]:
    token = create_access_token(user.user_id, uuid4())
    return {config.auth.cookie_name: token}


def _parse_sse_events(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_raw = line[len("data: ") :]
        if event_name:
            events.append((event_name, json.loads(data_raw)))
    return events


def _make_checkpoint(in_tokens: int, out_tokens: int):
    return SimpleNamespace(
        checkpoint={
            "channel_values": {
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
            }
        }
    )


def _mock_workflow(
    *,
    before_tuple=None,
    after_tuple=None,
    stream_items: list[tuple[str, object]] | None = None,
    final_state: dict | None = None,
    astream_error: Exception | None = None,
    aget_tuple_error: Exception | None = None,
    session_for_ordering: _FakeAsyncSession | None = None,
):
    stats = {
        "connections": 0,
        "astream_calls": 0,
        "aget_tuple_calls": 0,
        "captured_states": [],
    }

    class _FakeCheckpointer:
        async def aget_tuple(self, _cfg):  # type: ignore[no-untyped-def]
            stats["aget_tuple_calls"] += 1
            if aget_tuple_error is not None:
                raise aget_tuple_error
            if stats["connections"] == 1:
                return before_tuple
            return after_tuple

    class _FakeWorkflow:
        async def astream(self, state, _cfg, stream_mode=None):  # type: ignore[no-untyped-def]
            stats["astream_calls"] += 1
            stats["captured_states"].append(state)
            if session_for_ordering is not None:
                assert session_for_ordering.closed is True
                session_for_ordering.events_log.append("workflow_started")
            for item in stream_items or []:
                yield item
            if astream_error is not None:
                raise astream_error

        async def aget_state(self, config):  # type: ignore[no-untyped-def]
            return SimpleNamespace(values=final_state or {})

    @asynccontextmanager
    async def _fake_get_workflow():
        stats["connections"] += 1
        yield _FakeWorkflow(), _FakeCheckpointer()

    return _fake_get_workflow, stats


class TestRouteRegistration:
    def test_old_get_rag_stream_is_removed(self) -> None:
        paths = main_app.openapi()["paths"]
        assert "/rag/stream" not in paths
        assert "/stream" in paths
        assert "post" in paths["/stream"]


class TestAuthAndValidation:
    def test_missing_cookie_returns_401(self) -> None:
        session = _FakeAsyncSession()
        client = TestClient(_make_app(session))

        resp = client.post(
            "/stream",
            json={"thread_id": str(uuid4()), "query": "What is Article 14?"},
        )
        assert resp.status_code == 401

    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"thread_id": str(uuid4())},
            {"query": "What is Article 14?"},
            {"thread_id": "not-a-uuid", "query": "What is Article 14?"},
            {"thread_id": str(uuid4()), "query": ""},
            {"thread_id": str(uuid4()), "query": "   \n\t  "},
        ],
    )
    def test_invalid_body_returns_422(self, payload: dict) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        client = TestClient(_make_app(session))

        resp = client.post("/stream", json=payload, cookies=_auth_cookies(user))
        assert resp.status_code == 422


class TestUsageLimits:
    def test_input_usage_exceeding_limit_returns_429(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)
        _seed_usage(
            session,
            user.user_id,
            thread.thread_id,
            in_tokens=config.usage.input_token_limit + 1,
            out_tokens=0,
        )
        client = TestClient(_make_app(session))

        resp = client.post(
            "/stream",
            json={"thread_id": thread.thread_id, "query": "Hello"},
            cookies=_auth_cookies(user),
        )
        assert resp.status_code == 429
        assert session.closed is True

    def test_output_usage_exceeding_limit_returns_429(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)
        _seed_usage(
            session,
            user.user_id,
            thread.thread_id,
            in_tokens=0,
            out_tokens=config.usage.output_token_limit + 1,
        )
        client = TestClient(_make_app(session))

        resp = client.post(
            "/stream",
            json={"thread_id": thread.thread_id, "query": "Hello"},
            cookies=_auth_cookies(user),
        )
        assert resp.status_code == 429
        assert session.closed is True

    def test_old_usage_outside_window_is_ignored(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)
        _seed_usage(
            session,
            user.user_id,
            thread.thread_id,
            in_tokens=config.usage.input_token_limit + 500,
            out_tokens=config.usage.output_token_limit + 500,
            created_at=datetime.now(UTC)
            - timedelta(hours=config.usage.window_hours, minutes=1),
        )
        fake_wf, _ = _mock_workflow(
            before_tuple=_make_checkpoint(10, 5),
            final_state={
                "generated_response": "Answer",
                "input_tokens": 30,
                "output_tokens": 15,
            },
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.router.get_workflow", fake_wf),
            patch(
                "apps.api.stream.router.SessionLocal",
                lambda: _FakeSessionContext(session),
            ),
        ):
            resp = client.post(
                "/stream",
                json={"thread_id": thread.thread_id, "query": "Hello"},
                cookies=_auth_cookies(user),
            )
        assert resp.status_code == 200


class TestThreadOwnershipAndCreation:
    def test_thread_owned_by_other_user_returns_404(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        other = _seed_user(session)
        other_thread = _seed_thread(session, other.user_id)
        fake_wf, stats = _mock_workflow()
        client = TestClient(_make_app(session))

        with patch("apps.api.stream.router.get_workflow", fake_wf):
            resp = client.post(
                "/stream",
                json={"thread_id": other_thread.thread_id, "query": "Hijack"},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 404
        assert stats["connections"] == 0
        assert session.closed is True

    def test_no_row_but_checkpoint_exists_returns_404(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        orphan_tid = str(uuid4())
        fake_wf, stats = _mock_workflow(before_tuple=_make_checkpoint(10, 5))
        client = TestClient(_make_app(session))

        with patch("apps.api.stream.router.get_workflow", fake_wf):
            resp = client.post(
                "/stream",
                json={"thread_id": orphan_tid, "query": "Take over"},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 404
        assert orphan_tid not in session.threads
        assert stats["astream_calls"] == 0
        assert session.closed is True

    def test_new_thread_is_created_with_truncated_query_title(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        new_tid = str(uuid4())
        long_query = "Explain Article 21 of the Indian Constitution in great detail please"
        expected_title = long_query[: config.usage.thread_title_length]

        fake_wf, stats = _mock_workflow(
            before_tuple=None,
            final_state={
                "generated_response": "Right to life.",
                "input_tokens": 100,
                "output_tokens": 40,
            },
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.router.get_workflow", fake_wf),
            patch(
                "apps.api.stream.router.SessionLocal",
                lambda: _FakeSessionContext(session),
            ),
        ):
            resp = client.post(
                "/stream",
                json={"thread_id": new_tid, "query": long_query},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 200
        assert new_tid in session.threads
        assert session.threads[new_tid].user_id == user.user_id
        assert session.threads[new_tid].title == expected_title
        assert session.last_insert_sql is not None
        assert "on conflict (thread_id) do nothing" in session.last_insert_sql.lower()
        assert stats["astream_calls"] == 1

    def test_concurrent_create_race_recheck_other_owner_returns_404(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        other = _seed_user(session)
        new_tid = str(uuid4())
        session.on_thread_insert_race = (new_tid, other.user_id)

        fake_wf, stats = _mock_workflow(before_tuple=None)
        client = TestClient(_make_app(session))

        with patch("apps.api.stream.router.get_workflow", fake_wf):
            resp = client.post(
                "/stream",
                json={"thread_id": new_tid, "query": "Race query"},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 404
        assert session.threads[new_tid].user_id == other.user_id
        assert stats["astream_calls"] == 0

    def test_concurrent_create_race_recheck_same_owner_succeeds(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        new_tid = str(uuid4())
        session.on_thread_insert_race = (new_tid, user.user_id)

        fake_wf, stats = _mock_workflow(
            before_tuple=None,
            final_state={
                "generated_response": "OK",
                "input_tokens": 12,
                "output_tokens": 6,
            },
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.router.get_workflow", fake_wf),
            patch(
                "apps.api.stream.router.SessionLocal",
                lambda: _FakeSessionContext(session),
            ),
        ):
            resp = client.post(
                "/stream",
                json={"thread_id": new_tid, "query": "Race query"},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 200
        assert stats["astream_calls"] == 1


class TestStreamingAndUsageRecording:
    def test_normal_run_closes_session_before_stream_records_delta_and_updates_timestamp(
        self,
    ) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        old_ts = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
        thread = _seed_thread(session, user.user_id, updated_at=old_ts)

        fake_wf, _ = _mock_workflow(
            before_tuple=_make_checkpoint(100, 50),
            stream_items=[
                ("updates", {"retrieval_decider_node": {"retrieval_required": "None"}})
            ],
            final_state={
                "generated_response": "Article 14 guarantees equality.",
                "input_tokens": 175,
                "output_tokens": 80,
                "retrieval_required": "None",
            },
            session_for_ordering=session,
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.router.get_workflow", fake_wf),
            patch(
                "apps.api.stream.router.SessionLocal",
                lambda: _FakeSessionContext(session),
            ),
        ):
            resp = client.post(
                "/stream",
                json={"thread_id": thread.thread_id, "query": "Article 14"},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        assert [name for name, _ in events] == ["node_complete", "done"]
        assert events[1][1]["response"] == "Article 14 guarantees equality."

        # Delta stored in usage_events must be after - before.
        assert len(session.usage_events) == 1
        ev = session.usage_events[0]
        assert ev.user_id == user.user_id
        assert ev.thread_id == thread.thread_id
        assert ev.input_token_count == 75
        assert ev.output_token_count == 30

        # updated_at must be set explicitly via now().
        assert session.last_update_sql is not None
        assert "now()" in session.last_update_sql.lower()
        assert session.threads[thread.thread_id].updated_at > old_ts

        # Session closed before workflow started.
        assert session.events_log.index("session_closed") < session.events_log.index(
            "workflow_started"
        )

    def test_workflow_error_emits_generic_error_logs_real_error_and_records_usage_once(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)

        fake_wf, stats = _mock_workflow(
            before_tuple=_make_checkpoint(10, 5),
            after_tuple=_make_checkpoint(45, 20),
            stream_items=[
                ("updates", {"retrieval_decider_node": {"retrieval_required": "None"}})
            ],
            astream_error=RuntimeError("secret bedrock credentials leaked"),
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.router.get_workflow", fake_wf),
            patch(
                "apps.api.stream.router.SessionLocal",
                lambda: _FakeSessionContext(session),
            ),
        ):
            resp = client.post(
                "/stream",
                json={"thread_id": thread.thread_id, "query": "Boom"},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        assert [name for name, _ in events] == ["node_complete", "error"]
        assert events[1][1] == {"message": GENERIC_STREAM_ERROR_MESSAGE}
        assert "secret bedrock credentials" not in resp.text
        captured = capsys.readouterr()
        assert "secret bedrock credentials leaked" in captured.out

        # Used a new checkpointer connection in finally to read after totals.
        assert stats["connections"] == 2
        assert len(session.usage_events) == 1
        assert session.usage_events[0].input_token_count == 35
        assert session.usage_events[0].output_token_count == 15

    def test_client_disconnect_records_usage_once_over_new_connection(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)

        fake_wf, stats = _mock_workflow(
            before_tuple=_make_checkpoint(20, 10),
            after_tuple=_make_checkpoint(60, 25),
            stream_items=[
                ("updates", {"retrieval_decider_node": {"retrieval_required": "None"}}),
                ("updates", {"direct_generation_node": {}}),
            ],
        )

        async def _run() -> None:
            with (
                patch("apps.api.stream.router.get_workflow", fake_wf),
                patch(
                    "apps.api.stream.router.SessionLocal",
                    lambda: _FakeSessionContext(session),
                ),
            ):
                gen = stream_workflow(user.user_id, thread.thread_id, "Disconnect me")
                first = await gen.__anext__()
                assert "node_complete" in first
                await gen.aclose()

        asyncio.run(_run())

        assert stats["connections"] == 2
        assert len(session.usage_events) == 1
        assert session.usage_events[0].input_token_count == 40
        assert session.usage_events[0].output_token_count == 15
        assert session.last_update_sql is not None
        assert "now()" in session.last_update_sql.lower()

    def test_error_before_reading_before_totals_skips_usage_recording(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)

        fake_wf, stats = _mock_workflow(
            aget_tuple_error=RuntimeError("checkpointer unavailable")
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.router.get_workflow", fake_wf),
            patch(
                "apps.api.stream.router.SessionLocal",
                lambda: _FakeSessionContext(session),
            ),
        ):
            resp = client.post(
                "/stream",
                json={"thread_id": thread.thread_id, "query": "Fail early"},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        assert [name for name, _ in events] == ["error"]
        assert events[0][1] == {"message": GENERIC_STREAM_ERROR_MESSAGE}
        assert len(session.usage_events) == 0
        assert stats["connections"] == 1

    def test_extract_tokens_from_checkpoint_handles_missing_values(self) -> None:
        assert _extract_tokens_from_checkpoint(None) == (0, 0)
        assert _extract_tokens_from_checkpoint(SimpleNamespace(checkpoint={})) == (0, 0)
        assert _extract_tokens_from_checkpoint(_make_checkpoint(5, 9)) == (5, 9)

    @pytest.mark.parametrize(
        ("extra_payload", "expected"),
        [
            ({}, False),
            ({"verify_answer": False}, False),
            ({"verify_answer": True}, True),
        ],
    )
    def test_verify_answer_passed_to_workflow_state(
        self, extra_payload: dict, expected: bool
    ) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)

        fake_wf, stats = _mock_workflow(
            before_tuple=_make_checkpoint(10, 5),
            final_state={
                "generated_response": "Answer",
                "input_tokens": 20,
                "output_tokens": 10,
            },
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.router.get_workflow", fake_wf),
            patch(
                "apps.api.stream.router.SessionLocal",
                lambda: _FakeSessionContext(session),
            ),
        ):
            resp = client.post(
                "/stream",
                json={
                    "thread_id": thread.thread_id,
                    "query": "Article 14",
                    **extra_payload,
                },
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 200
        assert stats["captured_states"][0]["verify_answer"] is expected
