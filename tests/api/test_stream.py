"""Unit and integration tests for POST /stream, concurrency control, quota checks, and usage tracking."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError

from apps.api.auth import AuthError, auth_error_handler
from apps.api.auth.security import create_access_token
from apps.api.config import config
from apps.api.database.setup import get_session
from apps.api.database.tables import Run, RunStatus, Threads, UsageEvents, User
from apps.api.main import app as main_app
from apps.api.main import internal_server_error_handler
from apps.api.stream import stream_router
from apps.api.stream.service import (
    GENERIC_STREAM_ERROR_MESSAGE,
    QUOTA_EXCEEDED_MESSAGE,
    TIMEOUT_ERROR_MESSAGE,
    _extract_tokens_from_checkpoint,
    stream_workflow,
)


class _FakeResult:
    def __init__(self, rows: list[object]) -> None:
        self._rows = rows

    def one(self) -> object:
        assert len(self._rows) == 1
        return self._rows[0]

    def scalar_one(self) -> object:
        assert len(self._rows) == 1
        return self._rows[0]

    def one_or_none(self) -> object | None:
        return self._rows[0] if self._rows else None

    def scalar_one_or_none(self) -> object | None:
        return self._rows[0] if self._rows else None


class _FakeAsyncSession:
    """In-memory async session stub for User, Threads, UsageEvents, and Run queries."""

    def __init__(self) -> None:
        self.users: dict[str, User] = {}
        self.threads: dict[str, Threads] = {}
        self.runs: dict[str, Run] = {}
        self.usage_events: list[UsageEvents] = []
        self.pending_runs: list[Run] = []
        self.committed = False
        self.rolled_back = False
        self.closed = False
        self.last_insert_sql: str | None = None
        self.last_update_sql: str | None = None
        self.last_user_lock_sql: str | None = None
        self.cte_queries: list[dict] = []
        self.events_log: list[str] = []
        # Optional hook called during ON CONFLICT insert to simulate concurrent creation.
        self.on_thread_insert_race: tuple[str, str] | None = None

    def add(self, obj: object) -> None:
        if isinstance(obj, UsageEvents):
            self.usage_events.append(obj)
            self.events_log.append("usage_recorded")
        elif isinstance(obj, Run):
            self.pending_runs.append(obj)
            self.events_log.append("run_added")

    async def execute(self, stmt, params=None) -> _FakeResult:  # type: ignore[no-untyped-def]
        # SQLAlchemy Core data-modifying CTE for atomic per-node token insert + quota check.
        if getattr(stmt, "is_select", False):
            compiled_check = stmt.compile(dialect=postgresql.dialect())
            sql_text = str(compiled_check)
            if "with inserted as" in sql_text.lower():
                p = compiled_check.params
                ev = UsageEvents(
                    usage_event_id=p["param_1"],
                    user_id=p["param_2"],
                    thread_id=p["param_3"],
                    input_token_count=p["param_4"],
                    output_token_count=p["param_5"],
                    created_at=datetime.now(UTC),
                )
                self.usage_events.append(ev)
                window_start = p["created_at_1"]
                uid = p["user_id_1"]
                in_used = sum(
                    e.input_token_count
                    for e in self.usage_events
                    if e.user_id == uid and e.created_at >= window_start
                )
                out_used = sum(
                    e.output_token_count
                    for e in self.usage_events
                    if e.user_id == uid and e.created_at >= window_start
                )
                in_limit = p["input_used_1"]
                out_limit = p["output_used_1"]
                quota_exceeded = in_used >= in_limit or out_used >= out_limit
                self.cte_queries.append(
                    {
                        "in_tokens": p["param_4"],
                        "out_tokens": p["param_5"],
                        "in_used": in_used,
                        "out_used": out_used,
                        "quota_exceeded": quota_exceeded,
                    }
                )
                self.events_log.append("cte_usage_checked")
                return _FakeResult(
                    [
                        SimpleNamespace(
                            input_used=in_used,
                            output_used=out_used,
                            quota_exceeded=quota_exceeded,
                        )
                    ]
                )

        if getattr(stmt, "is_insert", False):
            compiled = stmt.compile(dialect=postgresql.dialect())
            self.last_insert_sql = str(compiled)
            p = compiled.params
            tid = p["thread_id"]
            uid = p["user_id"]
            title = p["title"]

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
            sql_str = str(compiled)
            table_name = getattr(stmt.table, "name", "")

            if table_name == "threads":
                self.last_update_sql = sql_str
                tid = compiled.params.get("thread_id_1")
                if tid in self.threads:
                    self.threads[tid].updated_at = datetime.now(UTC)
                self.events_log.append("thread_updated_at_set")
                return _FakeResult([])

            if table_name == "runs":
                p = compiled.params
                new_status = p.get("status")
                # Finalize run update (WHERE run_id = ... AND status = 'running')
                if "run_id_1" in p:
                    rid = p["run_id_1"]
                    run = self.runs.get(rid)
                    if run is not None and run.status == RunStatus.RUNNING:
                        run.status = new_status
                        run.finished_at = datetime.now(UTC)
                        self.events_log.append(f"run_finalized:{new_status}")
                    return _FakeResult([])

                # Stale run reaper update (WHERE user_id = ... AND status = 'running' AND started_at < now() - interval)
                uid = p.get("user_id_1")
                cutoff = datetime.now(UTC) - timedelta(
                    seconds=config.runs.stale_timeout_seconds
                )
                for run in self.runs.values():
                    if (
                        run.user_id == uid
                        and run.status == RunStatus.RUNNING
                        and run.started_at < cutoff
                    ):
                        run.status = new_status
                        run.finished_at = datetime.now(UTC)
                        self.events_log.append("stale_run_reaped")
                return _FakeResult([])

        col_desc = stmt.column_descriptions[0]
        entity = col_desc.get("entity")
        expr = col_desc.get("expr")

        if entity is User or expr is User.user_id:
            compiled = stmt.compile(dialect=postgresql.dialect())
            sql_str = str(compiled)
            if "for update" in sql_str.lower():
                self.last_user_lock_sql = sql_str
                self.events_log.append("user_locked_for_update")
            user_id = stmt._where_criteria[0].right.value
            user = self.users.get(user_id)
            if entity is User:
                return _FakeResult([user] if user is not None else [])
            return _FakeResult([user.user_id] if user is not None else [])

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

        if "count(" in str(expr).lower() and "runs.run_id" in str(expr).lower():
            criteria = list(stmt._where_criteria)
            user_id = criteria[0].right.value
            target_status = criteria[1].right.value
            count = sum(
                1
                for r in self.runs.values()
                if r.user_id == user_id and r.status == target_status
            )
            return _FakeResult([count])

        if expr is Threads.user_id:
            thread_id = stmt._where_criteria[0].right.value
            thread = self.threads.get(thread_id)
            return _FakeResult([thread.user_id] if thread is not None else [])

        raise AssertionError(f"Unsupported statement in fake session: {stmt}")

    async def commit(self) -> None:
        # Simulate PostgreSQL partial unique index uq_runs_thread_id_running.
        for run in list(self.pending_runs):
            if run.status == RunStatus.RUNNING:
                conflict = any(
                    existing.thread_id == run.thread_id
                    and existing.status == RunStatus.RUNNING
                    for existing in self.runs.values()
                )
                if conflict:
                    self.pending_runs.clear()
                    raise IntegrityError(
                        "INSERT INTO runs ...",
                        {},
                        Exception("duplicate key value violates unique constraint uq_runs_thread_id_running"),
                    )
        for run in self.pending_runs:
            if run.started_at is None:
                run.started_at = datetime.now(UTC)
            self.runs[run.run_id] = run
        self.pending_runs.clear()
        self.committed = True
        self.events_log.append("session_committed")

    async def rollback(self) -> None:
        self.pending_runs.clear()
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


def _seed_run(
    session: _FakeAsyncSession,
    user_id: str,
    thread_id: str,
    status: RunStatus = RunStatus.RUNNING,
    started_at: datetime | None = None,
) -> Run:
    run = Run(
        run_id=str(uuid4()),
        user_id=user_id,
        thread_id=thread_id,
        status=status,
        started_at=started_at or datetime.now(UTC),
        finished_at=None if status == RunStatus.RUNNING else datetime.now(UTC),
    )
    session.runs[run.run_id] = run
    return run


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
    stream_items: list[tuple[str, object]] | None = None,
    node_token_callbacks: list[tuple[int, int]] | None = None,
    final_state: dict | None = None,
    astream_error: Exception | None = None,
    aget_tuple_error: Exception | None = None,
    astream_delay_seconds: float = 0.0,
    session_for_ordering: _FakeAsyncSession | None = None,
):
    stats = {
        "connections": 0,
        "astream_calls": 0,
        "aget_tuple_calls": 0,
        "captured_states": [],
        "captured_configs": [],
        "nodes_executed_after_callback": 0,
    }

    class _FakeCheckpointer:
        async def aget_tuple(self, _cfg):  # type: ignore[no-untyped-def]
            stats["aget_tuple_calls"] += 1
            if aget_tuple_error is not None:
                raise aget_tuple_error
            return before_tuple

    class _FakeWorkflow:
        async def astream(self, state, cfg, stream_mode=None):  # type: ignore[no-untyped-def]
            stats["astream_calls"] += 1
            stats["captured_states"].append(state)
            stats["captured_configs"].append(cfg)
            if session_for_ordering is not None:
                assert session_for_ordering.closed is True
                session_for_ordering.events_log.append("workflow_started")
            if astream_delay_seconds > 0:
                await asyncio.sleep(astream_delay_seconds)
            cb = (cfg.get("configurable") or {}).get("on_tokens_used")
            for idx, item in enumerate(stream_items or []):
                yield item
                if (
                    node_token_callbacks is not None
                    and idx < len(node_token_callbacks)
                    and cb is not None
                ):
                    in_tok, out_tok = node_token_callbacks[idx]
                    await cb(in_tok, out_tok)
                    stats["nodes_executed_after_callback"] += 1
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


class TestConcurrencyAndAdmission:
    def test_same_thread_running_run_returns_409_via_unique_index(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)
        _seed_run(session, user.user_id, thread.thread_id, status=RunStatus.RUNNING)
        client = TestClient(_make_app(session))

        resp = client.post(
            "/stream",
            json={"thread_id": thread.thread_id, "query": "Second concurrent turn"},
            cookies=_auth_cookies(user),
        )
        assert resp.status_code == 409
        assert session.rolled_back is True
        assert session.closed is True
        assert session.last_user_lock_sql is not None
        assert "for update" in session.last_user_lock_sql.lower()

    def test_three_active_runs_for_user_returns_429(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        for _ in range(3):
            t = _seed_thread(session, user.user_id)
            _seed_run(session, user.user_id, t.thread_id, status=RunStatus.RUNNING)
        new_thread = _seed_thread(session, user.user_id)
        client = TestClient(_make_app(session))

        resp = client.post(
            "/stream",
            json={"thread_id": new_thread.thread_id, "query": "Fourth run"},
            cookies=_auth_cookies(user),
        )
        assert resp.status_code == 429
        assert resp.json()["detail"] == "Too many concurrent runs"
        assert session.closed is True

    def test_stale_run_older_than_6_minutes_is_marked_failed_and_unblocks_thread(
        self,
    ) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)
        stale_run = _seed_run(
            session,
            user.user_id,
            thread.thread_id,
            status=RunStatus.RUNNING,
            started_at=datetime.now(UTC) - timedelta(minutes=7),
        )
        fake_wf, _ = _mock_workflow(
            before_tuple=_make_checkpoint(10, 5),
            final_state={
                "generated_response": "Recovered!",
                "input_tokens": 20,
                "output_tokens": 10,
            },
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.service.get_workflow", fake_wf),
            patch(
                "apps.api.stream.service.SessionLocal",
                lambda: _FakeSessionContext(session),
            ),
        ):
            resp = client.post(
                "/stream",
                json={"thread_id": thread.thread_id, "query": "Retry after crash"},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 200
        assert stale_run.status == RunStatus.FAILED
        assert stale_run.finished_at is not None
        assert "stale_run_reaped" in session.events_log
        # New run was created and completed.
        assert len(session.runs) == 2
        new_runs = [r for rid, r in session.runs.items() if rid != stale_run.run_id]
        assert new_runs[0].status == RunStatus.COMPLETED
        assert new_runs[0].finished_at is not None

    def test_rejected_new_thread_does_not_create_orphan_thread_row(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        existing_thread = _seed_thread(session, user.user_id)
        _seed_usage(
            session,
            user.user_id,
            existing_thread.thread_id,
            in_tokens=config.usage.input_token_limit,
            out_tokens=0,
        )
        new_tid = str(uuid4())
        fake_wf, _ = _mock_workflow(before_tuple=None)
        client = TestClient(_make_app(session))

        with patch("apps.api.stream.service.get_workflow", fake_wf):
            resp = client.post(
                "/stream",
                json={"thread_id": new_tid, "query": "Should be rejected"},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 429
        assert new_tid not in session.threads
        assert len(session.runs) == 0


class TestUsageLimits:
    def test_input_usage_at_limit_returns_429(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)
        _seed_usage(
            session,
            user.user_id,
            thread.thread_id,
            in_tokens=config.usage.input_token_limit,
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
            patch("apps.api.stream.service.get_workflow", fake_wf),
            patch(
                "apps.api.stream.service.SessionLocal",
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

        with patch("apps.api.stream.service.get_workflow", fake_wf):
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

        with patch("apps.api.stream.service.get_workflow", fake_wf):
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
            patch("apps.api.stream.service.get_workflow", fake_wf),
            patch(
                "apps.api.stream.service.SessionLocal",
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

        with patch("apps.api.stream.service.get_workflow", fake_wf):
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
            patch("apps.api.stream.service.get_workflow", fake_wf),
            patch(
                "apps.api.stream.service.SessionLocal",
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


class TestStreamingQuotaTimeoutAndFinalization:
    def test_normal_run_closes_session_before_stream_records_per_node_and_completes_run(
        self,
    ) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        old_ts = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
        thread = _seed_thread(session, user.user_id, updated_at=old_ts)

        fake_wf, _ = _mock_workflow(
            before_tuple=_make_checkpoint(100, 50),
            stream_items=[
                ("updates", {"retrieval_decider_node": {"retrieval_required": "None"}}),
                ("updates", {"direct_generation_node": {}}),
            ],
            node_token_callbacks=[(25, 10), (50, 20)],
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
            patch("apps.api.stream.service.get_workflow", fake_wf),
            patch(
                "apps.api.stream.service.SessionLocal",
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
        assert [name for name, _ in events] == [
            "node_complete",
            "node_complete",
            "done",
        ]
        assert events[2][1]["response"] == "Article 14 guarantees equality."

        # Two CTE calls recorded (one per node) with NO end-of-stream double count.
        assert len(session.cte_queries) == 2
        assert len(session.usage_events) == 2
        assert sum(e.input_token_count for e in session.usage_events) == 75
        assert sum(e.output_token_count for e in session.usage_events) == 30

        # Run inserted, committed before workflow, and finalized as completed.
        assert len(session.runs) == 1
        run = next(iter(session.runs.values()))
        assert run.status == RunStatus.COMPLETED
        assert run.finished_at is not None

        # updated_at explicitly bumped with now().
        assert session.last_update_sql is not None
        assert "now()" in session.last_update_sql.lower()
        assert session.threads[thread.thread_id].updated_at > old_ts

        # Admission session closed before workflow started.
        assert session.events_log.index("session_closed") < session.events_log.index(
            "workflow_started"
        )

    def test_mid_run_quota_exceeded_stops_workflow_and_sets_quota_exceeded_status(
        self,
    ) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)
        _seed_usage(
            session,
            user.user_id,
            thread.thread_id,
            in_tokens=config.usage.input_token_limit - 10,
            out_tokens=0,
        )

        fake_wf, stats = _mock_workflow(
            before_tuple=_make_checkpoint(0, 0),
            stream_items=[
                ("updates", {"retrieval_decider_node": {"retrieval_required": "None"}}),
                ("updates", {"direct_generation_node": {}}),
            ],
            node_token_callbacks=[(25, 5), (50, 20)],
            final_state={"generated_response": "Should never finish"},
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.service.get_workflow", fake_wf),
            patch(
                "apps.api.stream.service.SessionLocal",
                lambda: _FakeSessionContext(session),
            ),
        ):
            resp = client.post(
                "/stream",
                json={"thread_id": thread.thread_id, "query": "Over quota"},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        assert events[-1] == ("error", {"message": QUOTA_EXCEEDED_MESSAGE})
        # Stopped immediately when first node's callback raised QuotaExceededError.
        assert stats["nodes_executed_after_callback"] == 0
        assert len(session.cte_queries) == 1
        assert session.cte_queries[0]["quota_exceeded"] is True

        run = next(iter(session.runs.values()))
        assert run.status == RunStatus.QUOTA_EXCEEDED
        assert run.finished_at is not None

    def test_timeout_marks_run_failed_and_emits_timeout_error(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)

        fake_wf, _ = _mock_workflow(
            before_tuple=_make_checkpoint(0, 0),
            astream_delay_seconds=0.2,
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.service.get_workflow", fake_wf),
            patch(
                "apps.api.stream.service.SessionLocal",
                lambda: _FakeSessionContext(session),
            ),
            patch(
                "apps.api.stream.service.config",
                SimpleNamespace(
                    usage=config.usage,
                    runs=SimpleNamespace(
                        max_concurrent_runs=config.runs.max_concurrent_runs,
                        stale_timeout_seconds=config.runs.stale_timeout_seconds,
                        timeout_seconds=0.05,
                    ),
                ),
            ),
        ):
            resp = client.post(
                "/stream",
                json={"thread_id": thread.thread_id, "query": "Slow query"},
                cookies=_auth_cookies(user),
            )

        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        assert events == [("error", {"message": TIMEOUT_ERROR_MESSAGE})]
        run = next(iter(session.runs.values()))
        assert run.status == RunStatus.FAILED
        assert run.finished_at is not None

    def test_workflow_error_emits_generic_error_logs_real_error_and_marks_run_failed(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)

        fake_wf, _ = _mock_workflow(
            before_tuple=_make_checkpoint(10, 5),
            stream_items=[
                ("updates", {"retrieval_decider_node": {"retrieval_required": "None"}})
            ],
            node_token_callbacks=[(35, 15)],
            astream_error=RuntimeError("secret bedrock credentials leaked"),
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.service.get_workflow", fake_wf),
            patch(
                "apps.api.stream.service.SessionLocal",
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

        run = next(iter(session.runs.values()))
        assert run.status == RunStatus.FAILED
        assert run.finished_at is not None
        assert len(session.usage_events) == 1
        assert session.usage_events[0].input_token_count == 35
        assert session.usage_events[0].output_token_count == 15

    def test_client_disconnect_marks_run_failed_and_updates_thread_timestamp(
        self,
    ) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)
        run = _seed_run(session, user.user_id, thread.thread_id, status=RunStatus.RUNNING)

        fake_wf, _ = _mock_workflow(
            before_tuple=_make_checkpoint(20, 10),
            stream_items=[
                ("updates", {"retrieval_decider_node": {"retrieval_required": "None"}}),
                ("updates", {"direct_generation_node": {}}),
            ],
            node_token_callbacks=[(40, 15)],
        )

        async def _run() -> None:
            with (
                patch("apps.api.stream.service.get_workflow", fake_wf),
                patch(
                    "apps.api.stream.service.SessionLocal",
                    lambda: _FakeSessionContext(session),
                ),
            ):
                gen = stream_workflow(
                    user.user_id,
                    thread.thread_id,
                    "Disconnect me",
                    run_id=run.run_id,
                )
                first = await gen.__anext__()
                assert "node_complete" in first
                await gen.aclose()

        asyncio.run(_run())

        assert run.status == RunStatus.FAILED
        assert run.finished_at is not None
        assert session.last_update_sql is not None
        assert "now()" in session.last_update_sql.lower()

    def test_error_before_reading_before_totals_marks_run_failed(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id)

        fake_wf, stats = _mock_workflow(
            aget_tuple_error=RuntimeError("checkpointer unavailable")
        )
        client = TestClient(_make_app(session))

        with (
            patch("apps.api.stream.service.get_workflow", fake_wf),
            patch(
                "apps.api.stream.service.SessionLocal",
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
        run = next(iter(session.runs.values()))
        assert run.status == RunStatus.FAILED
        assert run.finished_at is not None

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
            patch("apps.api.stream.service.get_workflow", fake_wf),
            patch(
                "apps.api.stream.service.SessionLocal",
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
