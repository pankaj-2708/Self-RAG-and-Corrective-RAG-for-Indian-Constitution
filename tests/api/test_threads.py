"""Unit and integration tests for user thread endpoints and HTTP caching."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from sqlalchemy.dialects import postgresql

from apps.api.auth import AuthError, auth_error_handler
from apps.api.auth.security import create_access_token
from apps.api.config import config
from apps.api.database.setup import get_session
from apps.api.database.tables import Threads, User
from apps.api.main import internal_server_error_handler
from apps.api.threads import threads_router
from apps.api.threads.router import _compute_thread_etag


class _FakeResult:
    def __init__(self, rows: list[object]) -> None:
        self._rows = rows

    def all(self) -> list[object]:
        return self._rows

    def one_or_none(self) -> object | None:
        return self._rows[0] if self._rows else None

    def scalar_one_or_none(self) -> object | None:
        return self._rows[0] if self._rows else None


class _FakeAsyncSession:
    """In-memory async session stub for User and Threads queries."""

    def __init__(self) -> None:
        self.users: dict[str, User] = {}
        self.threads: dict[str, Threads] = {}
        self.committed = False
        self.rolled_back = False
        self.last_update_sql: str | None = None
        self.raise_on_threads_query = False

    async def execute(self, stmt) -> _FakeResult:  # type: ignore[no-untyped-def]
        if getattr(stmt, "is_update", False):
            if self.raise_on_threads_query:
                raise RuntimeError("db boom")
            compiled = stmt.compile(dialect=postgresql.dialect())
            self.last_update_sql = str(compiled)

            params = compiled.params
            thread_id = params.get("thread_id_1")
            user_id = params.get("user_id_1")
            new_title = params.get("title")
            thread = self.threads.get(thread_id)
            if thread is None or thread.user_id != user_id:
                return _FakeResult([])

            thread.title = new_title
            return _FakeResult(
                [SimpleNamespace(thread_id=thread.thread_id, title=thread.title)]
            )

        entity = stmt.column_descriptions[0]["entity"]

        if entity is User:
            user_id = stmt._where_criteria[0].right.value
            user = self.users.get(user_id)
            return _FakeResult([user] if user is not None else [])

        if entity is Threads or stmt.column_descriptions[0].get("expr") in (
            Threads.thread_id,
            Threads.title,
            Threads.updated_at,
        ):
            if self.raise_on_threads_query:
                raise RuntimeError("db boom")

            criteria = list(stmt._where_criteria)
            if len(criteria) == 1:
                user_id = criteria[0].right.value
                matches = [t for t in self.threads.values() if t.user_id == user_id]
                matches.sort(key=lambda t: (t.updated_at, t.thread_id), reverse=True)
                offset = stmt._offset_clause.value if stmt._offset_clause is not None else 0
                limit = stmt._limit_clause.value if stmt._limit_clause is not None else None
                sliced = matches[offset:] if limit is None else matches[offset : offset + limit]
                return _FakeResult(
                    [
                        SimpleNamespace(thread_id=t.thread_id, title=t.title)
                        for t in sliced
                    ]
                )

            thread_id = criteria[0].right.value
            user_id = criteria[1].right.value
            thread = self.threads.get(thread_id)
            if thread is None or thread.user_id != user_id:
                return _FakeResult([])
            return _FakeResult(
                [
                    SimpleNamespace(
                        thread_id=thread.thread_id,
                        title=thread.title,
                        updated_at=thread.updated_at,
                    )
                ]
            )

        raise AssertionError(f"Unsupported statement in fake session: {stmt}")

    async def commit(self) -> None:
        self.committed = True

    async def rollback(self) -> None:
        self.rolled_back = True


def _make_app(fake_session: _FakeAsyncSession) -> FastAPI:
    app = FastAPI()
    app.add_exception_handler(AuthError, auth_error_handler)
    app.add_exception_handler(Exception, internal_server_error_handler)
    app.include_router(threads_router)

    async def _override_session():
        yield fake_session

    app.dependency_overrides[get_session] = _override_session
    return app


def _seed_user(fake_session: _FakeAsyncSession, user_id: str | None = None) -> User:
    uid = user_id or str(uuid4())
    user = User(
        user_id=uid,
        user_name="tester",
        email=f"{uid}@example.com",
        password_hash="hashed",
        google_sub=None,
    )
    fake_session.users[uid] = user
    return user


def _seed_thread(
    fake_session: _FakeAsyncSession,
    user_id: str,
    title: str = "Initial title",
    updated_at: datetime | None = None,
    thread_id: str | None = None,
) -> Threads:
    tid = thread_id or str(uuid4())
    ts = updated_at or datetime(2026, 12, 26, 10, 0, tzinfo=UTC)
    thread = Threads(
        thread_id=tid,
        user_id=user_id,
        title=title,
        created_at=ts,
        updated_at=ts,
    )
    fake_session.threads[tid] = thread
    return thread


def _auth_cookies(user: User) -> dict[str, str]:
    token = create_access_token(user.user_id, uuid4())
    return {config.auth.cookie_name: token}


def _mock_workflow(state_values: dict | None = None, error: Exception | None = None):
    calls = {"count": 0}

    class _FakeWorkflow:
        async def aget_state(self, config):  # type: ignore[no-untyped-def]
            calls["count"] += 1
            if error is not None:
                raise error
            if state_values is None:
                return SimpleNamespace(values={})
            return SimpleNamespace(values=state_values)

    @asynccontextmanager
    async def _fake_get_workflow():
        yield _FakeWorkflow(), object()

    return _fake_get_workflow, calls


class TestAuthHandling:
    def test_missing_cookie_returns_401_not_422(self) -> None:
        session = _FakeAsyncSession()
        client = TestClient(_make_app(session))
        tid = str(uuid4())

        assert client.get("/all-threads").status_code == 401
        assert client.get(f"/threads/{tid}").status_code == 401
        assert client.patch(f"/threads/{tid}", json={"title": "New"}).status_code == 401


class TestListThreads:
    def test_empty_list(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        client = TestClient(_make_app(session))

        resp = client.get("/all-threads", cookies=_auth_cookies(user))
        assert resp.status_code == 200
        assert resp.json() == {"threads": [], "page": 1, "has_more": False}

    def test_pagination_ordering_and_ownership(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        other = _seed_user(session)
        base_time = datetime(2026, 12, 26, 10, 0, tzinfo=UTC)

        # Seed 11 threads for user; two share the latest timestamp to test thread_id DESC tie-break.
        t_low = "00000000-0000-0000-0000-000000000001"
        t_high = "00000000-0000-0000-0000-000000000002"
        _seed_thread(session, user.user_id, title="Tie Low", updated_at=base_time + timedelta(minutes=20), thread_id=t_low)
        _seed_thread(session, user.user_id, title="Tie High", updated_at=base_time + timedelta(minutes=20), thread_id=t_high)
        for i in range(9):
            _seed_thread(
                session,
                user.user_id,
                title=f"Older {i}",
                updated_at=base_time + timedelta(minutes=i),
            )
        _seed_thread(session, other.user_id, title="Other user's thread", updated_at=base_time + timedelta(hours=1))

        client = TestClient(_make_app(session))
        cookies = _auth_cookies(user)

        page1 = client.get("/all-threads?page=1", cookies=cookies)
        assert page1.status_code == 200
        data1 = page1.json()
        assert data1["page"] == 1
        assert data1["has_more"] is True
        assert len(data1["threads"]) == config.threads.page_size == 10
        assert data1["threads"][0]["thread_id"] == t_high
        assert data1["threads"][1]["thread_id"] == t_low

        page2 = client.get("/all-threads?page=2", cookies=cookies)
        assert page2.status_code == 200
        data2 = page2.json()
        assert data2["page"] == 2
        assert data2["has_more"] is False
        assert len(data2["threads"]) == 1

        page3 = client.get("/all-threads?page=3", cookies=cookies)
        assert page3.status_code == 200
        assert page3.json() == {"threads": [], "page": 3, "has_more": False}

    @pytest.mark.parametrize("bad_page", ["0", "-1", "abc"])
    def test_invalid_page_returns_422(self, bad_page: str) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        client = TestClient(_make_app(session))

        resp = client.get(f"/all-threads?page={bad_page}", cookies=_auth_cookies(user))
        assert resp.status_code == 422

    def test_db_error_returns_500(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        session.raise_on_threads_query = True
        client = TestClient(_make_app(session), raise_server_exceptions=False)

        resp = client.get("/all-threads", cookies=_auth_cookies(user))
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal server error"}


class TestGetThreadAndCaching:
    def test_not_found_or_other_user_skips_checkpointer(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        other = _seed_user(session)
        other_thread = _seed_thread(session, other.user_id, title="Private")
        fake_wf, calls = _mock_workflow(state_values={})
        client = TestClient(_make_app(session))

        with patch("apps.api.threads.router.get_workflow", fake_wf):
            resp_missing = client.get(f"/threads/{uuid4()}", cookies=_auth_cookies(user))
            resp_other = client.get(
                f"/threads/{other_thread.thread_id}", cookies=_auth_cookies(user)
            )

        assert resp_missing.status_code == 404
        assert resp_other.status_code == 404
        assert calls["count"] == 0

    def test_empty_checkpoint_returns_200_with_cache_headers(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id, title="Fresh thread")
        expected_etag = _compute_thread_etag(
            thread.thread_id, thread.updated_at, thread.title
        )
        fake_wf, calls = _mock_workflow(state_values=None)
        client = TestClient(_make_app(session))

        with patch("apps.api.threads.router.get_workflow", fake_wf):
            resp = client.get(
                f"/threads/{thread.thread_id}", cookies=_auth_cookies(user)
            )

        assert resp.status_code == 200
        assert calls["count"] == 1
        assert resp.headers["cache-control"] == "private, no-cache"
        assert resp.headers["etag"] == expected_etag
        assert resp.json() == {
            "thread_id": thread.thread_id,
            "title": "Fresh thread",
            "messages": [],
        }

    def test_filters_messages_and_preserves_order_and_ids(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id, title="Article 14")
        follow_up = HumanMessage(content="Follow up?")
        follow_up.id = None
        messages = [
            SystemMessage(content="sys"),
            HumanMessage(content="What is Article 14?", id="m-1"),
            ToolMessage(content="tool output", tool_call_id="t-1"),
            AIMessage(content="Equality before law.", id="m-2"),
            follow_up,
        ]
        fake_wf, _ = _mock_workflow(state_values={"messages": messages})
        client = TestClient(_make_app(session))

        with patch("apps.api.threads.router.get_workflow", fake_wf):
            resp = client.get(
                f"/threads/{thread.thread_id}", cookies=_auth_cookies(user)
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["messages"] == [
            {"id": "m-1", "role": "user", "content": "What is Article 14?"},
            {"id": "m-2", "role": "assistant", "content": "Equality before law."},
            {
                "id": f"{thread.thread_id}:4",
                "role": "user",
                "content": "Follow up?",
            },
        ]

    @pytest.mark.parametrize("wrap_mode", ["strong", "weak", "list", "star"])
    def test_if_none_match_returns_304_without_touching_checkpointer(
        self, wrap_mode: str
    ) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id, title="Cached thread")
        etag = _compute_thread_etag(thread.thread_id, thread.updated_at, thread.title)
        header_value = {
            "strong": etag,
            "weak": f"W/{etag}",
            "list": f'"other-etag", W/{etag}',
            "star": "*",
        }[wrap_mode]
        fake_wf, calls = _mock_workflow(state_values={})
        client = TestClient(_make_app(session))

        with patch("apps.api.threads.router.get_workflow", fake_wf):
            resp = client.get(
                f"/threads/{thread.thread_id}",
                cookies=_auth_cookies(user),
                headers={"If-None-Match": header_value},
            )

        assert resp.status_code == 304
        assert resp.content == b""
        assert resp.headers["cache-control"] == "private, no-cache"
        assert resp.headers["etag"] == etag
        assert calls["count"] == 0

    def test_stale_etag_after_rename_returns_200(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id, title="Old title")
        old_etag = _compute_thread_etag(
            thread.thread_id, thread.updated_at, thread.title
        )
        fake_wf, calls = _mock_workflow(state_values={"messages": []})
        client = TestClient(_make_app(session))
        cookies = _auth_cookies(user)

        rename_resp = client.patch(
            f"/threads/{thread.thread_id}",
            cookies=cookies,
            json={"title": "New title"},
        )
        assert rename_resp.status_code == 200

        with patch("apps.api.threads.router.get_workflow", fake_wf):
            get_resp = client.get(
                f"/threads/{thread.thread_id}",
                cookies=cookies,
                headers={"If-None-Match": old_etag},
            )

        assert get_resp.status_code == 200
        assert calls["count"] == 1
        assert get_resp.json()["title"] == "New title"
        assert get_resp.headers["etag"] != old_etag

    def test_invalid_uuid_returns_422(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        client = TestClient(_make_app(session))

        resp = client.get("/threads/not-a-uuid", cookies=_auth_cookies(user))
        assert resp.status_code == 422

    def test_checkpointer_error_returns_500(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id, title="Boom")
        fake_wf, _ = _mock_workflow(error=RuntimeError("checkpointer down"))
        client = TestClient(_make_app(session), raise_server_exceptions=False)

        with patch("apps.api.threads.router.get_workflow", fake_wf):
            resp = client.get(
                f"/threads/{thread.thread_id}", cookies=_auth_cookies(user)
            )

        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal server error"}


class TestRenameThread:
    def test_rename_trims_and_preserves_updated_at(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        original_ts = datetime(2026, 12, 20, 8, 30, tzinfo=UTC)
        thread = _seed_thread(
            session, user.user_id, title="Before", updated_at=original_ts
        )
        client = TestClient(_make_app(session))

        resp = client.patch(
            f"/threads/{thread.thread_id}",
            cookies=_auth_cookies(user),
            json={"title": "  After rename  "},
        )

        assert resp.status_code == 200
        assert resp.json() == {"thread_id": thread.thread_id, "title": "After rename"}
        assert session.threads[thread.thread_id].updated_at == original_ts
        assert session.committed is True
        assert session.last_update_sql is not None
        assert "now()" not in session.last_update_sql.lower()

    def test_rename_missing_or_other_user_returns_404(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        other = _seed_user(session)
        other_thread = _seed_thread(session, other.user_id, title="Other")
        client = TestClient(_make_app(session))

        assert (
            client.patch(
                f"/threads/{uuid4()}",
                cookies=_auth_cookies(user),
                json={"title": "Nope"},
            ).status_code
            == 404
        )
        assert (
            client.patch(
                f"/threads/{other_thread.thread_id}",
                cookies=_auth_cookies(user),
                json={"title": "Hijack"},
            ).status_code
            == 404
        )
        assert session.rolled_back is True

    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"title": ""},
            {"title": "   \n\t  "},
            {"title": "a" * (config.threads.max_title_length + 1)},
        ],
    )
    def test_invalid_title_returns_422(self, payload: dict) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id, title="Keep")
        client = TestClient(_make_app(session))

        resp = client.patch(
            f"/threads/{thread.thread_id}",
            cookies=_auth_cookies(user),
            json=payload,
        )
        assert resp.status_code == 422

    def test_invalid_uuid_returns_422(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        client = TestClient(_make_app(session))

        resp = client.patch(
            "/threads/not-a-uuid",
            cookies=_auth_cookies(user),
            json={"title": "Valid"},
        )
        assert resp.status_code == 422

    def test_db_error_returns_500(self) -> None:
        session = _FakeAsyncSession()
        user = _seed_user(session)
        thread = _seed_thread(session, user.user_id, title="Keep")
        session.raise_on_threads_query = True
        client = TestClient(_make_app(session), raise_server_exceptions=False)

        resp = client.patch(
            f"/threads/{thread.thread_id}",
            cookies=_auth_cookies(user),
            json={"title": "Updated"},
        )
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal server error"}
        assert session.rolled_back is True
