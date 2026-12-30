"""Unit and integration tests for authentication and session refresh endpoints."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from http.cookies import SimpleCookie
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import UUID

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from starlette.middleware.sessions import SessionMiddleware

from apps.api.auth import AuthError, auth_error_handler, auth_router
from apps.api.auth.security import (
    hash_password,
    hash_refresh_secret,
    parse_refresh_token,
    verify_password,
)
from apps.api.config import config
from apps.api.database.setup import get_session
from apps.api.database.tables import Session as UserSession
from apps.api.database.tables import User


class _FakeScalarList:
    def __init__(self, items: list[object]) -> None:
        self._items = items

    def all(self) -> list[object]:
        return self._items


class _FakeResult:
    def __init__(self, items: list[object]) -> None:
        self._items = items

    def scalar_one_or_none(self) -> object | None:
        return self._items[0] if self._items else None

    def scalars(self) -> _FakeScalarList:
        return _FakeScalarList(self._items)


class _FakeAsyncSession:
    """In-memory async session stub for User and Session queries/commits."""

    def __init__(self) -> None:
        self.users: dict[str, User] = {}
        self.sessions: dict[UUID, UserSession] = {}
        self._pending: list[object] = []

    async def execute(self, stmt) -> _FakeResult:  # type: ignore[no-untyped-def]
        entity = stmt.column_descriptions[0]["entity"]

        if entity is User:
            criterion = stmt._where_criteria[0]
            col_name = criterion.left.key
            value = criterion.right.value
            matches = [
                u for u in self.users.values() if getattr(u, col_name) == value
            ]
            return _FakeResult(matches)

        if entity is UserSession:
            criteria = list(stmt._where_criteria)
            if len(criteria) == 1:
                sid = criteria[0].right.value
                sess = self.sessions.get(sid)
                return _FakeResult([sess] if sess is not None else [])

            # Active session query: user_id == ?, revoked_at IS NULL, expires_at > now
            user_id = criteria[0].right.value
            now = criteria[2].right.value
            active = [
                s
                for s in self.sessions.values()
                if s.user_id == user_id
                and s.revoked_at is None
                and s.expires_at > now
            ]
            active.sort(key=lambda s: (s.rotated_at or s.created_at, s.created_at))
            return _FakeResult(active)

        raise AssertionError(f"Unsupported entity in fake session: {entity}")

    def add(self, obj: object) -> None:
        self._pending.append(obj)

    async def commit(self) -> None:
        for obj in self._pending:
            if isinstance(obj, User):
                for existing in self.users.values():
                    if existing.email == obj.email or (
                        obj.google_sub is not None
                        and existing.google_sub == obj.google_sub
                    ):
                        raise IntegrityError(
                            "duplicate", params=None, orig=Exception("dup")
                        )
                self.users[obj.user_id] = obj
            elif isinstance(obj, UserSession):
                self.sessions[obj.id] = obj
        self._pending.clear()

    async def rollback(self) -> None:
        self._pending.clear()


def _get_set_cookies(response) -> dict[str, dict[str, str]]:  # type: ignore[no-untyped-def]
    """Parse all Set-Cookie headers into {name: {value, httponly, samesite, path, max-age}}."""
    parsed: dict[str, dict[str, str]] = {}
    for header in response.headers.get_list("set-cookie"):
        cookie = SimpleCookie()
        cookie.load(header)
        for name, morsel in cookie.items():
            parsed[name] = {
                "value": morsel.value,
                "path": morsel["path"],
                "samesite": morsel["samesite"].lower(),
                "max-age": morsel["max-age"],
                "httponly": "httponly" if morsel["httponly"] else "",
            }
    return parsed


@pytest.fixture()
def fake_db() -> _FakeAsyncSession:
    return _FakeAsyncSession()


@pytest.fixture()
def client(fake_db: _FakeAsyncSession) -> TestClient:
    app = FastAPI()
    app.add_exception_handler(AuthError, auth_error_handler)
    app.add_middleware(
        SessionMiddleware,
        secret_key=config.auth.session_secret,
        same_site="lax",
        https_only=config.auth.cookie_secure,
    )
    app.include_router(auth_router)

    async def _override_session():  # type: ignore[no-untyped-def]
        yield fake_db

    app.dependency_overrides[get_session] = _override_session
    with TestClient(app, follow_redirects=False) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_password_hashing_uses_pepper_and_argon2() -> None:
    hashed = hash_password("correct-horse-battery-staple")
    assert hashed.startswith("$argon2")
    assert verify_password("correct-horse-battery-staple", hashed) is True
    assert verify_password("wrong-password", hashed) is False


def test_signup_issues_short_lived_jwt_and_refresh_cookie(
    client: TestClient, fake_db: _FakeAsyncSession
) -> None:
    resp = client.post(
        "/auth/signup-using-password",
        json={"email": "Alice@Example.COM ", "password": "strongpassword123"},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["email"] == "alice@example.com"
    assert isinstance(body["id"], str) and body["id"]

    cookies = _get_set_cookies(resp)
    assert "sessionId" in cookies
    assert "refreshToken" in cookies

    session_cookie = cookies["sessionId"]
    assert session_cookie["httponly"] == "httponly"
    assert session_cookie["samesite"] == "lax"
    assert session_cookie["path"] == "/"
    assert int(session_cookie["max-age"]) == config.auth.access_ttl_seconds

    refresh_cookie = cookies["refreshToken"]
    assert refresh_cookie["httponly"] == "httponly"
    assert refresh_cookie["samesite"] == "lax"
    assert refresh_cookie["path"] == "/api/auth/session"
    assert int(refresh_cookie["max-age"]) == config.auth.refresh_ttl_seconds

    # JWT contains sub, sid, iat, exp
    claims = jwt.decode(
        session_cookie["value"],
        config.auth.jwt_secret,
        algorithms=[config.auth.jwt_algorithm],
    )
    assert claims["sub"] == body["id"]
    assert "sid" in claims and UUID(claims["sid"])
    assert "iat" in claims and "exp" in claims

    # Raw secret is never stored; SHA-256 hash matches session row
    sid, secret = parse_refresh_token(refresh_cookie["value"])
    assert str(sid) == claims["sid"]
    db_session = fake_db.sessions[sid]
    assert db_session.token_hash == hash_refresh_secret(secret)
    assert db_session.token_hash != secret
    assert db_session.prev_hash is None
    assert db_session.revoked_at is None

    # Duplicate email (different casing) -> 409
    dup = client.post(
        "/auth/signup-using-password",
        json={"email": "alice@example.com", "password": "anotherpassword123"},
    )
    assert dup.status_code == 409

    # Invalid input -> 422
    bad = client.post(
        "/auth/signup-using-password",
        json={"email": "not-an-email", "password": "short"},
    )
    assert bad.status_code == 422


def test_signin_success_and_generic_401(
    client: TestClient, fake_db: _FakeAsyncSession
) -> None:
    client.post(
        "/auth/signup-using-password",
        json={"email": "bob@example.com", "password": "secretpassword123"},
    )
    client.cookies.clear()

    ok = client.post(
        "/auth/signin-using-password",
        json={"email": "BOB@example.com", "password": "secretpassword123"},
    )
    assert ok.status_code == 200
    assert ok.json()["email"] == "bob@example.com"
    cookies = _get_set_cookies(ok)
    assert "sessionId" in cookies
    assert "refreshToken" in cookies

    wrong_pw = client.post(
        "/auth/signin-using-password",
        json={"email": "bob@example.com", "password": "wrong"},
    )
    assert wrong_pw.status_code == 401

    unknown = client.post(
        "/auth/signin-using-password",
        json={"email": "nobody@example.com", "password": "secretpassword123"},
    )
    assert unknown.status_code == 401
    assert wrong_pw.json() == unknown.json()

    fake_db.users["g-1"] = User(
        user_id="g-1",
        user_name="googleuser",
        email="google@example.com",
        password_hash=None,
        google_sub="sub-123",
    )
    google_only = client.post(
        "/auth/signin-using-password",
        json={"email": "google@example.com", "password": "anypassword"},
    )
    assert google_only.status_code == 401
    assert google_only.json() == unknown.json()


def test_auth_me_requires_sid_and_session_logout(
    client: TestClient, fake_db: _FakeAsyncSession
) -> None:
    # Missing cookie -> 401
    assert client.get("/auth/me").status_code == 401

    # Invalid cookie -> 401
    client.cookies.set("sessionId", "not-a-jwt")
    assert client.get("/auth/me").status_code == 401

    # JWT without sid -> 401
    signup = client.post(
        "/auth/signup-using-password",
        json={"email": "carol@example.com", "password": "carolpassword123"},
    )
    user_id = signup.json()["id"]
    refresh_token = _get_set_cookies(signup)["refreshToken"]["value"]
    sid, _ = parse_refresh_token(refresh_token)

    no_sid = jwt.encode(
        {
            "sub": user_id,
            "iat": datetime.now(UTC),
            "exp": datetime.now(UTC) + timedelta(minutes=10),
        },
        config.auth.jwt_secret,
        algorithm=config.auth.jwt_algorithm,
    )
    client.cookies.clear()
    client.cookies.set("sessionId", no_sid)
    assert client.get("/auth/me").status_code == 401

    # Valid cookie from signup -> 200
    valid_session_id = _get_set_cookies(signup)["sessionId"]["value"]
    client.cookies.clear()
    client.cookies.set("sessionId", valid_session_id)
    me = client.get("/auth/me")
    assert me.status_code == 200
    assert me.json() == {"id": user_id, "email": "carol@example.com"}

    # Logout works even with expired/missing sessionId cookie
    client.cookies.clear()
    out = client.post(
        "/auth/session/logout",
        cookies={"refreshToken": refresh_token},
    )
    assert out.status_code == 204
    out_cookies = _get_set_cookies(out)
    assert out_cookies["sessionId"]["path"] == "/"
    assert out_cookies["sessionId"]["max-age"] == "0"
    assert out_cookies["refreshToken"]["path"] == "/api/auth/session"
    assert out_cookies["refreshToken"]["max-age"] == "0"
    assert fake_db.sessions[sid].revoked_at is not None

    # Logout with missing/invalid refreshToken still returns 204
    assert client.post("/auth/session/logout").status_code == 204
    assert (
        client.post(
            "/auth/session/logout", cookies={"refreshToken": "bad.token"}
        ).status_code
        == 204
    )

    # Old /auth/logout endpoint is replaced
    assert client.post("/auth/logout").status_code == 404


def test_refresh_rotation_grace_period_and_reuse_detection(
    client: TestClient, fake_db: _FakeAsyncSession
) -> None:
    signup = client.post(
        "/auth/signup-using-password",
        json={"email": "eve@example.com", "password": "evepassword123"},
    )
    old_refresh = _get_set_cookies(signup)["refreshToken"]["value"]
    sid, _ = parse_refresh_token(old_refresh)

    # Missing or malformed -> 401
    assert client.post("/auth/session/refresh").status_code == 401
    assert (
        client.post(
            "/auth/session/refresh", cookies={"refreshToken": "invalid"}
        ).status_code
        == 401
    )

    # Simulate 2 days elapsed to verify expiry is NOT extended on rotation
    original_expiry = fake_db.sessions[sid].expires_at - timedelta(days=2)
    fake_db.sessions[sid].expires_at = original_expiry

    # 1. Valid refresh -> rotates token and sets both cookies, preserving expiry
    r1 = client.post(
        "/auth/session/refresh", cookies={"refreshToken": old_refresh}
    )
    assert r1.status_code == 204
    r1_cookies = _get_set_cookies(r1)
    assert "sessionId" in r1_cookies
    assert "refreshToken" in r1_cookies
    new_refresh = r1_cookies["refreshToken"]["value"]
    assert new_refresh != old_refresh
    assert fake_db.sessions[sid].expires_at == original_expiry
    assert int(r1_cookies["refreshToken"]["max-age"]) < config.auth.refresh_ttl_seconds

    # 2. Previous token within grace period -> 204, sets only sessionId
    r2 = client.post(
        "/auth/session/refresh", cookies={"refreshToken": old_refresh}
    )
    assert r2.status_code == 204
    r2_cookies = _get_set_cookies(r2)
    assert "sessionId" in r2_cookies
    assert "refreshToken" not in r2_cookies
    assert fake_db.sessions[sid].revoked_at is None

    # 3. Previous token outside grace period -> reuse detected, revokes session, 401
    fake_db.sessions[sid].rotated_at = datetime.now(UTC) - timedelta(
        seconds=config.auth.refresh_grace_period_seconds + 5
    )
    reused = client.post(
        "/auth/session/refresh", cookies={"refreshToken": old_refresh}
    )
    assert reused.status_code == 401
    assert fake_db.sessions[sid].revoked_at is not None

    # 4. Even the latest token is now rejected because session is revoked
    after_revoke = client.post(
        "/auth/session/refresh", cookies={"refreshToken": new_refresh}
    )
    assert after_revoke.status_code == 401


def test_refresh_rejects_expired_session(
    client: TestClient, fake_db: _FakeAsyncSession
) -> None:
    signup = client.post(
        "/auth/signup-using-password",
        json={"email": "frank@example.com", "password": "frankpassword123"},
    )
    refresh_token = _get_set_cookies(signup)["refreshToken"]["value"]
    sid, _ = parse_refresh_token(refresh_token)
    fake_db.sessions[sid].expires_at = datetime.now(UTC) - timedelta(seconds=1)

    resp = client.post(
        "/auth/session/refresh", cookies={"refreshToken": refresh_token}
    )
    assert resp.status_code == 401


def test_max_sessions_evicts_lru_session(
    client: TestClient, fake_db: _FakeAsyncSession
) -> None:
    client.post(
        "/auth/signup-using-password",
        json={"email": "lru@example.com", "password": "lrupassword123"},
    )
    base_time = datetime.now(UTC) - timedelta(hours=5)

    # Set created_at for first session
    first_sid = next(iter(fake_db.sessions.keys()))
    fake_db.sessions[first_sid].created_at = base_time

    # Create remaining sessions up to max_sessions
    created_sids = [first_sid]
    for i in range(1, config.auth.max_sessions):
        resp = client.post(
            "/auth/signin-using-password",
            json={"email": "lru@example.com", "password": "lrupassword123"},
        )
        sid, _ = parse_refresh_token(_get_set_cookies(resp)["refreshToken"]["value"])
        fake_db.sessions[sid].created_at = base_time + timedelta(minutes=i)
        created_sids.append(sid)

    # Refresh the oldest-created session so the second session becomes LRU
    fake_db.sessions[created_sids[0]].rotated_at = datetime.now(UTC)

    # New login should evict created_sids[1] (LRU), keeping created_sids[0]
    overflow = client.post(
        "/auth/signin-using-password",
        json={"email": "lru@example.com", "password": "lrupassword123"},
    )
    assert overflow.status_code == 200
    assert fake_db.sessions[created_sids[0]].revoked_at is None
    assert fake_db.sessions[created_sids[1]].revoked_at is not None

    active_count = sum(1 for s in fake_db.sessions.values() if s.revoked_at is None)
    assert active_count == config.auth.max_sessions


def test_google_oauth_flows(client: TestClient, fake_db: _FakeAsyncSession) -> None:
    fake_client = SimpleNamespace(
        authorize_redirect=AsyncMock(
            return_value=SimpleNamespace(status_code=302, headers={})
        ),
        authorize_access_token=AsyncMock(),
    )

    with patch("apps.api.auth.router.get_google_client", return_value=fake_client):
        # 1. New Google user -> creates user + session, sets both cookies, 303 to /new
        fake_client.authorize_access_token.return_value = {
            "userinfo": {
                "sub": "google-sub-1",
                "email": "Gina@Example.com",
                "email_verified": True,
                "name": "Gina",
            }
        }
        resp = client.get("/auth/google")
        assert resp.status_code == 303
        assert resp.headers["location"] == "/new"
        cookies = _get_set_cookies(resp)
        assert "sessionId" in cookies
        assert "refreshToken" in cookies
        assert len(fake_db.users) == 1
        assert len(fake_db.sessions) == 1

        # 2. Existing Google user -> signs in, creates new session, 303 to /new
        client.cookies.clear()
        resp2 = client.get("/auth/google")
        assert resp2.status_code == 303
        assert resp2.headers["location"] == "/new"
        cookies2 = _get_set_cookies(resp2)
        assert "sessionId" in cookies2
        assert "refreshToken" in cookies2
        assert len(fake_db.users) == 1
        assert len(fake_db.sessions) == 2

        # 3. Email already taken by password user -> 303 /signup?error=account_exists
        client.cookies.clear()
        fake_db.users["pw-1"] = User(
            user_id="pw-1",
            user_name="dan",
            email="dan@example.com",
            password_hash=hash_password("danpassword123"),
            google_sub=None,
        )
        fake_client.authorize_access_token.return_value = {
            "userinfo": {
                "sub": "google-sub-dan",
                "email": "dan@example.com",
                "email_verified": True,
            }
        }
        conflict = client.get("/auth/google")
        assert conflict.status_code == 303
        assert conflict.headers["location"] == "/signup?error=account_exists"
        assert "sessionId" not in conflict.cookies
        assert "refreshToken" not in conflict.cookies

        # 4. Unverified email -> 303 /signup?error=oauth_failed
        fake_client.authorize_access_token.return_value = {
            "userinfo": {
                "sub": "google-sub-unverified",
                "email": "unverified@example.com",
                "email_verified": False,
            }
        }
        unverified = client.get("/auth/google")
        assert unverified.status_code == 303
        assert unverified.headers["location"] == "/signup?error=oauth_failed"

        # 5. Token exchange failure -> 303 /signup?error=oauth_failed
        fake_client.authorize_access_token.side_effect = RuntimeError("oauth boom")
        failed = client.get("/auth/google")
        assert failed.status_code == 303
        assert failed.headers["location"] == "/signup?error=oauth_failed"


def test_openapi_documents_all_route_responses(client: TestClient) -> None:
    paths = client.app.openapi()["paths"]

    expected = {
        ("/auth/signup-using-password", "post"): {"201", "409", "422"},
        ("/auth/signin-using-password", "post"): {"200", "401", "422"},
        ("/auth/google/login", "get"): {"302", "303"},
        ("/auth/google", "get"): {"303"},
        ("/auth/session/refresh", "post"): {"204", "401"},
        ("/auth/me", "get"): {"200", "401"},
        ("/auth/session/logout", "post"): {"204"},
    }

    for (path, method), expected_codes in expected.items():
        actual_codes = set(paths[path][method]["responses"].keys())
        assert actual_codes == expected_codes, (
            f"{method.upper()} {path}: expected {expected_codes}, got {actual_codes}"
        )
