"""Unit and integration tests for the authentication endpoints."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from apps.api.auth.security import create_access_token, hash_password, verify_password
from apps.api.config import config
from apps.api.database.setup import get_session
from apps.api.database.tables import User
from apps.api.main import app


class _FakeResult:
    def __init__(self, user: User | None) -> None:
        self._user = user

    def scalar_one_or_none(self) -> User | None:
        return self._user


class _FakeAsyncSession:
    """In-memory async session stub for User queries and commits."""

    def __init__(self) -> None:
        self.users: dict[str, User] = {}

    async def execute(self, stmt) -> _FakeResult:  # type: ignore[no-untyped-def]
        # Extract the single equality criterion from `select(User).where(...)`.
        criterion = stmt._where_criteria[0]
        col_name = criterion.left.key
        value = criterion.right.value
        for user in self.users.values():
            if getattr(user, col_name) == value:
                return _FakeResult(user)
        return _FakeResult(None)

    def add(self, user: User) -> None:
        self._pending = user

    async def commit(self) -> None:
        user = getattr(self, "_pending", None)
        if user is None:
            return
        for existing in self.users.values():
            if existing.email == user.email or (
                user.google_sub is not None and existing.google_sub == user.google_sub
            ):
                raise IntegrityError("duplicate", params=None, orig=Exception("dup"))
        self.users[user.user_id] = user
        self._pending = None

    async def rollback(self) -> None:
        self._pending = None


@pytest.fixture()
def fake_db() -> _FakeAsyncSession:
    return _FakeAsyncSession()


@pytest.fixture()
def client(fake_db: _FakeAsyncSession) -> TestClient:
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


def test_signup_success_conflict_and_validation(client: TestClient) -> None:
    resp = client.post(
        "/auth/signup-using-password",
        json={"email": "Alice@Example.COM ", "password": "strongpassword123"},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["email"] == "alice@example.com"
    assert isinstance(body["id"], str) and body["id"]
    assert "sessionId" in resp.cookies
    set_cookie = resp.headers["set-cookie"].lower()
    assert "httponly" in set_cookie
    assert "samesite=lax" in set_cookie
    assert "path=/" in set_cookie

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

    # Valid credentials -> 200 + sessionId cookie
    ok = client.post(
        "/auth/signin-using-password",
        json={"email": "BOB@example.com", "password": "secretpassword123"},
    )
    assert ok.status_code == 200
    assert ok.json()["email"] == "bob@example.com"
    assert "sessionId" in ok.cookies

    # Wrong password -> 401
    wrong_pw = client.post(
        "/auth/signin-using-password",
        json={"email": "bob@example.com", "password": "wrong"},
    )
    assert wrong_pw.status_code == 401

    # Unknown email -> same 401
    unknown = client.post(
        "/auth/signin-using-password",
        json={"email": "nobody@example.com", "password": "secretpassword123"},
    )
    assert unknown.status_code == 401
    assert wrong_pw.json() == unknown.json()

    # Google-only account (password_hash=None) -> same 401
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


def test_auth_me_and_logout(client: TestClient) -> None:
    # Missing cookie -> 401
    assert client.get("/auth/me").status_code == 401

    # Invalid cookie -> 401
    client.cookies.set("sessionId", "not-a-jwt")
    assert client.get("/auth/me").status_code == 401

    # Expired cookie -> 401
    expired = jwt.encode(
        {
            "sub": "user-1",
            "iat": datetime.now(UTC) - timedelta(days=8),
            "exp": datetime.now(UTC) - timedelta(days=1),
        },
        config.auth.jwt_secret,
        algorithm=config.auth.jwt_algorithm,
    )
    client.cookies.set("sessionId", expired)
    assert client.get("/auth/me").status_code == 401
    client.cookies.clear()

    # Valid signup -> /auth/me returns 200
    signup = client.post(
        "/auth/signup-using-password",
        json={"email": "carol@example.com", "password": "carolpassword123"},
    )
    user_id = signup.json()["id"]
    me = client.get("/auth/me")
    assert me.status_code == 200
    assert me.json() == {"id": user_id, "email": "carol@example.com"}

    # Logout -> 204 and clears cookie
    out = client.post("/auth/logout")
    assert out.status_code == 204
    assert "max-age=0" in out.headers["set-cookie"].lower()

    # Subsequent /auth/me without cookie -> 401
    assert client.get("/auth/me").status_code == 401


def test_google_oauth_flows(client: TestClient, fake_db: _FakeAsyncSession) -> None:
    fake_client = SimpleNamespace(
        authorize_redirect=AsyncMock(
            return_value=SimpleNamespace(status_code=302, headers={})
        ),
        authorize_access_token=AsyncMock(),
    )

    with patch("apps.api.auth.router.get_google_client", return_value=fake_client):
        # 1. New Google user -> creates user, sets cookie, redirects 303 to /new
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
        assert "sessionId" in resp.cookies
        assert len(fake_db.users) == 1

        # 2. Existing Google user -> signs in, redirects 303 to /new
        client.cookies.clear()
        resp2 = client.get("/auth/google")
        assert resp2.status_code == 303
        assert resp2.headers["location"] == "/new"
        assert "sessionId" in resp2.cookies
        assert len(fake_db.users) == 1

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
