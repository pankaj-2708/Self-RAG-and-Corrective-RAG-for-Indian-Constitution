"""Password hashing, JWT issuance/verification, and session cookie helpers."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Response

from apps.api.auth.exceptions import UnauthorizedError
from apps.api.config import config
from apps.api.telemetry import traced

_password_hasher = PasswordHasher()


def normalize_email(email: str) -> str:
    """Normalize an email address to trimmed lowercase."""
    return email.strip().lower()


def _peppered_password(password: str) -> str:
    """Compute HMAC-SHA256 digest of the password using the configured pepper."""
    return hmac.new(
        config.auth.password_pepper.encode("utf-8"),
        password.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


@traced("auth.hash_password")
def hash_password(password: str) -> str:
    """Hash a password with HMAC-SHA256 pepper followed by Argon2."""
    return _password_hasher.hash(_peppered_password(password))


@traced("auth.verify_password")
def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    try:
        return _password_hasher.verify(password_hash, _peppered_password(password))
    except (VerifyMismatchError, InvalidHashError):
        return False


def generate_refresh_secret() -> str:
    """Generate a cryptographically random refresh token secret."""
    return secrets.token_urlsafe(32)


def hash_refresh_secret(secret: str) -> str:
    """Return the SHA-256 hex digest of a refresh token secret."""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def format_refresh_token(session_id: UUID, secret: str) -> str:
    """Format the refreshToken cookie value as <sid>.<secret>."""
    return f"{session_id}.{secret}"


def parse_refresh_token(token: str) -> tuple[UUID, str]:
    """Parse <sid>.<secret> from the refreshToken cookie or raise UnauthorizedError."""
    parts = token.split(".", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise UnauthorizedError()
    try:
        sid = UUID(parts[0])
    except ValueError as exc:
        raise UnauthorizedError() from exc
    return sid, parts[1]


def verify_token_hash(presented_hash: str, expected_hash: str) -> bool:
    """Compare two hex digests in constant time."""
    return hmac.compare_digest(presented_hash, expected_hash)


def create_access_token(user_id: str, session_id: UUID | str) -> str:
    """Create a short-lived signed JWT containing sub, sid, iat, and exp claims."""
    now = datetime.now(UTC)
    payload = {
        "sub": user_id,
        "sid": str(session_id),
        "iat": now,
        "exp": now + timedelta(seconds=config.auth.access_ttl_seconds),
    }
    return jwt.encode(
        payload,
        config.auth.jwt_secret,
        algorithm=config.auth.jwt_algorithm,
    )


def decode_access_token(token: str) -> str:
    """Validate a JWT (including sid) and return its subject (user_id)."""
    try:
        payload = jwt.decode(
            token,
            config.auth.jwt_secret,
            algorithms=[config.auth.jwt_algorithm],
        )
    except jwt.PyJWTError as exc:
        raise UnauthorizedError() from exc

    sub = payload.get("sub")
    sid = payload.get("sid")
    if not isinstance(sub, str) or not sub or not isinstance(sid, str) or not sid:
        raise UnauthorizedError()
    try:
        UUID(sid)
    except ValueError as exc:
        raise UnauthorizedError() from exc
    return sub


def set_session_cookie(response: Response, token: str) -> None:
    """Attach the short-lived sessionId JWT cookie to a response."""
    response.set_cookie(
        key=config.auth.cookie_name,
        value=token,
        max_age=config.auth.access_ttl_seconds,
        httponly=True,
        samesite=config.auth.cookie_samesite,
        secure=config.auth.cookie_secure,
        path=config.auth.cookie_path,
    )


def set_refresh_cookie(
    response: Response,
    token: str,
    max_age: int | None = None,
) -> None:
    """Attach the refreshToken cookie scoped to /api/auth/session."""
    response.set_cookie(
        key=config.auth.refresh_cookie_name,
        value=token,
        max_age=config.auth.refresh_ttl_seconds if max_age is None else max_age,
        httponly=True,
        samesite=config.auth.cookie_samesite,
        secure=config.auth.cookie_secure,
        path=config.auth.refresh_cookie_path,
    )


def clear_session_cookie(response: Response) -> None:
    """Expire the sessionId cookie on a response."""
    response.delete_cookie(
        key=config.auth.cookie_name,
        httponly=True,
        samesite=config.auth.cookie_samesite,
        secure=config.auth.cookie_secure,
        path=config.auth.cookie_path,
    )


def clear_refresh_cookie(response: Response) -> None:
    """Expire the refreshToken cookie using the same path it was set with."""
    response.delete_cookie(
        key=config.auth.refresh_cookie_name,
        httponly=True,
        samesite=config.auth.cookie_samesite,
        secure=config.auth.cookie_secure,
        path=config.auth.refresh_cookie_path,
    )
