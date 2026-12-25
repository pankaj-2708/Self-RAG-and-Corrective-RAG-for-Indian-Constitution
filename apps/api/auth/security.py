"""Password hashing, JWT issuance/verification, and session cookie helpers."""

from __future__ import annotations

import hashlib
import hmac
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Response

from apps.api.auth.exceptions import UnauthorizedError
from apps.api.config import config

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


def hash_password(password: str) -> str:
    """Hash a password with HMAC-SHA256 pepper followed by Argon2."""
    return _password_hasher.hash(_peppered_password(password))


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    try:
        return _password_hasher.verify(password_hash, _peppered_password(password))
    except (VerifyMismatchError, InvalidHashError):
        return False


def create_access_token(user_id: str) -> str:
    """Create a signed JWT containing sub, iat, and exp claims."""
    now = datetime.now(UTC)
    payload = {
        "sub": user_id,
        "iat": now,
        "exp": now + timedelta(seconds=config.auth.session_ttl_seconds),
    }
    return jwt.encode(
        payload,
        config.auth.jwt_secret,
        algorithm=config.auth.jwt_algorithm,
    )


def decode_access_token(token: str) -> str:
    """Validate a JWT and return its subject (user_id), or raise UnauthorizedError."""
    try:
        payload = jwt.decode(
            token,
            config.auth.jwt_secret,
            algorithms=[config.auth.jwt_algorithm],
        )
    except jwt.PyJWTError as exc:
        raise UnauthorizedError() from exc

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub:
        raise UnauthorizedError()
    return sub


def set_session_cookie(response: Response, token: str) -> None:
    """Attach the sessionId JWT cookie to a response."""
    response.set_cookie(
        key=config.auth.cookie_name,
        value=token,
        max_age=config.auth.session_ttl_seconds,
        httponly=True,
        samesite=config.auth.cookie_samesite,
        secure=config.auth.cookie_secure,
        path=config.auth.cookie_path,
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
