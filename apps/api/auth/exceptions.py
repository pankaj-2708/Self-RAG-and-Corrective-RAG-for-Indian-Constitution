"""Custom authentication exceptions and FastAPI exception handler."""

from __future__ import annotations

from fastapi import Request, status
from fastapi.responses import JSONResponse, RedirectResponse, Response

from apps.api.logging import get_logger
from apps.api.metrics import AUTH_FAILURES_TOTAL

logger = get_logger(__name__)


class AuthError(Exception):
    """Base authentication error converted by a single FastAPI exception handler."""

    status_code: int = status.HTTP_401_UNAUTHORIZED
    detail: str = "Authentication failed"
    redirect_url: str | None = None

    def __init__(
        self,
        detail: str | None = None,
        status_code: int | None = None,
        redirect_url: str | None = None,
    ) -> None:
        if detail is not None:
            self.detail = detail
        if status_code is not None:
            self.status_code = status_code
        if redirect_url is not None:
            self.redirect_url = redirect_url
        super().__init__(self.detail)


class EmailAlreadyExistsError(AuthError):
    """Raised when registering with an email that is already taken."""

    status_code = status.HTTP_409_CONFLICT
    detail = "Email already exists"


class InvalidCredentialsError(AuthError):
    """Raised for unknown email, wrong password, or passwordless Google accounts."""

    status_code = status.HTTP_401_UNAUTHORIZED
    detail = "Invalid email or password"


class UnauthorizedError(AuthError):
    """Raised when the session cookie is missing, invalid, or expired."""

    status_code = status.HTTP_401_UNAUTHORIZED
    detail = "Not authenticated"


class OAuthFailedError(AuthError):
    """Raised when Google OIDC authentication fails or is unverified."""

    status_code = status.HTTP_303_SEE_OTHER
    detail = "Google authentication failed"
    redirect_url = "/signup?error=oauth_failed"


class AccountExistsOAuthError(AuthError):
    """Raised when Google OIDC email matches an existing non-Google account."""

    status_code = status.HTTP_303_SEE_OTHER
    detail = "Account already exists"
    redirect_url = "/signup?error=account_exists"


async def auth_error_handler(request: Request, exc: AuthError) -> Response:
    """Convert AuthError subclasses into JSON or 303 redirect responses."""
    AUTH_FAILURES_TOTAL.labels(reason=type(exc).__name__).inc()
    logger.warning(
        "auth_error",
        error=type(exc).__name__,
        status_code=exc.status_code,
        detail=exc.detail,
        path=request.url.path,
    )
    if exc.redirect_url is not None:
        return RedirectResponse(url=exc.redirect_url, status_code=exc.status_code)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
