"""Authentication package for FastAPI."""

from apps.api.auth.dependencies import get_current_user
from apps.api.auth.exceptions import AuthError, auth_error_handler
from apps.api.auth.router import router as auth_router

__all__ = [
    "AuthError",
    "auth_error_handler",
    "auth_router",
    "get_current_user",
]
