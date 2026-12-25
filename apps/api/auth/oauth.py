"""Authlib OpenID Connect client setup for Google authentication."""

from __future__ import annotations

from authlib.integrations.starlette_client import OAuth, StarletteOAuth2App

from apps.api.auth.exceptions import OAuthFailedError
from apps.api.config import config

oauth = OAuth()

oauth.register(
    name="google",
    client_id=config.auth.google_client_id,
    client_secret=config.auth.google_client_secret,
    server_metadata_url=config.auth.google_server_metadata_url,
    client_kwargs={"scope": "openid email profile"},
)


def get_google_client() -> StarletteOAuth2App:
    """Return the configured Google OAuth client or raise OAuthFailedError."""
    if not config.auth.google_client_id or not config.auth.google_client_secret:
        raise OAuthFailedError()
    return oauth.create_client("google")
