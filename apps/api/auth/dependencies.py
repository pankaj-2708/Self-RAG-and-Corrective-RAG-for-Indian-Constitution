"""FastAPI dependencies for authenticating requests via JWT cookie."""

from __future__ import annotations

from fastapi import Depends, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth.exceptions import UnauthorizedError
from apps.api.auth.security import decode_access_token
from apps.api.config import config
from apps.api.database.setup import get_session
from apps.api.database.tables import User
from apps.api.telemetry import set_span_attributes


async def get_current_user(
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> User:
    """Resolve and return the authenticated User from the sessionId cookie."""
    token = request.cookies.get(config.auth.cookie_name)
    if not token:
        raise UnauthorizedError()

    user_id = decode_access_token(token)
    result = await session.execute(select(User).where(User.user_id == user_id))
    user = result.scalar_one_or_none()
    if user is None:
        raise UnauthorizedError()
    set_span_attributes(**{"app.user_id": user.user_id})
    return user
