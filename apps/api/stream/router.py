"""Protected SSE streaming route."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth.dependencies import get_current_user
from apps.api.auth.exceptions import UnauthorizedError
from apps.api.auth.schemas import ErrorResponse
from apps.api.database.setup import get_session
from apps.api.database.tables import User
from apps.api.stream.schemas import StreamRequest
from apps.api.stream.service import (
    QUOTA_EXCEEDED_MESSAGE,
    _acquire_run_slot,
    _check_thread_ownership,
    stream_workflow,
)

router = APIRouter(tags=["stream"])

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

_UNAUTHORIZED_RESPONSE = {
    "model": ErrorResponse,
    "description": "Missing, invalid, or expired `sessionId` cookie, or user not found.",
    "content": {
        "application/json": {"example": {"detail": UnauthorizedError.detail}}
    },
}

_NOT_FOUND_RESPONSE = {
    "model": ErrorResponse,
    "description": "Thread does not belong to the authenticated user.",
    "content": {"application/json": {"example": {"detail": "Thread not found"}}},
}

_CONFLICT_RESPONSE = {
    "model": ErrorResponse,
    "description": "Another run is already in progress for this thread.",
    "content": {
        "application/json": {
            "example": {"detail": "A run is already in progress for this thread"}
        }
    },
}

_RATE_LIMITED_RESPONSE = {
    "model": ErrorResponse,
    "description": "Too many concurrent runs or token usage limit exceeded over the usage window.",
    "content": {
        "application/json": {"example": {"detail": QUOTA_EXCEEDED_MESSAGE}}
    },
}


@router.post(
    "/stream",
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_200_OK: {
            "description": "Server-Sent Events stream of workflow progress and tokens.",
            "content": {"text/event-stream": {}},
        },
        status.HTTP_401_UNAUTHORIZED: _UNAUTHORIZED_RESPONSE,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_409_CONFLICT: _CONFLICT_RESPONSE,
        status.HTTP_429_TOO_MANY_REQUESTS: _RATE_LIMITED_RESPONSE,
    },
)
async def stream(
    payload: StreamRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> StreamingResponse:
    """Authenticate, check ownership, acquire run slot under user lock, and stream SSE events."""
    user_id = current_user.user_id
    thread_id_str = str(payload.thread_id)

    try:
        thread_exists = await _check_thread_ownership(session, user_id, thread_id_str)
        run_id = await _acquire_run_slot(
            session,
            user_id,
            thread_id_str,
            payload.query,
            thread_exists=thread_exists,
        )
    except HTTPException:
        await session.close()
        raise
    except Exception:
        await session.rollback()
        await session.close()
        raise

    await session.close()

    return StreamingResponse(
        stream_workflow(
            user_id,
            thread_id_str,
            payload.query,
            verify_answer=payload.verify_answer,
            run_id=run_id,
        ),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )
