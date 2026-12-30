"""Protected routes for listing, loading, caching, and renaming user threads."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from opentelemetry import trace
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth.dependencies import get_current_user
from apps.api.auth.exceptions import UnauthorizedError
from apps.api.auth.schemas import ErrorResponse
from apps.api.config import config
from apps.api.database.setup import get_session
from apps.api.database.tables import Threads, User
from apps.api.logging import get_logger
from apps.api.telemetry import set_span_attributes
from apps.api.threads.schemas import (
    ListThreadsResponse,
    RenameThreadRequest,
    ThreadDetailResponse,
    ThreadMessage,
    ThreadSummary,
)
from constitution_rag.workflow import get_workflow

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)
router = APIRouter(tags=["threads"])

CACHE_CONTROL_HEADER = "private, no-cache"


def _compute_thread_etag(thread_id: str, updated_at: datetime, title: str) -> str:
    """Compute a quoted strong SHA-256 ETag from thread_id, updated_at, and title."""
    ts = (
        updated_at.astimezone(UTC).isoformat()
        if updated_at.tzinfo is not None
        else updated_at.isoformat()
    )
    digest = hashlib.sha256(f"{thread_id}|{ts}|{title}".encode("utf-8")).hexdigest()
    return f'"{digest}"'


def _etag_matches(if_none_match: str | None, current_etag: str) -> bool:
    """Return True if If-None-Match matches current_etag (ignoring weak W/ prefixes)."""
    if not if_none_match:
        return False

    for raw_tag in if_none_match.split(","):
        tag = raw_tag.strip()
        if not tag:
            continue
        if tag == "*":
            return True
        if tag.startswith("W/") or tag.startswith("w/"):
            tag = tag[2:].strip()
        if tag == current_etag:
            return True
    return False


def _format_messages(
    thread_id: str, raw_messages: list[BaseMessage]
) -> list[ThreadMessage]:
    """Extract only user and assistant messages in chronological order."""
    formatted: list[ThreadMessage] = []
    for index, msg in enumerate(raw_messages):
        if isinstance(msg, HumanMessage):
            role = "user"
        elif isinstance(msg, AIMessage):
            role = "assistant"
        else:
            continue

        msg_id = str(msg.id) if msg.id else f"{thread_id}:{index}"
        content = msg.content if isinstance(msg.content, str) else ""
        formatted.append(ThreadMessage(id=msg_id, role=role, content=content))
    return formatted


_UNAUTHORIZED_RESPONSE = {
    "model": ErrorResponse,
    "description": "Missing, invalid, or expired `sessionId` cookie, or user not found.",
    "content": {
        "application/json": {"example": {"detail": UnauthorizedError.detail}}
    },
}

_NOT_FOUND_RESPONSE = {
    "model": ErrorResponse,
    "description": "Thread does not exist or does not belong to the authenticated user.",
    "content": {"application/json": {"example": {"detail": "Thread not found"}}},
}

_CACHE_HEADERS_SPEC = {
    "Cache-Control": {
        "description": f"`{CACHE_CONTROL_HEADER}`",
        "schema": {"type": "string"},
    },
    "ETag": {
        "description": "Strong quoted SHA-256 ETag derived from `thread_id`, `updated_at`, and `title`.",
        "schema": {"type": "string"},
    },
}


@router.get(
    "/all-threads",
    status_code=status.HTTP_200_OK,
    response_model=ListThreadsResponse,
    responses={
        status.HTTP_401_UNAUTHORIZED: _UNAUTHORIZED_RESPONSE,
    },
)
async def list_threads(
    page: int = Query(default=1, ge=1),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> ListThreadsResponse:
    """Return a paginated list of the authenticated user's threads."""
    page_size = config.threads.page_size
    offset = (page - 1) * page_size

    result = await session.execute(
        select(Threads.thread_id, Threads.title)
        .where(Threads.user_id == current_user.user_id)
        .order_by(Threads.updated_at.desc(), Threads.thread_id.desc())
        .offset(offset)
        .limit(page_size + 1)
    )
    rows = result.all()

    has_more = len(rows) > page_size
    items = [
        ThreadSummary(thread_id=row.thread_id, title=row.title)
        for row in rows[:page_size]
    ]
    return ListThreadsResponse(threads=items, page=page, has_more=has_more)


@router.get(
    "/threads/{thread_id}",
    status_code=status.HTTP_200_OK,
    response_model=ThreadDetailResponse,
    responses={
        status.HTTP_200_OK: {
            "description": "Thread metadata and chronological user/assistant messages.",
            "headers": _CACHE_HEADERS_SPEC,
        },
        status.HTTP_304_NOT_MODIFIED: {
            "description": (
                "The thread has not changed since the ETag supplied in `If-None-Match`. "
                "Returns an empty body with cache headers."
            ),
            "headers": _CACHE_HEADERS_SPEC,
        },
        status.HTTP_401_UNAUTHORIZED: _UNAUTHORIZED_RESPONSE,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
    },
)
async def get_thread(
    thread_id: UUID,
    request: Request,
    response: Response,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> ThreadDetailResponse | Response:
    """Return a thread's title and chronological messages, with ETag revalidation."""
    thread_id_str = str(thread_id)
    set_span_attributes(**{"app.thread_id": thread_id_str})

    result = await session.execute(
        select(Threads.thread_id, Threads.title, Threads.updated_at).where(
            Threads.thread_id == thread_id_str,
            Threads.user_id == current_user.user_id,
        )
    )
    row = result.one_or_none()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found",
        )

    etag = _compute_thread_etag(row.thread_id, row.updated_at, row.title)
    cache_headers = {
        "Cache-Control": CACHE_CONTROL_HEADER,
        "ETag": etag,
    }

    if _etag_matches(request.headers.get("if-none-match"), etag):
        set_span_attributes(**{"http.cache_hit": True})
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=cache_headers)

    set_span_attributes(**{"http.cache_hit": False})
    with tracer.start_as_current_span(
        "threads.load_checkpoint",
        attributes={"app.thread_id": thread_id_str},
    ):
        async with get_workflow() as (workflow, _ck_ptr):
            state = await workflow.aget_state(
                config={"configurable": {"thread_id": thread_id_str}}
            )
    raw_messages = (state.values or {}).get("messages", []) if state else []

    response.headers.update(cache_headers)
    return ThreadDetailResponse(
        thread_id=row.thread_id,
        title=row.title,
        messages=_format_messages(thread_id_str, raw_messages),
    )


@router.patch(
    "/threads/{thread_id}",
    status_code=status.HTTP_200_OK,
    response_model=ThreadSummary,
    responses={
        status.HTTP_401_UNAUTHORIZED: _UNAUTHORIZED_RESPONSE,
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
    },
)
async def rename_thread(
    thread_id: UUID,
    payload: RenameThreadRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> ThreadSummary:
    """Rename an owned thread without modifying updated_at."""
    thread_id_str = str(thread_id)
    set_span_attributes(**{"app.thread_id": thread_id_str})

    try:
        stmt = (
            update(Threads)
            .where(
                Threads.thread_id == thread_id_str,
                Threads.user_id == current_user.user_id,
            )
            .values(title=payload.title, updated_at=Threads.updated_at)
            .returning(Threads.thread_id, Threads.title)
        )
        result = await session.execute(stmt)
        row = result.one_or_none()
        if row is None:
            await session.rollback()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Thread not found",
            )
        await session.commit()
    except HTTPException:
        raise
    except Exception:
        await session.rollback()
        logger.exception(
            "thread_rename_failed",
            user_id=current_user.user_id,
            thread_id=thread_id_str,
        )
        raise

    return ThreadSummary(thread_id=row.thread_id, title=row.title)
