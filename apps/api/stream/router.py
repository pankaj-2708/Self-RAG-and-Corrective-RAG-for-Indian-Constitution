"""Protected SSE streaming route with quota checks, ownership, and usage tracking."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from opentelemetry import trace
from opentelemetry.trace import StatusCode
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth.dependencies import get_current_user
from apps.api.auth.exceptions import UnauthorizedError
from apps.api.auth.schemas import ErrorResponse
from apps.api.config import config
from apps.api.database.setup import SessionLocal, get_session
from apps.api.database.tables import Threads, UsageEvents, User
from apps.api.logging import get_logger
from apps.api.metrics import (
    RATE_LIMIT_EXCEEDED_TOTAL,
    SSE_ACTIVE_STREAMS,
    SSE_STREAM_DURATION_SECONDS,
    SSE_TTFT_SECONDS,
    USAGE_RECORDING_ERRORS_TOTAL,
)
from apps.api.stream.schemas import StreamRequest
from apps.api.telemetry import traced
from apps.api.stream.events import (
    RESPONSE_STREAM_NODES,
    _build_initial_state,
    _extract_chunk_text,
    _extract_node_details,
    _extract_partial_json_string,
)
from constitution_rag.workflow import build_langfuse_config, get_workflow

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)

router = APIRouter(tags=["stream"])

GENERIC_STREAM_ERROR_MESSAGE = "An error occurred while processing your request."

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

_RATE_LIMITED_RESPONSE = {
    "model": ErrorResponse,
    "description": "Input or output token usage exceeds the limit over the usage window.",
    "content": {
        "application/json": {"example": {"detail": "Token usage limit exceeded"}}
    },
}


def _extract_tokens_from_checkpoint(checkpoint_tuple) -> tuple[int, int]:
    """Read cumulative (input_tokens, output_tokens) from a LangGraph CheckpointTuple."""
    if checkpoint_tuple is None:
        return 0, 0
    checkpoint = getattr(checkpoint_tuple, "checkpoint", None) or {}
    channel_values = checkpoint.get("channel_values") or {}
    return (
        int(channel_values.get("input_tokens") or 0),
        int(channel_values.get("output_tokens") or 0),
    )


async def _checkpoint_exists(thread_id: str) -> bool:
    """Return True if a checkpoint already exists for the given thread_id."""
    async with get_workflow() as (_workflow, ck_ptr):
        existing = await ck_ptr.aget_tuple({"configurable": {"thread_id": thread_id}})
        return existing is not None


@traced("stream.check_quota")
async def _get_window_usage(
    session: AsyncSession,
    user_id: str,
    window_start: datetime,
) -> tuple[int, int]:
    """Return (input_used, output_used) token totals for user_id since window_start."""
    result = await session.execute(
        select(
            func.coalesce(func.sum(UsageEvents.input_token_count), 0).label(
                "input_used"
            ),
            func.coalesce(func.sum(UsageEvents.output_token_count), 0).label(
                "output_used"
            ),
        ).where(
            UsageEvents.user_id == user_id,
            UsageEvents.created_at >= window_start,
        )
    )
    row = result.one()
    return int(row.input_used), int(row.output_used)


@traced("stream.ensure_ownership")
async def _ensure_thread_ownership(
    session: AsyncSession,
    user_id: str,
    thread_id: str,
    query: str,
) -> None:
    """Verify thread ownership or create a new thread row safely under concurrency."""
    row_result = await session.execute(
        select(Threads.user_id).where(Threads.thread_id == thread_id)
    )
    owner_id = row_result.scalar_one_or_none()

    if owner_id is not None:
        if owner_id != user_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Thread not found",
            )
        return

    if await _checkpoint_exists(thread_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found",
        )

    title = query[: config.usage.thread_title_length]
    insert_stmt = (
        pg_insert(Threads)
        .values(
            thread_id=thread_id,
            user_id=user_id,
            title=title,
        )
        .on_conflict_do_nothing(index_elements=[Threads.thread_id])
    )
    await session.execute(insert_stmt)
    await session.commit()

    recheck_result = await session.execute(
        select(Threads.user_id).where(Threads.thread_id == thread_id)
    )
    owner_id = recheck_result.scalar_one_or_none()
    if owner_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found",
        )


@traced("stream.finalize_usage")
async def _finalize_usage(
    user_id: str,
    thread_id: str,
    before_in: int,
    before_out: int,
    after_in: int | None = None,
    after_out: int | None = None,
) -> None:
    """Record the message token delta and explicitly bump threads.updated_at."""
    try:
        if after_in is None or after_out is None:
            async with get_workflow() as (_workflow, ck_ptr):
                latest = await ck_ptr.aget_tuple(
                    {"configurable": {"thread_id": thread_id}}
                )
                after_in, after_out = _extract_tokens_from_checkpoint(latest)

        delta_in = max(0, after_in - before_in)
        delta_out = max(0, after_out - before_out)

        async with SessionLocal() as session:
            session.add(
                UsageEvents(
                    usage_event_id=str(uuid4()),
                    user_id=user_id,
                    thread_id=thread_id,
                    input_token_count=delta_in,
                    output_token_count=delta_out,
                )
            )
            await session.execute(
                update(Threads)
                .where(Threads.thread_id == thread_id)
                .values(updated_at=func.now())
            )
            await session.commit()
    except Exception:
        USAGE_RECORDING_ERRORS_TOTAL.inc()
        logger.exception(
            "usage_recording_failed",
            user_id=user_id,
            thread_id=thread_id,
        )


async def stream_workflow(
    user_id: str,
    thread_id: str,
    user_query: str,
    verify_answer: bool = False,
):
    """Stream SSE events for one workflow turn and record token usage exactly once."""
    before_in = 0
    before_out = 0
    started = False
    recorded = False
    stream_start = time.perf_counter()
    first_token_seen = False
    outcome = "client_disconnect"
    SSE_ACTIVE_STREAMS.inc()

    with tracer.start_as_current_span(
        "stream.workflow",
        attributes={
            "app.user_id": user_id,
            "app.thread_id": thread_id,
        },
    ) as span:
        try:
            async with get_workflow() as (workflow, ck_ptr):
                existing = await ck_ptr.aget_tuple(
                    {"configurable": {"thread_id": thread_id}}
                )
                before_in, before_out = _extract_tokens_from_checkpoint(existing)
                initial_state = _build_initial_state(
                    user_query, bool(existing), verify_answer=verify_answer
                )
                started = True

                active_stream_node: str | None = None
                stream_buffer = ""
                last_streamed_text = ""

                run_config = build_langfuse_config(
                    thread_id,
                    user_id=user_id,
                    tags=["api"],
                )
                async for mode, chunk in workflow.astream(
                    initial_state,
                    run_config,
                    stream_mode=["updates", "messages"],
                ):
                    if mode == "updates":
                        if not chunk:
                            continue
                        for node_name, node_data in chunk.items():
                            details = _extract_node_details(node_name, node_data)
                            yield f"event: node_complete\ndata: {json.dumps({'node': node_name, 'details': details})}\n\n"
                            if node_name == active_stream_node:
                                active_stream_node = None
                                stream_buffer = ""
                                last_streamed_text = ""
                    elif mode == "messages":
                        message_chunk, metadata = chunk
                        node_name = (metadata or {}).get("langgraph_node", "")
                        if node_name not in RESPONSE_STREAM_NODES:
                            continue
                        text = _extract_chunk_text(
                            getattr(message_chunk, "content", "")
                        )
                        if not text:
                            continue
                        if node_name != active_stream_node:
                            active_stream_node = node_name
                            stream_buffer = ""
                            last_streamed_text = ""
                        stream_buffer += text
                        json_field = RESPONSE_STREAM_NODES[node_name]
                        display_text = (
                            _extract_partial_json_string(stream_buffer, json_field)
                            if json_field
                            else stream_buffer
                        )
                        if display_text and display_text != last_streamed_text:
                            delta = (
                                display_text[len(last_streamed_text) :]
                                if display_text.startswith(last_streamed_text)
                                else display_text
                            )
                            last_streamed_text = display_text
                            if not first_token_seen:
                                first_token_seen = True
                                ttft_s = time.perf_counter() - stream_start
                                SSE_TTFT_SECONDS.observe(ttft_s)
                                span.set_attribute(
                                    "stream.ttft_ms", round(ttft_s * 1000, 2)
                                )
                            yield f"event: token\ndata: {json.dumps({'node': node_name, 'delta': delta, 'text': display_text})}\n\n"

                response = await workflow.aget_state(
                    config={"configurable": {"thread_id": thread_id}}
                )
                values = (response.values or {}) if response is not None else {}
                ai_response = values["generated_response"]
                after_in = int(values.get("input_tokens") or 0)
                after_out = int(values.get("output_tokens") or 0)
                route = values.get("retrieval_required")
                contexts = values.get("relevant_contexts") or []
                web_searched = values.get("web_searched", False)
                is_grounded = values.get("is_grounded")
                is_answer_relevant = values.get("is_answer_relevant")

                delta_in = max(0, after_in - before_in)
                delta_out = max(0, after_out - before_out)
                span.set_attribute("llm.input_tokens_delta", delta_in)
                span.set_attribute("llm.output_tokens_delta", delta_out)
                if route is not None:
                    span.set_attribute("rag.route", str(route))
                span.set_attribute("rag.web_searched", bool(web_searched))

                recorded = True
                await _finalize_usage(
                    user_id=user_id,
                    thread_id=thread_id,
                    before_in=before_in,
                    before_out=before_out,
                    after_in=after_in,
                    after_out=after_out,
                )
                logger.info(
                    "stream_completed",
                    user_id=user_id,
                    thread_id=thread_id,
                    input_tokens_delta=delta_in,
                    output_tokens_delta=delta_out,
                )

                outcome = "completed"
                yield f"event: done\ndata: {json.dumps({'response': ai_response, 'in_tokens': after_in, 'out_tokens': after_out, 'route': route, 'contexts': contexts, 'web_searched': web_searched, 'is_grounded': is_grounded, 'is_answer_relevant': is_answer_relevant})}\n\n"

        except Exception as exc:
            outcome = "error"
            span.record_exception(exc)
            span.set_status(StatusCode.ERROR, str(exc))
            logger.exception(
                "stream_failed",
                user_id=user_id,
                thread_id=thread_id,
            )
            yield f"event: error\ndata: {json.dumps({'message': GENERIC_STREAM_ERROR_MESSAGE})}\n\n"
        finally:
            span.set_attribute("stream.outcome", outcome)
            SSE_ACTIVE_STREAMS.dec()
            SSE_STREAM_DURATION_SECONDS.labels(outcome=outcome).observe(
                time.perf_counter() - stream_start
            )
            if started and not recorded:
                recorded = True
                task = asyncio.create_task(
                    _finalize_usage(
                        user_id=user_id,
                        thread_id=thread_id,
                        before_in=before_in,
                        before_out=before_out,
                    )
                )
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    pass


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
        status.HTTP_429_TOO_MANY_REQUESTS: _RATE_LIMITED_RESPONSE,
    },
)
async def stream(
    payload: StreamRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> StreamingResponse:
    """Enforce usage limits and thread ownership, then stream workflow SSE events."""
    user_id = current_user.user_id
    thread_id_str = str(payload.thread_id)

    window_start = datetime.now(UTC) - timedelta(hours=config.usage.window_hours)
    input_used, output_used = await _get_window_usage(session, user_id, window_start)

    if (
        input_used > config.usage.input_token_limit
        or output_used > config.usage.output_token_limit
    ):
        if input_used > config.usage.input_token_limit:
            RATE_LIMIT_EXCEEDED_TOTAL.labels(limit_type="input").inc()
        if output_used > config.usage.output_token_limit:
            RATE_LIMIT_EXCEEDED_TOTAL.labels(limit_type="output").inc()
        logger.warning(
            "rate_limit_exceeded",
            user_id=user_id,
            input_used=input_used,
            output_used=output_used,
        )
        await session.close()
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Token usage limit exceeded",
        )

    try:
        await _ensure_thread_ownership(session, user_id, thread_id_str, payload.query)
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
        ),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )
