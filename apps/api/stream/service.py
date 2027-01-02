"""Service layer for SSE streaming concurrency control, quota checks, and usage tracking."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi import HTTPException, status
from opentelemetry import trace
from opentelemetry.trace import StatusCode
from sqlalchemy import func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth.exceptions import UnauthorizedError
from apps.api.config import config
from apps.api.database.setup import SessionLocal
from apps.api.database.tables import Run, RunStatus, Threads, UsageEvents, User
from apps.api.logging import get_logger
from apps.api.metrics import (
    RATE_LIMIT_EXCEEDED_TOTAL,
    RUNS_COMPLETED_TOTAL,
    RUNS_REJECTED_TOTAL,
    SSE_ACTIVE_STREAMS,
    SSE_STREAM_DURATION_SECONDS,
    SSE_TTFT_SECONDS,
    USAGE_RECORDING_ERRORS_TOTAL,
)
from apps.api.stream.events import (
    RESPONSE_STREAM_NODES,
    _build_initial_state,
    _extract_chunk_text,
    _extract_node_details,
    _extract_partial_json_string,
)
from apps.api.telemetry import traced
from constitution_rag.workflow import build_langfuse_config, get_workflow

logger = get_logger(__name__)
tracer = trace.get_tracer(__name__)

GENERIC_STREAM_ERROR_MESSAGE = "An error occurred while processing your request."
QUOTA_EXCEEDED_MESSAGE = "Token usage limit exceeded"
TIMEOUT_ERROR_MESSAGE = "Request timed out."


class QuotaExceededError(Exception):
    """Raised by the per-node token callback when the user hits their token limit."""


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


@traced("stream.check_thread_ownership")
async def _check_thread_ownership(
    session: AsyncSession,
    user_id: str,
    thread_id: str,
) -> bool:
    """Verify read-only thread ownership. Return True if the thread row already exists."""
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
        return True

    if await _checkpoint_exists(thread_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found",
        )
    return False


@traced("stream.acquire_run_slot")
async def _acquire_run_slot(
    session: AsyncSession,
    user_id: str,
    thread_id: str,
    query: str,
    thread_exists: bool,
) -> str:
    """Lock user row, reap stale runs, enforce concurrency & quota, and insert a running Run."""
    # Lock the user row to serialize concurrent admission checks for this user.
    user_result = await session.execute(
        select(User.user_id).where(User.user_id == user_id).with_for_update()
    )
    if user_result.scalar_one_or_none() is None:
        await session.rollback()
        raise UnauthorizedError()

    stale_cutoff = func.now() - timedelta(seconds=config.runs.stale_timeout_seconds)
    await session.execute(
        update(Run)
        .where(
            Run.user_id == user_id,
            Run.status == RunStatus.RUNNING,
            Run.started_at < stale_cutoff,
        )
        .values(status=RunStatus.FAILED, finished_at=func.now())
    )

    active_count_result = await session.execute(
        select(func.count(Run.run_id)).where(
            Run.user_id == user_id,
            Run.status == RunStatus.RUNNING,
        )
    )
    active_count = int(active_count_result.scalar_one())
    if active_count >= config.runs.max_concurrent_runs:
        await session.commit()
        RUNS_REJECTED_TOTAL.labels(reason="max_concurrent").inc()
        logger.warning(
            "max_concurrent_runs_exceeded",
            user_id=user_id,
            active_runs=active_count,
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many concurrent runs",
        )

    window_start = datetime.now(UTC) - timedelta(hours=config.usage.window_hours)
    input_used, output_used = await _get_window_usage(session, user_id, window_start)
    if (
        input_used >= config.usage.input_token_limit
        or output_used >= config.usage.output_token_limit
    ):
        await session.commit()
        if input_used >= config.usage.input_token_limit:
            RATE_LIMIT_EXCEEDED_TOTAL.labels(limit_type="input").inc()
        if output_used >= config.usage.output_token_limit:
            RATE_LIMIT_EXCEEDED_TOTAL.labels(limit_type="output").inc()
        RUNS_REJECTED_TOTAL.labels(reason="quota_exceeded").inc()
        logger.warning(
            "rate_limit_exceeded",
            user_id=user_id,
            input_used=input_used,
            output_used=output_used,
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=QUOTA_EXCEEDED_MESSAGE,
        )

    if not thread_exists:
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

        recheck_result = await session.execute(
            select(Threads.user_id).where(Threads.thread_id == thread_id)
        )
        owner_id = recheck_result.scalar_one_or_none()
        if owner_id != user_id:
            await session.rollback()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Thread not found",
            )

    run_id = str(uuid4())
    session.add(
        Run(
            run_id=run_id,
            user_id=user_id,
            thread_id=thread_id,
            status=RunStatus.RUNNING,
        )
    )
    try:
        await session.commit()
    except IntegrityError:
        # Enforced by partial unique index uq_runs_thread_id_running.
        await session.rollback()
        RUNS_REJECTED_TOTAL.labels(reason="thread_busy").inc()
        logger.warning(
            "thread_run_conflict",
            user_id=user_id,
            thread_id=thread_id,
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A run is already in progress for this thread",
        )

    return run_id


@traced("stream.record_node_tokens")
async def _record_node_tokens_and_check_quota(
    user_id: str,
    thread_id: str,
    in_tokens: int,
    out_tokens: int,
) -> tuple[int, int, bool]:
    """Atomically insert one node's tokens and check the user's sliding-window quota."""
    window_start = datetime.now(UTC) - timedelta(hours=config.usage.window_hours)

    inserted = (
        insert(UsageEvents)
        .values(
            usage_event_id=str(uuid4()),
            user_id=user_id,
            thread_id=thread_id,
            input_token_count=max(0, int(in_tokens)),
            output_token_count=max(0, int(out_tokens)),
        )
        .returning(UsageEvents.input_token_count, UsageEvents.output_token_count)
        .cte("inserted")
    )
    inserted_in = select(inserted.c.input_token_count).scalar_subquery()
    inserted_out = select(inserted.c.output_token_count).scalar_subquery()

    totals = (
        select(
            (
                func.coalesce(func.sum(UsageEvents.input_token_count), 0)
                + inserted_in
            ).label("input_used"),
            (
                func.coalesce(func.sum(UsageEvents.output_token_count), 0)
                + inserted_out
            ).label("output_used"),
        )
        .where(
            UsageEvents.user_id == user_id,
            UsageEvents.created_at >= window_start,
        )
        .cte("totals")
    )

    stmt = select(
        totals.c.input_used,
        totals.c.output_used,
        (
            (totals.c.input_used >= config.usage.input_token_limit)
            | (totals.c.output_used >= config.usage.output_token_limit)
        ).label("quota_exceeded"),
    )

    async with SessionLocal() as session:
        result = await session.execute(stmt)
        row = result.one()
        await session.commit()
        return int(row.input_used), int(row.output_used), bool(row.quota_exceeded)


@traced("stream.finalize_run")
async def _finalize_run(
    run_id: str,
    thread_id: str,
    final_status: RunStatus,
    bump_thread_updated_at: bool = True,
    metric_status: str | None = None,
) -> None:
    """Set terminal run status (if still running) and optionally bump threads.updated_at."""
    try:
        async with SessionLocal() as session:
            await session.execute(
                update(Run)
                .where(Run.run_id == run_id, Run.status == RunStatus.RUNNING)
                .values(status=final_status, finished_at=func.now())
            )
            if bump_thread_updated_at:
                await session.execute(
                    update(Threads)
                    .where(Threads.thread_id == thread_id)
                    .values(updated_at=func.now())
                )
            await session.commit()
        RUNS_COMPLETED_TOTAL.labels(status=metric_status or final_status.value).inc()
    except Exception:
        USAGE_RECORDING_ERRORS_TOTAL.inc()
        logger.exception(
            "run_finalization_failed",
            run_id=run_id,
            thread_id=thread_id,
            final_status=final_status.value,
        )


async def stream_workflow(
    user_id: str,
    thread_id: str,
    user_query: str,
    verify_answer: bool = False,
    run_id: str | None = None,
):
    """Stream SSE events for one workflow turn with timeout, per-node quota check, and run finalization."""
    before_in = 0
    before_out = 0
    started = False
    finalized = False
    stream_start = time.perf_counter()
    first_token_seen = False
    outcome = "client_disconnect"
    final_status = RunStatus.FAILED
    metric_status: str | None = "cancelled"
    SSE_ACTIVE_STREAMS.inc()

    async def _on_tokens_used(in_tokens: int, out_tokens: int) -> None:
        input_used, output_used, quota_exceeded = (
            await _record_node_tokens_and_check_quota(
                user_id=user_id,
                thread_id=thread_id,
                in_tokens=in_tokens,
                out_tokens=out_tokens,
            )
        )
        if quota_exceeded:
            if input_used >= config.usage.input_token_limit:
                RATE_LIMIT_EXCEEDED_TOTAL.labels(limit_type="input").inc()
            if output_used >= config.usage.output_token_limit:
                RATE_LIMIT_EXCEEDED_TOTAL.labels(limit_type="output").inc()
            logger.warning(
                "quota_exceeded_mid_run",
                user_id=user_id,
                thread_id=thread_id,
                run_id=run_id,
                input_used=input_used,
                output_used=output_used,
            )
            raise QuotaExceededError(QUOTA_EXCEEDED_MESSAGE)

    with tracer.start_as_current_span(
        "stream.workflow",
        attributes={
            "app.user_id": user_id,
            "app.thread_id": thread_id,
            **({"app.run_id": run_id} if run_id else {}),
        },
    ) as span:
        try:
            async with asyncio.timeout(config.runs.timeout_seconds):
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
                    configurable = dict(run_config.get("configurable") or {})
                    configurable["on_tokens_used"] = _on_tokens_used
                    run_config["configurable"] = configurable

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
                            text_chunk = _extract_chunk_text(
                                getattr(message_chunk, "content", "")
                            )
                            if not text_chunk:
                                continue
                            if node_name != active_stream_node:
                                active_stream_node = node_name
                                stream_buffer = ""
                                last_streamed_text = ""
                            stream_buffer += text_chunk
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

                    final_status = RunStatus.COMPLETED
                    metric_status = RunStatus.COMPLETED.value
                    outcome = "completed"
                    finalized = True
                    if run_id is not None:
                        await _finalize_run(
                            run_id=run_id,
                            thread_id=thread_id,
                            final_status=RunStatus.COMPLETED,
                            bump_thread_updated_at=True,
                        )
                    logger.info(
                        "stream_completed",
                        user_id=user_id,
                        thread_id=thread_id,
                        run_id=run_id,
                        input_tokens_delta=delta_in,
                        output_tokens_delta=delta_out,
                    )

                    yield f"event: done\ndata: {json.dumps({'response': ai_response, 'in_tokens': after_in, 'out_tokens': after_out, 'route': route, 'contexts': contexts, 'web_searched': web_searched, 'is_grounded': is_grounded, 'is_answer_relevant': is_answer_relevant})}\n\n"

        except QuotaExceededError:
            outcome = "quota_exceeded"
            final_status = RunStatus.QUOTA_EXCEEDED
            metric_status = RunStatus.QUOTA_EXCEEDED.value
            span.set_status(StatusCode.ERROR, QUOTA_EXCEEDED_MESSAGE)
            yield f"event: error\ndata: {json.dumps({'message': QUOTA_EXCEEDED_MESSAGE})}\n\n"
        except TimeoutError as exc:
            outcome = "timeout"
            final_status = RunStatus.FAILED
            metric_status = "timeout"
            span.record_exception(exc)
            span.set_status(StatusCode.ERROR, TIMEOUT_ERROR_MESSAGE)
            logger.warning(
                "stream_timed_out",
                user_id=user_id,
                thread_id=thread_id,
                run_id=run_id,
                timeout_seconds=config.runs.timeout_seconds,
            )
            yield f"event: error\ndata: {json.dumps({'message': TIMEOUT_ERROR_MESSAGE})}\n\n"
        except Exception as exc:
            outcome = "error"
            final_status = RunStatus.FAILED
            metric_status = RunStatus.FAILED.value
            span.record_exception(exc)
            span.set_status(StatusCode.ERROR, str(exc))
            logger.exception(
                "stream_failed",
                user_id=user_id,
                thread_id=thread_id,
                run_id=run_id,
            )
            yield f"event: error\ndata: {json.dumps({'message': GENERIC_STREAM_ERROR_MESSAGE})}\n\n"
        finally:
            span.set_attribute("stream.outcome", outcome)
            SSE_ACTIVE_STREAMS.dec()
            SSE_STREAM_DURATION_SECONDS.labels(outcome=outcome).observe(
                time.perf_counter() - stream_start
            )
            if not finalized and run_id is not None:
                finalized = True
                task = asyncio.create_task(
                    _finalize_run(
                        run_id=run_id,
                        thread_id=thread_id,
                        final_status=final_status,
                        bump_thread_updated_at=started,
                        metric_status=metric_status,
                    )
                )
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    pass
