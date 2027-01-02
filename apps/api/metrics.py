"""Prometheus metrics and FastAPI instrumentation for the API service."""

from __future__ import annotations

from fastapi import FastAPI
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

# Ensure workflow custom metrics are registered on the default REGISTRY even
# before a workflow execution occurs.
import constitution_rag.workflow.metrics  # noqa: F401

# --- SSE streaming metrics ---

SSE_ACTIVE_STREAMS = Gauge(
    "sse_active_streams",
    "Number of currently active SSE /stream connections.",
)

SSE_TTFT_SECONDS = Histogram(
    "sse_ttft_seconds",
    "Time to first streamed token (TTFT) in seconds.",
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 10.0, 20.0, 45.0),
)

SSE_STREAM_DURATION_SECONDS = Histogram(
    "sse_stream_duration_seconds",
    "Total duration of an SSE /stream turn in seconds by outcome.",
    ["outcome"],
    buckets=(0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 45.0, 90.0, 180.0),
)

# --- Quota, persistence & auth metrics ---

RATE_LIMIT_EXCEEDED_TOTAL = Counter(
    "rate_limit_exceeded_total",
    "Total requests rejected due to token usage rate limits.",
    ["limit_type"],
)

USAGE_RECORDING_ERRORS_TOTAL = Counter(
    "usage_recording_errors_total",
    "Total failures while persisting token usage events to the database.",
)

AUTH_FAILURES_TOTAL = Counter(
    "auth_failures_total",
    "Total authentication or authorization failures by error type.",
    ["reason"],
)

RUNS_REJECTED_TOTAL = Counter(
    "runs_rejected_total",
    "Total runs rejected at admission by reason.",
    ["reason"],
)

RUNS_COMPLETED_TOTAL = Counter(
    "runs_completed_total",
    "Total runs finalized by terminal status.",
    ["status"],
)


def setup_prometheus(app: FastAPI) -> None:
    """Attach default HTTP + Python/process metrics and expose /metrics."""
    Instrumentator(
        should_group_status_codes=False,
        should_ignore_untemplated=True,
        should_respect_env_var=False,
        excluded_handlers=["/metrics"],
    ).instrument(app).expose(
        app,
        endpoint="/metrics",
        include_in_schema=False,
    )
