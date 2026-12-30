"""OpenTelemetry tracing setup for the API service.

Configures a single global TracerProvider that exports all API/DB/HTTP/AWS/LLM
spans via OTLP gRPC to the OpenTelemetry Collector (for Tempo/Grafana), and
shares that provider with Langfuse so LLM spans are also exported to Langfuse
Cloud without creating a competing TracerProvider.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, TypeVar

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.botocore import BotocoreInstrumentor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.psycopg import PsycopgInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from sqlalchemy.ext.asyncio import AsyncEngine

from apps.api.config import TelemetryConfig, config
from apps.api.logging import get_logger
from constitution_rag.workflow.observability import (
    configure_langfuse_tracer_provider,
    flush_langfuse,
)

logger = get_logger(__name__)

EXCLUDED_URLS = "/metrics,/docs,/openapi.json,/redoc"

_provider: TracerProvider | None = None
_libraries_instrumented = False
_F = TypeVar("_F", bound=Callable[..., Any])


def set_span_attributes(**attributes: Any) -> None:
    """Attach attributes to the currently active span if it is recording."""
    span = trace.get_current_span()
    if span is None or not span.is_recording():
        return
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(key, value)


def traced(span_name: str) -> Callable[[_F], _F]:
    """Wrap a sync or async function in a child OpenTelemetry span."""

    def decorator(func: _F) -> _F:
        tracer = trace.get_tracer(func.__module__)
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with tracer.start_as_current_span(span_name):
                    return await func(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with tracer.start_as_current_span(span_name):
                return func(*args, **kwargs)

        return sync_wrapper  # type: ignore[return-value]

    return decorator


def setup_telemetry(
    app: FastAPI,
    engine: AsyncEngine | None = None,
    telemetry_config: TelemetryConfig | None = None,
) -> TracerProvider | None:
    """Initialize OpenTelemetry tracing, auto-instrumentors, and Langfuse sharing."""
    global _provider, _libraries_instrumented

    cfg = telemetry_config or config.telemetry
    if not cfg.enabled:
        logger.info("telemetry_disabled")
        return None

    resource = Resource.create(
        {
            "service.name": cfg.service_name,
            "service.version": cfg.service_version,
            "deployment.environment": config.env.app_env,
        }
    )
    sampler = ParentBased(TraceIdRatioBased(cfg.sample_rate))
    provider = TracerProvider(resource=resource, sampler=sampler)

    exporter = OTLPSpanExporter(
        endpoint=cfg.otlp_endpoint,
        insecure=cfg.otlp_insecure,
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _provider = provider

    # Option A: Share the single global TracerProvider with Langfuse so its
    # filtered span processor only forwards Langfuse/LLM spans to Langfuse Cloud.
    configure_langfuse_tracer_provider(
        tracer_provider=provider,
        environment=config.env.app_env,
        release=cfg.service_version,
    )

    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=provider,
        excluded_urls=EXCLUDED_URLS,
    )

    if not _libraries_instrumented:
        if engine is not None:
            SQLAlchemyInstrumentor().instrument(
                engine=engine.sync_engine,
                tracer_provider=provider,
            )
        HTTPXClientInstrumentor().instrument(tracer_provider=provider)
        PsycopgInstrumentor().instrument(tracer_provider=provider)
        BotocoreInstrumentor().instrument(tracer_provider=provider)
        _libraries_instrumented = True

    logger.info(
        "telemetry_initialized",
        service_name=cfg.service_name,
        otlp_endpoint=cfg.otlp_endpoint,
        otlp_insecure=cfg.otlp_insecure,
        sample_rate=cfg.sample_rate,
    )
    return provider


def shutdown_telemetry() -> None:
    """Flush Langfuse and shut down the global OpenTelemetry TracerProvider."""
    global _provider

    flush_langfuse()

    if _provider is None:
        return

    try:
        _provider.force_flush()
        _provider.shutdown()
    except Exception:
        logger.warning("telemetry_shutdown_failed", exc_info=True)
    finally:
        _provider = None
