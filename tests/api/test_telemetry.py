"""Unit tests for API OpenTelemetry setup and structlog trace correlation."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from opentelemetry.sdk.trace import TracerProvider

from apps.api import telemetry
from apps.api.config import TelemetryConfig
from apps.api.logging import _add_otel_trace_context


def test_setup_telemetry_disabled() -> None:
    app = FastAPI()
    cfg = TelemetryConfig(enabled=False)
    with patch.object(telemetry, "configure_langfuse_tracer_provider") as mock_lf:
        result = telemetry.setup_telemetry(app, telemetry_config=cfg)
    assert result is None
    mock_lf.assert_not_called()


def test_setup_telemetry_instruments_all_five_and_shares_provider() -> None:
    app = FastAPI()
    engine = MagicMock()
    engine.sync_engine = object()
    cfg = TelemetryConfig(
        enabled=True,
        service_name="test-api",
        service_version="1.2.3",
        otlp_endpoint="http://collector:4317",
        otlp_insecure=True,
        sample_rate=0.5,
    )

    telemetry._libraries_instrumented = False
    try:
        with (
            patch.object(telemetry, "OTLPSpanExporter") as mock_exporter,
            patch.object(telemetry, "BatchSpanProcessor"),
            patch.object(telemetry.trace, "set_tracer_provider") as mock_set_tp,
            patch.object(
                telemetry, "configure_langfuse_tracer_provider"
            ) as mock_lf,
            patch.object(telemetry.FastAPIInstrumentor, "instrument_app") as mock_fa,
            patch.object(telemetry, "SQLAlchemyInstrumentor") as mock_sa,
            patch.object(telemetry, "HTTPXClientInstrumentor") as mock_httpx,
            patch.object(telemetry, "PsycopgInstrumentor") as mock_pg,
            patch.object(telemetry, "BotocoreInstrumentor") as mock_boto,
        ):
            provider = telemetry.setup_telemetry(
                app, engine=engine, telemetry_config=cfg
            )
            assert isinstance(provider, TracerProvider)
            mock_exporter.assert_called_once_with(
                endpoint="http://collector:4317",
                insecure=True,
            )
            mock_set_tp.assert_called_once_with(provider)
            mock_lf.assert_called_once()
            assert mock_lf.call_args.kwargs["tracer_provider"] is provider
            mock_fa.assert_called_once()
            mock_sa.return_value.instrument.assert_called_once_with(
                engine=engine.sync_engine,
                tracer_provider=provider,
            )
            mock_httpx.return_value.instrument.assert_called_once_with(
                tracer_provider=provider
            )
            mock_pg.return_value.instrument.assert_called_once_with(
                tracer_provider=provider
            )
            mock_boto.return_value.instrument.assert_called_once_with(
                tracer_provider=provider
            )
    finally:
        telemetry._provider = None
        telemetry._libraries_instrumented = False


def test_shutdown_telemetry_flushes_and_shuts_down() -> None:
    fake_provider = MagicMock()
    telemetry._provider = fake_provider
    with patch.object(telemetry, "flush_langfuse") as mock_flush:
        telemetry.shutdown_telemetry()
    mock_flush.assert_called_once()
    fake_provider.force_flush.assert_called_once()
    fake_provider.shutdown.assert_called_once()
    assert telemetry._provider is None


def test_add_otel_trace_context_processor() -> None:
    event = _add_otel_trace_context(None, "info", {"event": "outside"})
    assert "trace_id" not in event
    assert "span_id" not in event

    provider = TracerProvider()
    tracer = provider.get_tracer(__name__)
    with tracer.start_as_current_span("test-span") as span:
        enriched = _add_otel_trace_context(None, "info", {"event": "inside"})
        ctx = span.get_span_context()
        assert enriched["trace_id"] == format(ctx.trace_id, "032x")
        assert enriched["span_id"] == format(ctx.span_id, "016x")


def test_traced_sync_and_async_and_set_span_attributes() -> None:
    import asyncio
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    with (
        patch.object(
            telemetry.trace, "get_tracer", return_value=provider.get_tracer(__name__)
        ),
    ):

        @telemetry.traced("sample.sync")
        def sync_fn(x: int) -> int:
            telemetry.set_span_attributes(**{"app.user_id": "u-1", "skip": None})
            return x + 1

        @telemetry.traced("sample.async")
        async def async_fn(x: int) -> int:
            telemetry.set_span_attributes(**{"http.cache_hit": True})
            return x * 2

        assert sync_fn(2) == 3
        assert asyncio.run(async_fn(3)) == 6

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"sample.sync", "sample.async"}
    assert spans["sample.sync"].attributes["app.user_id"] == "u-1"
    assert "skip" not in spans["sample.sync"].attributes
    assert spans["sample.async"].attributes["http.cache_hit"] is True
