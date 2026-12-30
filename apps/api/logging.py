import logging
import os
import sys

import structlog
from opentelemetry import trace


def _add_otel_trace_context(_logger, _method_name, event_dict):
    """Attach active OpenTelemetry trace_id and span_id for log-trace correlation."""
    span = trace.get_current_span()
    span_context = span.get_span_context() if span is not None else None
    if span_context is not None and span_context.is_valid:
        event_dict["trace_id"] = format(span_context.trace_id, "032x")
        event_dict["span_id"] = format(span_context.span_id, "016x")
    return event_dict


def configure_logging(env: str | None = None) -> None:
    if env is None:
        env = os.getenv("APP_ENV", "development")

    if env == "production":
        renderer = structlog.processors.JSONRenderer()
        level = logging.INFO
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)
        level = logging.DEBUG

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            _add_otel_trace_context,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.ExceptionRenderer(),
            renderer,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(console_handler)


def get_logger(
    name: str | None = None,
    service: str = "constitution-rag-api",
    **default_bindings,
) -> structlog.stdlib.BoundLogger:
    env = os.getenv("APP_ENV", "development")
    logger = structlog.get_logger(name)
    return logger.bind(service=service, environment=env, **default_bindings)


log = get_logger("constitution-rag-api")
