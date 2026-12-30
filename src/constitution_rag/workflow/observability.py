import os
from typing import Any

import structlog
from langfuse import get_client
from langfuse.langchain import CallbackHandler

logger = structlog.get_logger(__name__)

_FALSE_VALUES = {"0", "false", "no", "off"}


def is_langfuse_enabled() -> bool:
    """Return True when Langfuse tracing is enabled and credentials are present."""
    enabled_raw = os.getenv("LANGFUSE_TRACING_ENABLED", "true").strip().lower()
    if enabled_raw in _FALSE_VALUES:
        return False
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    return bool(public_key and secret_key)


def get_langfuse_handler() -> CallbackHandler | None:
    """Create a Langfuse LangChain callback handler when configured."""
    if not is_langfuse_enabled():
        return None
    try:
        return CallbackHandler()
    except Exception:
        logger.warning("Failed to initialize Langfuse CallbackHandler", exc_info=True)
        return None


def build_langfuse_config(
    thread_id: str | None = None,
    *,
    user_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a LangGraph runnable config with optional Langfuse metadata/callbacks."""
    config: dict[str, Any] = {}
    if thread_id:
        config["configurable"] = {"thread_id": thread_id}

    merged_metadata: dict[str, Any] = dict(metadata) if metadata else {}
    if thread_id:
        merged_metadata.setdefault("langfuse_session_id", thread_id)
    if user_id:
        merged_metadata.setdefault("langfuse_user_id", user_id)
    if tags:
        merged_metadata.setdefault("langfuse_tags", tags)

    if merged_metadata:
        config["metadata"] = merged_metadata

    handler = get_langfuse_handler()
    if handler is not None:
        config["callbacks"] = [handler]

    return config


def flush_langfuse() -> None:
    """Flush buffered Langfuse events if tracing is enabled."""
    if not is_langfuse_enabled():
        return
    try:
        get_client().flush()
    except Exception:
        logger.warning("Failed to flush Langfuse client", exc_info=True)
