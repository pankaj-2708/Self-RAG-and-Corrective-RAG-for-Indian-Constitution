"""Unit tests for Langfuse observability helpers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from constitution_rag.workflow import observability


class TestLangfuseObservability:
    @pytest.mark.parametrize(
        ("enabled", "pub", "sec", "expected"),
        [
            ("false", "pk", "sk", False),
            ("0", "pk", "sk", False),
            ("true", "", "sk", False),
            ("true", "pk", "", False),
            ("true", "pk", "sk", True),
        ],
    )
    def test_is_langfuse_enabled(
        self,
        monkeypatch: pytest.MonkeyPatch,
        enabled: str,
        pub: str,
        sec: str,
        expected: bool,
    ) -> None:
        monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", enabled)
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", pub)
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", sec)
        assert observability.is_langfuse_enabled() is expected

    def test_get_langfuse_handler_disabled_and_enabled(self) -> None:
        with patch.object(observability, "is_langfuse_enabled", return_value=False):
            assert observability.get_langfuse_handler() is None

        sentinel = object()
        with (
            patch.object(observability, "is_langfuse_enabled", return_value=True),
            patch.object(observability, "CallbackHandler", return_value=sentinel),
        ):
            assert observability.get_langfuse_handler() is sentinel

    def test_get_langfuse_handler_swallows_init_error(self) -> None:
        with (
            patch.object(observability, "is_langfuse_enabled", return_value=True),
            patch.object(
                observability, "CallbackHandler", side_effect=RuntimeError("boom")
            ),
        ):
            assert observability.get_langfuse_handler() is None

    def test_build_langfuse_config(self) -> None:
        fake_handler = object()
        with patch.object(
            observability, "get_langfuse_handler", return_value=fake_handler
        ):
            cfg = observability.build_langfuse_config(
                "thread-1",
                user_id="user-1",
                tags=["rag"],
                metadata={"env": "test"},
            )
        assert cfg == {
            "configurable": {"thread_id": "thread-1"},
            "metadata": {
                "env": "test",
                "langfuse_session_id": "thread-1",
                "langfuse_user_id": "user-1",
                "langfuse_tags": ["rag"],
            },
            "callbacks": [fake_handler],
        }

    def test_flush_langfuse(self) -> None:
        client = MagicMock()
        with (
            patch.object(observability, "is_langfuse_enabled", return_value=False),
            patch.object(observability, "get_client", return_value=client) as mock_get,
        ):
            observability.flush_langfuse()
            mock_get.assert_not_called()

        with (
            patch.object(observability, "is_langfuse_enabled", return_value=True),
            patch.object(observability, "get_client", return_value=client),
        ):
            observability.flush_langfuse()
            client.flush.assert_called_once()

    def test_configure_langfuse_tracer_provider(self) -> None:
        fake_provider = object()
        fake_client = object()
        with (
            patch.object(observability, "is_langfuse_enabled", return_value=False),
            patch.object(observability, "Langfuse") as mock_langfuse,
        ):
            assert (
                observability.configure_langfuse_tracer_provider(
                    tracer_provider=fake_provider
                )
                is None
            )
            mock_langfuse.assert_not_called()

        with (
            patch.object(observability, "is_langfuse_enabled", return_value=True),
            patch.object(
                observability, "Langfuse", return_value=fake_client
            ) as mock_langfuse,
        ):
            result = observability.configure_langfuse_tracer_provider(
                tracer_provider=fake_provider,
                environment="production",
                release="0.1.0",
            )
            assert result is fake_client
            mock_langfuse.assert_called_once_with(
                should_export_span=observability.should_export_span_to_langfuse,
                tracer_provider=fake_provider,
                environment="production",
                release="0.1.0",
            )

    @pytest.mark.parametrize(
        ("scope_name", "attributes", "expected"),
        [
            ("langfuse-sdk", {}, True),
            ("custom.scope", {"gen_ai.system": "bedrock"}, True),
            ("opentelemetry.instrumentation.fastapi", {}, False),
            ("opentelemetry.instrumentation.sqlalchemy", {}, False),
            ("opentelemetry.instrumentation.httpx", {}, False),
            ("opentelemetry.instrumentation.psycopg", {}, False),
            ("opentelemetry.instrumentation.botocore", {}, False),
        ],
    )
    def test_should_export_span_to_langfuse(
        self, scope_name: str, attributes: dict[str, str], expected: bool
    ) -> None:
        span = MagicMock()
        span.instrumentation_scope.name = scope_name
        span.attributes = attributes
        assert observability.should_export_span_to_langfuse(span) is expected
