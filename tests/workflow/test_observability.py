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
