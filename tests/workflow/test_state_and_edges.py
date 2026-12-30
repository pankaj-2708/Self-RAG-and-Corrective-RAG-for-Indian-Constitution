"""Unit tests for workflow state reducers and conditional edge functions."""

from __future__ import annotations

import pytest

from constitution_rag.workflow.edges import (
    input_guardrail_condition,
    is_answer_relevant_condition,
    is_grounded_condition,
    is_relevant_condition,
    memory_summary_condition,
    output_guardrail_condition,
    retrieval_decider_condition,
    verify_answer_condition,
)
from constitution_rag.workflow.state import (
    deduplicate_reducer,
    scored_contexts_reducer,
)


class TestDeduplicateReducer:
    def test_handles_none_inputs(self) -> None:
        assert deduplicate_reducer(None, None) == []  # type: ignore[arg-type]
        assert deduplicate_reducer(None, ["a", "b"]) == ["a", "b"]  # type: ignore[arg-type]
        assert deduplicate_reducer(["a"], None) == ["a"]  # type: ignore[arg-type]

    def test_deduplicates_and_preserves_order(self) -> None:
        assert deduplicate_reducer(["a", "b"], ["b", "c", "a", "d"]) == [
            "a",
            "b",
            "c",
            "d",
        ]

    def test_sentinel_resets_existing_list(self) -> None:
        assert deduplicate_reducer(["a", "b"], ["-1"]) == []


class TestScoredContextsReducer:
    def test_handles_none_inputs(self) -> None:
        assert scored_contexts_reducer(None, None) == []  # type: ignore[arg-type]
        assert scored_contexts_reducer(None, [{"context": "a", "score": 8}]) == [  # type: ignore[arg-type]
            {"context": "a", "score": 8}
        ]
        assert scored_contexts_reducer([{"context": "a", "score": 8}], None) == [  # type: ignore[arg-type]
            {"context": "a", "score": 8}
        ]

    def test_appends_scored_contexts(self) -> None:
        existing = [{"context": "a", "score": 7}]
        new = [{"context": "b", "score": 9}]
        assert scored_contexts_reducer(existing, new) == existing + new

    def test_sentinel_resets_existing_list(self) -> None:
        existing = [{"context": "a", "score": 7}]
        assert scored_contexts_reducer(existing, [{"context": "-1", "score": -1}]) == []


class TestConditionalEdges:
    @pytest.mark.parametrize("decision", ["retrieval", "web_search", "None"])
    def test_retrieval_decider_condition(self, decision: str) -> None:
        assert retrieval_decider_condition({"retrieval_required": decision}) == decision  # type: ignore[typeddict-item]

    def test_input_guardrail_condition(self) -> None:
        assert input_guardrail_condition({}) == "allowed"  # type: ignore[typeddict-item]
        assert input_guardrail_condition({"input_guardrail_blocked": False}) == "allowed"  # type: ignore[typeddict-item]
        assert input_guardrail_condition({"input_guardrail_blocked": True}) == "blocked"  # type: ignore[typeddict-item]

    def test_output_guardrail_condition(self) -> None:
        assert output_guardrail_condition({}) == "allowed"  # type: ignore[typeddict-item]
        assert output_guardrail_condition({"output_guardrail_blocked": False}) == "allowed"  # type: ignore[typeddict-item]
        assert output_guardrail_condition({"output_guardrail_blocked": True}) == "blocked"  # type: ignore[typeddict-item]

    def test_is_relevant_condition(self) -> None:
        assert is_relevant_condition({"relevant_contexts": []}) is False  # type: ignore[typeddict-item]
        assert is_relevant_condition({"relevant_contexts": ["doc1"]}) is True  # type: ignore[typeddict-item]

    def test_verify_answer_condition(self) -> None:
        assert verify_answer_condition({}) is False  # type: ignore[typeddict-item]
        assert verify_answer_condition({"verify_answer": False}) is False  # type: ignore[typeddict-item]
        assert verify_answer_condition({"verify_answer": True}) is True  # type: ignore[typeddict-item]

    @pytest.mark.parametrize(
        ("is_grounded", "retries_left", "expected"),
        [
            ("fully_supported", 2, True),
            ("fully_supported", 0, True),
            ("not_fully_supported", 1, False),
            ("not_fully_supported", 0, True),
            ("not_fully_supported", -1, True),
        ],
    )
    def test_is_grounded_condition(
        self, is_grounded: str, retries_left: int, expected: bool
    ) -> None:
        state = {
            "is_grounded": is_grounded,
            "max_retry_for_groundness_checking": retries_left,
        }
        assert is_grounded_condition(state) is expected  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("is_relevant", "retries_left", "expected"),
        [
            (True, 2, True),
            (True, 0, True),
            (False, 1, False),
            (False, 0, True),
            (False, -1, True),
        ],
    )
    def test_is_answer_relevant_condition(
        self, is_relevant: bool, retries_left: int, expected: bool
    ) -> None:
        state = {
            "is_answer_relevant": is_relevant,
            "max_retry_for_answer_relevant_checking": retries_left,
        }
        assert is_answer_relevant_condition(state) is expected  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("counter", "expected"),
        [
            (None, "end"),
            (2, "end"),
            (1, "end"),
            (0, "summarize"),
            (-1, "summarize"),
        ],
    )
    def test_memory_summary_condition(
        self, counter: int | None, expected: str
    ) -> None:
        assert memory_summary_condition({"turns_until_summary_update": counter}) == expected  # type: ignore[typeddict-item]
