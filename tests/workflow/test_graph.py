"""End-to-end graph tests for the compiled LangGraph workflow."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from constitution_rag.workflow import get_workflow, graph, nodes
from constitution_rag.workflow.schemas import (
    RetrieverQueryItem,
    schema_for_answer_from_context_node,
    schema_for_check_answer_grounded_node,
    schema_for_is_answer_relevant_node,
    schema_for_is_relevant_node,
    schema_for_retrieval_decider_node,
    schema_for_retriever_query_node,
    schema_for_web_search_query_node,
)


def _structured_model(parsed: object, in_tok: int = 5, out_tok: int = 2) -> MagicMock:
    raw = SimpleNamespace(
        usage_metadata={"input_tokens": in_tok, "output_tokens": out_tok}
    )
    runnable = MagicMock()
    runnable.ainvoke = AsyncMock(
        return_value={"raw": raw, "parsed": parsed, "parsing_error": None}
    )
    model = MagicMock()
    model.with_structured_output.return_value = runnable
    return model


def _base_state(query: str = "What is Article 14?") -> dict:
    return {
        "user_query": query,
        "messages": [],
        "verify_answer": True,
        "max_retriever_queries": 2,
        "max_retry_for_groundness_checking": 1,
        "max_retry_for_answer_relevant_checking": 1,
        "max_turns_before_summarisation": 2,
        "turns_until_summary_update": 2,
        "messages_to_include": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }


def _allow_guardrail(*_args, **_kwargs) -> dict:
    return {"action": "NONE", "outputs": []}


class TestWorkflowGraph:
    def test_input_guardrail_block_terminates_early(self) -> None:
        wf = graph.compile()
        with patch.object(
            nodes,
            "_apply_guardrail",
            AsyncMock(
                return_value={
                    "action": "GUARDRAIL_INTERVENED",
                    "outputs": [{"text": nodes.GUARDRAIL_PROVIDER_BLOCK_MESSAGE}],
                }
            ),
        ):
            result = asyncio.run(wf.ainvoke(_base_state("blocked prompt")))

        assert result["input_guardrail_blocked"] is True
        assert result["generated_response"] == nodes.GUARDRAIL_BLOCKED_MESSAGE
        assert result["messages"] == []

    def test_direct_generation_path_updates_memory(self) -> None:
        wf = graph.compile()
        decider = _structured_model(
            schema_for_retrieval_decider_node(retrieval_required="None")
        )
        gen = MagicMock()
        gen.ainvoke = AsyncMock(
            return_value=SimpleNamespace(
                content="Hello! How can I help?",
                usage_metadata={"input_tokens": 8, "output_tokens": 4},
            )
        )
        with (
            patch.object(nodes, "_apply_guardrail", AsyncMock(side_effect=_allow_guardrail)),
            patch.object(nodes, "retrieval_decider_model", decider),
            patch.object(nodes, "generation_model", gen),
        ):
            result = asyncio.run(wf.ainvoke(_base_state("Hello")))

        assert result["generated_response"] == "Hello! How can I help?"
        assert len(result["messages"]) == 2
        assert result["turns_until_summary_update"] == 1
        assert result["messages_to_include"] == 1
        assert result["input_tokens"] == 13
        assert result["output_tokens"] == 6

    def test_retrieval_path_with_summarization(self) -> None:
        wf = graph.compile()
        state = _base_state("Explain Article 14")
        state["turns_until_summary_update"] = 1  # triggers summarize after this turn

        decider = _structured_model(
            schema_for_retrieval_decider_node(retrieval_required="retrieval")
        )
        qgen = _structured_model(
            schema_for_retriever_query_node(
                retriever_queries=[
                    RetrieverQueryItem(
                        query="Article 14", doc_type="Constitution", number="14"
                    )
                ]
            )
        )
        mock_vs = MagicMock()
        mock_vs.asimilarity_search = AsyncMock(
            return_value=[SimpleNamespace(page_content="Article 14: Equality before law.")]
        )
        rel = _structured_model(
            schema_for_is_relevant_node(is_relevant_context=True, relevance_score=10)
        )
        ans = _structured_model(
            schema_for_answer_from_context_node(
                response="Article 14 guarantees equality before the law."
            )
        )
        ground = _structured_model(
            schema_for_check_answer_grounded_node(
                is_grounded="fully_supported", evidence=""
            )
        )
        judge = _structured_model(
            schema_for_is_answer_relevant_node(is_relevant=True, explanation="")
        )
        summarizer = MagicMock()
        summarizer.ainvoke = AsyncMock(
            return_value=SimpleNamespace(
                content="User asked about Article 14.",
                usage_metadata={"input_tokens": 6, "output_tokens": 3},
            )
        )

        with (
            patch.object(nodes, "_apply_guardrail", AsyncMock(side_effect=_allow_guardrail)),
            patch.object(nodes, "retrieval_decider_model", decider),
            patch.object(nodes, "query_gen_model", qgen),
            patch.object(nodes, "vector_store", mock_vs),
            patch.object(nodes, "decision_model", rel),
            patch.object(nodes, "context_answer_model", ans),
            patch.object(nodes, "grounding_model", ground),
            patch.object(nodes, "judge_model", judge),
            patch.object(nodes, "generation_model", summarizer),
        ):
            result = asyncio.run(wf.ainvoke(state))

        assert result["generated_response"] == "Article 14 guarantees equality before the law."
        assert result["local_memory_summary"] == "User asked about Article 14."
        assert result["turns_until_summary_update"] == 2
        assert result["messages_to_include"] == 0

    def test_retrieval_path_skips_verification_when_disabled(self) -> None:
        wf = graph.compile()
        state = _base_state("Explain Article 14")
        state["verify_answer"] = False
        # Simulate stale verification fields carried over from a previous verified turn.
        state["is_grounded"] = "fully_supported"
        state["is_answer_relevant"] = True
        state["evidence"] = "old evidence"
        state["relevance_explanation"] = "old explanation"

        decider = _structured_model(
            schema_for_retrieval_decider_node(retrieval_required="retrieval")
        )
        qgen = _structured_model(
            schema_for_retriever_query_node(
                retriever_queries=[
                    RetrieverQueryItem(
                        query="Article 14", doc_type="Constitution", number="14"
                    )
                ]
            )
        )
        mock_vs = MagicMock()
        mock_vs.asimilarity_search = AsyncMock(
            return_value=[SimpleNamespace(page_content="Article 14: Equality before law.")]
        )
        rel = _structured_model(
            schema_for_is_relevant_node(is_relevant_context=True, relevance_score=10)
        )
        ans = _structured_model(
            schema_for_answer_from_context_node(
                response="Article 14 guarantees equality before the law."
            )
        )
        ground = MagicMock()
        judge = MagicMock()

        with (
            patch.object(nodes, "_apply_guardrail", AsyncMock(side_effect=_allow_guardrail)),
            patch.object(nodes, "retrieval_decider_model", decider),
            patch.object(nodes, "query_gen_model", qgen),
            patch.object(nodes, "vector_store", mock_vs),
            patch.object(nodes, "decision_model", rel),
            patch.object(nodes, "context_answer_model", ans),
            patch.object(nodes, "grounding_model", ground),
            patch.object(nodes, "judge_model", judge),
        ):
            result = asyncio.run(wf.ainvoke(state))

        assert result["generated_response"] == "Article 14 guarantees equality before the law."
        assert result["is_grounded"] is None
        assert result["is_answer_relevant"] is None
        assert result["evidence"] == ""
        assert result["relevance_explanation"] == ""
        ground.with_structured_output.assert_not_called()
        judge.with_structured_output.assert_not_called()

    def test_irrelevant_retrieval_falls_back_to_web_search(self) -> None:
        wf = graph.compile()
        decider = _structured_model(
            schema_for_retrieval_decider_node(retrieval_required="retrieval")
        )
        ret_qgen = _structured_model(
            schema_for_retriever_query_node(
                retriever_queries=[
                    RetrieverQueryItem(query="new act", doc_type="None", number=None)
                ]
            )
        )
        mock_vs = MagicMock()
        mock_vs.asimilarity_search = AsyncMock(
            return_value=[SimpleNamespace(page_content="Unrelated chunk")]
        )
        irrel = _structured_model(
            schema_for_is_relevant_node(is_relevant_context=False, relevance_score=1)
        )
        web_qgen = _structured_model(
            schema_for_web_search_query_node(web_search_queries=["new act India"])
        )
        mock_tavily = MagicMock()
        mock_tavily.ainvoke = AsyncMock(
            return_value={
                "results": [
                    {
                        "url": "https://example.com/act",
                        "title": "New Act",
                        "content": "Summary of new act.",
                    }
                ]
            }
        )
        ans = _structured_model(
            schema_for_answer_from_context_node(response="Answer from web search.")
        )
        ground = _structured_model(
            schema_for_check_answer_grounded_node(
                is_grounded="fully_supported", evidence=""
            )
        )
        judge = _structured_model(
            schema_for_is_answer_relevant_node(is_relevant=True, explanation="")
        )

        # query_gen_model is called once for retriever queries and once for web search queries.
        shared_qgen = MagicMock()
        shared_qgen.with_structured_output.side_effect = [
            ret_qgen.with_structured_output.return_value,
            web_qgen.with_structured_output.return_value,
        ]

        with (
            patch.object(nodes, "_apply_guardrail", AsyncMock(side_effect=_allow_guardrail)),
            patch.object(nodes, "retrieval_decider_model", decider),
            patch.object(nodes, "query_gen_model", shared_qgen),
            patch.object(nodes, "vector_store", mock_vs),
            patch.object(nodes, "decision_model", irrel),
            patch.object(nodes, "tavily_tool", mock_tavily),
            patch.object(nodes, "context_answer_model", ans),
            patch.object(nodes, "grounding_model", ground),
            patch.object(nodes, "judge_model", judge),
        ):
            result = asyncio.run(wf.ainvoke(_base_state("Latest amendment")))

        assert result["web_searched"] is True
        assert result["generated_response"] == "Answer from web search."

    def test_get_workflow_requires_checkpointer_db_uri(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CHECKPOINTER_DB_URI", raising=False)
        with pytest.raises(ValueError, match="CHECKPOINTER_DB_URI"):
            async def _enter() -> None:
                async with get_workflow():
                    pass

            asyncio.run(_enter())
