"""Unit tests for individual workflow nodes and helpers."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from constitution_rag.workflow import nodes
from constitution_rag.workflow.schemas import (
    RetrieverQueryItem,
    schema_for_answer_from_context_node,
    schema_for_check_answer_grounded_node,
    schema_for_is_answer_relevant_node,
    schema_for_is_relevant_node,
    schema_for_retrieval_decider_node,
    schema_for_retriever_query_node,
    schema_for_revise_answer_node,
    schema_for_rewrite_answer_node,
    schema_for_web_search_query_node,
)


def _structured_model(
    parsed: object = None,
    *,
    input_tokens: int = 10,
    output_tokens: int = 5,
    parsing_error: Exception | None = None,
) -> MagicMock:
    raw = SimpleNamespace(
        usage_metadata={"input_tokens": input_tokens, "output_tokens": output_tokens}
    )
    runnable = MagicMock()
    runnable.ainvoke = AsyncMock(
        return_value={"raw": raw, "parsed": parsed, "parsing_error": parsing_error}
    )
    model = MagicMock()
    model.with_structured_output.return_value = runnable
    return model


class TestHelpers:
    def test_extract_r1_text_from_blocks_and_string(self) -> None:
        blocks = [
            {"type": "reasoning_content", "reasoning_content": {"text": "thinking..."}},
            {"type": "text", "text": "Final "},
            {"type": "text", "text": "answer."},
        ]
        assert nodes._extract_r1_text(blocks) == "Final answer."
        assert nodes._extract_r1_text("Plain string") == "Plain string"

    def test_invoke_structured_returns_parsed_and_usage(self) -> None:
        parsed = schema_for_retrieval_decider_node(retrieval_required="retrieval")
        model = _structured_model(parsed, input_tokens=12, output_tokens=3)
        res, usage = asyncio.run(
            nodes._invoke_structured(
                model, schema_for_retrieval_decider_node, [HumanMessage(content="hi")]
            )
        )
        assert res == parsed
        assert usage == {"input_tokens": 12, "output_tokens": 3}

    def test_invoke_structured_raises_on_parsing_error(self) -> None:
        model = _structured_model(parsing_error=ValueError("bad json"))
        with pytest.raises(ValueError, match="bad json"):
            asyncio.run(
                nodes._invoke_structured(
                    model,
                    schema_for_retrieval_decider_node,
                    [HumanMessage(content="hi")],
                )
            )

    def test_invoke_structured_raises_when_parsed_is_none(self) -> None:
        model = _structured_model(parsed=None)
        with pytest.raises(ValueError, match="returned None"):
            asyncio.run(
                nodes._invoke_structured(
                    model,
                    schema_for_retrieval_decider_node,
                    [HumanMessage(content="hi")],
                )
            )


class TestGuardrailNodes:
    def test_input_guardrail_allowed(self) -> None:
        with patch.object(
            nodes,
            "_apply_guardrail",
            AsyncMock(return_value={"action": "NONE", "outputs": []}),
        ):
            out = asyncio.run(nodes.input_guardrail_node({"user_query": "Article 14"}))  # type: ignore[arg-type]
        assert out == {
            "input_guardrail_intervened": False,
            "input_guardrail_blocked": False,
        }

    def test_input_guardrail_intervened_modifies_query(self) -> None:
        with patch.object(
            nodes,
            "_apply_guardrail",
            AsyncMock(
                return_value={
                    "action": "GUARDRAIL_INTERVENED",
                    "outputs": [{"text": "Redacted query"}],
                }
            ),
        ):
            out = asyncio.run(nodes.input_guardrail_node({"user_query": "My PII query"}))  # type: ignore[arg-type]
        assert out == {
            "user_query": "Redacted query",
            "input_guardrail_intervened": True,
            "input_guardrail_blocked": False,
        }

    def test_input_guardrail_blocked(self) -> None:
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
            out = asyncio.run(nodes.input_guardrail_node({"user_query": "unsafe"}))  # type: ignore[arg-type]
        assert out["input_guardrail_blocked"] is True
        assert out["input_guardrail_intervened"] is True
        assert out["generated_response"] == nodes.GUARDRAIL_BLOCKED_MESSAGE

    def test_output_guardrail_blocked_and_intervened(self) -> None:
        with patch.object(
            nodes,
            "_apply_guardrail",
            AsyncMock(return_value={"action": "GUARDRAIL_INTERVENED", "outputs": []}),
        ):
            blocked = asyncio.run(
                nodes.output_guardrail_node({"generated_response": "bad"})  # type: ignore[arg-type]
            )
        assert blocked["output_guardrail_blocked"] is True
        assert blocked["generated_response"] == nodes.GUARDRAIL_BLOCKED_MESSAGE

        with patch.object(
            nodes,
            "_apply_guardrail",
            AsyncMock(
                return_value={
                    "action": "GUARDRAIL_INTERVENED",
                    "outputs": [{"text": "Cleaned response"}],
                }
            ),
        ):
            intervened = asyncio.run(
                nodes.output_guardrail_node({"generated_response": "pii"})  # type: ignore[arg-type]
            )
        assert intervened == {
            "generated_response": "Cleaned response",
            "output_guardrail_intervened": True,
            "output_guardrail_blocked": False,
        }


class TestRetrievalNodes:
    def test_retrieval_decider_node_resets_accumulators(self) -> None:
        parsed = schema_for_retrieval_decider_node(retrieval_required="retrieval")
        model = _structured_model(parsed, input_tokens=20, output_tokens=4)
        with patch.object(nodes, "retrieval_decider_model", model):
            out = asyncio.run(
                nodes.retrieval_decider_node({"user_query": "What is Article 21?"})  # type: ignore[arg-type]
            )
        assert out == {
            "retrieval_required": "retrieval",
            "input_tokens": 20,
            "output_tokens": 4,
            "retrieved_contexts": ["-1"],
            "relevant_contexts": ["-1"],
            "scored_relevant_contexts": [{"context": "-1", "score": -1}],
            "is_grounded": None,
            "is_answer_relevant": None,
            "evidence": "",
            "relevance_explanation": "",
        }

    def test_generate_retriever_query_node_respects_max_queries(self) -> None:
        parsed = schema_for_retriever_query_node(
            retriever_queries=[
                RetrieverQueryItem(query="q1", doc_type="Constitution", number="21"),
                RetrieverQueryItem(query="q2", doc_type="IPC", number="302"),
                RetrieverQueryItem(query="q3", doc_type="None", number=None),
            ]
        )
        model = _structured_model(parsed, input_tokens=15, output_tokens=9)
        with patch.object(nodes, "query_gen_model", model):
            out = asyncio.run(
                nodes.generate_retriever_query_node(
                    {"user_query": "q", "max_retriever_queries": 2}  # type: ignore[arg-type]
                )
            )
        assert len(out["retriever_queries"]) == 2
        assert out["retriever_queries"][0] == {
            "query": "q1",
            "doc_type": "Constitution",
            "number": "21",
        }

    def test_fanout_retrieve_node_fallback_when_empty(self) -> None:
        sends = nodes.fanout_retrieve_node(
            {"user_query": "Article 14", "retriever_queries": []}  # type: ignore[arg-type]
        )
        assert len(sends) == 1
        assert sends[0].node == "retrieve_node"
        assert sends[0].arg["query_item"]["query"] == "Article 14"

    def test_retrieve_node_applies_filters_and_deduplicates(self) -> None:
        mock_vs = MagicMock()
        mock_vs.asimilarity_search = AsyncMock(
            return_value=[
                SimpleNamespace(page_content="doc A"),
                SimpleNamespace(page_content="doc A"),
                SimpleNamespace(page_content="doc B"),
            ]
        )
        with patch.object(nodes, "vector_store", mock_vs):
            res_const = asyncio.run(
                nodes.retrieve_node(
                    {
                        "user_query": "Article 21",
                        "query_item": {
                            "query": "right to life",
                            "doc_type": "Constitution",
                            "number": " 21 ",
                        },
                        "k": 4,
                    }
                )
            )
            mock_vs.asimilarity_search.assert_awaited_with(
                "right to life", k=4, filter={"Article": "21"}
            )
            assert res_const == {"retrieved_contexts": ["doc A", "doc B"]}

            asyncio.run(
                nodes.retrieve_node(
                    {
                        "user_query": "IPC 302",
                        "query_item": {
                            "query": "murder",
                            "doc_type": "IPC",
                            "number": "302",
                        },
                    }
                )
            )
            mock_vs.asimilarity_search.assert_awaited_with(
                "murder", k=3, filter={"Section": "302"}
            )

            asyncio.run(
                nodes.retrieve_node(
                    {
                        "user_query": "general",
                        "query_item": {
                            "query": "general law",
                            "doc_type": "None",
                            "number": None,
                        },
                    }
                )
            )
            mock_vs.asimilarity_search.assert_awaited_with("general law", k=3)

    def test_fanout_and_aggregate_relevance(self) -> None:
        assert (
            nodes.fanout_relevant_node({"user_query": "q", "retrieved_contexts": []})  # type: ignore[arg-type]
            == "aggregate_relevance"
        )
        sends = nodes.fanout_relevant_node(
            {"user_query": "q", "retrieved_contexts": ["ctx1", "ctx1", "ctx2"]}  # type: ignore[arg-type]
        )
        assert len(sends) == 2

        agg = nodes.aggregate_relevance(
            {
                "scored_relevant_contexts": [
                    {"context": "low", "score": 3},
                    {"context": "high", "score": 9},
                    {"context": "mid", "score": 6},
                ]
            }
        )
        assert agg == {
            "relevant_contexts": ["high", "mid", "low"],
            "scored_relevant_contexts": [{"context": "-1", "score": -1}],
        }

    def test_is_relevant_node_filters_irrelevant_context(self) -> None:
        rel_model = _structured_model(
            schema_for_is_relevant_node(is_relevant_context=True, relevance_score=8),
            input_tokens=5,
            output_tokens=2,
        )
        with patch.object(nodes, "decision_model", rel_model):
            out = asyncio.run(
                nodes.is_relevant_node({"user_query": "q", "context": "ctx"})
            )
        assert out["scored_relevant_contexts"] == [{"score": 8, "context": "ctx"}]

        irrel_model = _structured_model(
            schema_for_is_relevant_node(is_relevant_context=False, relevance_score=1)
        )
        with patch.object(nodes, "decision_model", irrel_model):
            out2 = asyncio.run(
                nodes.is_relevant_node({"user_query": "q", "context": "ctx"})
            )
        assert "scored_relevant_contexts" not in out2


class TestGenerationAndVerificationNodes:
    def test_direct_generation_node_includes_summary_and_recent_history(self) -> None:
        mock_gen = MagicMock()
        mock_gen.ainvoke = AsyncMock(
            return_value=SimpleNamespace(
                content=[{"type": "text", "text": "Hello!"}],
                usage_metadata={"input_tokens": 11, "output_tokens": 2},
            )
        )
        state = {
            "user_query": "Follow up",
            "local_memory_summary": "Prior summary",
            "messages_to_include": 1,
            "messages": [
                HumanMessage(content="old q"),
                AIMessage(content="old a"),
                HumanMessage(content="recent q"),
                AIMessage(content="recent a"),
            ],
        }
        with patch.object(nodes, "generation_model", mock_gen):
            out = asyncio.run(nodes.direct_generation_node(state))  # type: ignore[arg-type]

        assert out == {
            "generated_response": "Hello!",
            "input_tokens": 11,
            "output_tokens": 2,
        }
        sent_msgs = mock_gen.ainvoke.await_args.args[0]
        assert any("Prior summary" in m.content for m in sent_msgs)
        assert any(m.content == "recent q" for m in sent_msgs)
        assert not any(m.content == "old q" for m in sent_msgs)

    def test_answer_from_context_node(self) -> None:
        model = _structured_model(
            schema_for_answer_from_context_node(response="Grounded answer"),
            input_tokens=30,
            output_tokens=10,
        )
        state = {
            "user_query": "What is Article 14?",
            "relevant_contexts": ["Equality before law."],
            "local_memory_summary": "Sum",
            "messages_to_include": 1,
            "messages": [HumanMessage(content="hi"), AIMessage(content="hello")],
        }
        with patch.object(nodes, "context_answer_model", model):
            out = asyncio.run(nodes.answer_from_context_node(state))  # type: ignore[arg-type]
        assert out == {
            "generated_response": "Grounded answer",
            "input_tokens": 30,
            "output_tokens": 10,
        }

    def test_check_answer_grounded_node_short_circuits_and_checks(self) -> None:
        skipped = asyncio.run(
            nodes.check_answer_grounded_node(
                {
                    "max_retry_for_groundness_checking": 0,
                    "relevant_contexts": ["ctx"],
                    "generated_response": "ans",
                }  # type: ignore[arg-type]
            )
        )
        assert skipped["is_grounded"] == "fully_supported"
        assert skipped["evidence"] == "max_retries_exhausted"

        model = _structured_model(
            schema_for_check_answer_grounded_node(
                is_grounded="not_fully_supported", evidence="Missing detail"
            )
        )
        with patch.object(nodes, "grounding_model", model):
            checked = asyncio.run(
                nodes.check_answer_grounded_node(
                    {
                        "max_retry_for_groundness_checking": 1,
                        "relevant_contexts": ["ctx"],
                        "generated_response": "ans",
                    }  # type: ignore[arg-type]
                )
            )
        assert checked["is_grounded"] == "not_fully_supported"
        assert checked["evidence"] == "Missing detail"

    def test_revise_answer_node_decrements_retry_counter(self) -> None:
        model = _structured_model(
            schema_for_revise_answer_node(revised_response="Revised answer")
        )
        with patch.object(nodes, "critic_model", model):
            out = asyncio.run(
                nodes.revise_answer_node(
                    {
                        "user_query": "q",
                        "generated_response": "old",
                        "relevant_contexts": ["ctx"],
                        "evidence": "ev",
                        "max_retry_for_groundness_checking": 2,
                        "max_retry_for_answer_relevant_checking": 1,
                    }  # type: ignore[arg-type]
                )
            )
        assert out["generated_response"] == "Revised answer"
        assert out["max_retry_for_groundness_checking"] == 1

    def test_is_answer_relevant_and_rewrite_nodes(self) -> None:
        skipped = asyncio.run(
            nodes.is_answer_relevant_node(
                {
                    "max_retry_for_answer_relevant_checking": 0,
                    "user_query": "q",
                    "generated_response": "ans",
                }  # type: ignore[arg-type]
            )
        )
        assert skipped["is_answer_relevant"] is True
        assert skipped["relevance_explanation"] == "max_retries_exhausted"

        judge = _structured_model(
            schema_for_is_answer_relevant_node(
                is_relevant=False, explanation="Too vague"
            )
        )
        with patch.object(nodes, "judge_model", judge):
            checked = asyncio.run(
                nodes.is_answer_relevant_node(
                    {
                        "max_retry_for_answer_relevant_checking": 1,
                        "user_query": "q",
                        "generated_response": "ans",
                    }  # type: ignore[arg-type]
                )
            )
        assert checked["is_answer_relevant"] is False
        assert checked["relevance_explanation"] == "Too vague"

        rewriter = _structured_model(
            schema_for_rewrite_answer_node(rewritten_response="Better answer")
        )
        with patch.object(nodes, "answer_rewrite_model", rewriter):
            rewritten = asyncio.run(
                nodes.rewrite_answer_node(
                    {
                        "user_query": "q",
                        "generated_response": "ans",
                        "relevant_contexts": ["ctx"],
                        "relevance_explanation": "Too vague",
                        "max_retry_for_answer_relevant_checking": 1,
                    }  # type: ignore[arg-type]
                )
            )
        assert rewritten["generated_response"] == "Better answer"
        assert rewritten["max_retry_for_answer_relevant_checking"] == 0


class TestWebSearchAndMemoryNodes:
    def test_generate_web_search_query_node_caps_at_three(self) -> None:
        model = _structured_model(
            schema_for_web_search_query_node(
                web_search_queries=["q1", "q2", "q3", "q4"]
            )
        )
        with patch.object(nodes, "query_gen_model", model):
            out = asyncio.run(
                nodes.generate_web_search_query_node({"user_query": "latest law"})  # type: ignore[arg-type]
            )
        assert out["web_search_queries"] == ["q1", "q2", "q3"]

    def test_web_search_node_deduplicates_urls_and_handles_errors(self) -> None:
        async def _fake_search(query: str):
            if query == "bad":
                raise RuntimeError("tavily down")
            return {
                "results": [
                    {"url": "https://a.example", "title": "A", "content": "text A"},
                    {"url": "https://a.example", "title": "A dup", "content": "dup"},
                    {"url": "https://b.example", "title": "B", "content": "text B"},
                ]
            }

        mock_tavily = MagicMock()
        mock_tavily.ainvoke = AsyncMock(side_effect=_fake_search)
        with patch.object(nodes, "tavily_tool", mock_tavily):
            out = asyncio.run(
                nodes.web_search_node(
                    {"user_query": "q", "web_search_queries": ["good", "bad"]}  # type: ignore[arg-type]
                )
            )
        assert out["web_searched"] is True
        assert len(out["relevant_contexts"]) == 2
        assert "https://a.example" in out["relevant_contexts"][0]
        assert "https://b.example" in out["relevant_contexts"][1]

    def test_memory_node_appends_messages_and_updates_counters(self) -> None:
        out = nodes.memory_node(
            {
                "user_query": "What is Article 14?",
                "generated_response": "Equality before law.",
                "messages": [],
                "max_turns_before_summarisation": 2,
                "turns_until_summary_update": None,
                "messages_to_include": None,
            }  # type: ignore[arg-type]
        )
        assert len(out["messages"]) == 2
        assert isinstance(out["messages"][0], HumanMessage)
        assert isinstance(out["messages"][1], AIMessage)
        assert out["turns_until_summary_update"] == 1
        assert out["messages_to_include"] == 1

    def test_modify_short_term_memory_node_resets_counters(self) -> None:
        mock_gen = MagicMock()
        mock_gen.ainvoke = AsyncMock(
            return_value=SimpleNamespace(
                content="Updated summary",
                usage_metadata={"input_tokens": 18, "output_tokens": 7},
            )
        )
        state = {
            "local_memory_summary": "Old summary",
            "max_turns_before_summarisation": 2,
            "messages": [
                HumanMessage(content="q1"),
                AIMessage(content="a1"),
                HumanMessage(content="q2"),
                AIMessage(content="a2"),
            ],
        }
        with patch.object(nodes, "generation_model", mock_gen):
            out = asyncio.run(nodes.modify_short_term_memory_node(state))  # type: ignore[arg-type]
        assert out == {
            "local_memory_summary": "Updated summary",
            "turns_until_summary_update": 2,
            "messages_to_include": 0,
            "input_tokens": 18,
            "output_tokens": 7,
        }
