from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
import asyncio
import time
import uuid

import structlog

from .state import schema
from .metrics import (
    GUARDRAIL_CHECKS_TOTAL,
    GUARDRAIL_DURATION_SECONDS,
    GUARDRAIL_ERRORS_TOTAL,
    LLM_STRUCTURED_OUTPUT_ERRORS_TOTAL,
    RAG_ANSWER_RELEVANCE_CHECKS_TOTAL,
    RAG_GROUNDING_CHECKS_TOTAL,
    RAG_MEMORY_SUMMARIZATIONS_TOTAL,
    RAG_RELEVANCE_SCORE,
    RAG_RELEVANT_DOCS_COUNT,
    RAG_RETRIEVAL_QUERIES_TOTAL,
    RAG_RETRIEVED_DOCS_COUNT,
    RAG_RETRY_LOOPS_TOTAL,
    TAVILY_SEARCH_DURATION_SECONDS,
    TAVILY_SEARCH_REQUESTS_TOTAL,
    VECTOR_SEARCH_DURATION_SECONDS,
    VECTOR_SEARCH_ERRORS_TOTAL,
    observe_node_duration,
    record_llm_tokens,
)
from .config import (
    decision_model,
    retrieval_decider_model,
    query_gen_model,
    generation_model,
    context_answer_model,
    grounding_model,
    critic_model,
    judge_model,
    answer_rewrite_model,
    retriever,
    tavily_tool,
    vector_store,
    max_retriever_queries,
    guardrail_client,
    guardrail_identifier,
    guardrail_version,
)
from .schemas import (
    schema_for_retrieval_decider_node,
    schema_for_is_relevant_node,
    schema_for_answer_from_context_node,
    schema_for_check_answer_grounded_node,
    schema_for_revise_answer_node,
    schema_for_is_answer_relevant_node,
    schema_for_rewrite_answer_node,
    schema_for_retriever_query_node,
    schema_for_web_search_query_node,
)
from .prompts import (
    sys_prompt_for_retrieval_decider_node,
    sys_prompt_for_is_relevant_node,
    sys_prompt_for_answer_from_context_node,
    sys_prompt_for_check_answer_grounded_node,
    sys_prompt_for_revise_answer_node,
    sys_prompt_for_is_answer_relevant_node,
    sys_prompt_for_rewrite_answer_node,
    sys_prompt_for_retriever_query_node,
    sys_prompt_for_web_search_query_node,
    sys_prompt_for_modify_short_term_memory_node,
    sys_prompt_for_direct_generation_node,
)
from langgraph.types import Send


GUARDRAIL_BLOCKED_MESSAGE = (
    "Sorry, we can't help with this request because it is not allowed by our guardrails."
)
GUARDRAIL_PROVIDER_BLOCK_MESSAGE = "Sorry, the model cannot answer this question."

logger = structlog.get_logger(__name__)


async def _notify_token_usage(
    config: RunnableConfig | None, usage: dict | None
) -> None:
    """Invoke optional configurable async token-usage callback before the node returns."""
    if not usage or not config:
        return
    callback = (config.get("configurable") or {}).get("on_tokens_used")
    if callback is None:
        return
    in_tokens = int(usage.get("input_tokens") or 0)
    out_tokens = int(usage.get("output_tokens") or 0)
    if in_tokens > 0 or out_tokens > 0:
        await callback(in_tokens, out_tokens)


async def _apply_guardrail(text: str, source: str) -> dict:
    """Run Bedrock Guardrails without blocking the async event loop."""
    start = time.perf_counter()
    try:
        return await asyncio.to_thread(
            guardrail_client.apply_guardrail,
            guardrailIdentifier=guardrail_identifier,
            guardrailVersion=guardrail_version,
            source=source,
            content=[{"text": {"text": text}}],
        )
    except Exception:
        GUARDRAIL_ERRORS_TOTAL.labels(source=source).inc()
        raise
    finally:
        GUARDRAIL_DURATION_SECONDS.labels(source=source).observe(
            time.perf_counter() - start
        )


async def input_guardrail_node(state: schema):
    with observe_node_duration("input_guardrail_node"):
        result = await _apply_guardrail(state["user_query"], "INPUT")
        intervened = result.get("action") == "GUARDRAIL_INTERVENED"
        outputs = result.get("outputs") or []
        modified_text = outputs[0].get("text") if outputs else None
        blocked = intervened and (
            modified_text == GUARDRAIL_PROVIDER_BLOCK_MESSAGE or not modified_text
        )
        if blocked:
            GUARDRAIL_CHECKS_TOTAL.labels(source="INPUT", action="blocked").inc()
            logger.warning("input_guardrail_decision", action="blocked")
            return {
                "message": GUARDRAIL_BLOCKED_MESSAGE,
                "generated_response": GUARDRAIL_BLOCKED_MESSAGE,
                "input_guardrail_intervened": True,
                "input_guardrail_blocked": True,
            }
        if intervened:
            GUARDRAIL_CHECKS_TOTAL.labels(source="INPUT", action="intervened").inc()
            logger.warning("input_guardrail_decision", action="intervened")
            return {
                "user_query": modified_text,
                "input_guardrail_intervened": True,
                "input_guardrail_blocked": False,
            }
        GUARDRAIL_CHECKS_TOTAL.labels(source="INPUT", action="allowed").inc()
        return {
            "input_guardrail_intervened": False,
            "input_guardrail_blocked": False,
        }


async def output_guardrail_node(state: schema):
    with observe_node_duration("output_guardrail_node"):
        result = await _apply_guardrail(state["generated_response"], "OUTPUT")
        intervened = result.get("action") == "GUARDRAIL_INTERVENED"
        outputs = result.get("outputs") or []
        modified_text = outputs[0].get("text") if outputs else None
        blocked = intervened and (
            modified_text == GUARDRAIL_PROVIDER_BLOCK_MESSAGE or not modified_text
        )
        if blocked:
            GUARDRAIL_CHECKS_TOTAL.labels(source="OUTPUT", action="blocked").inc()
            logger.warning("output_guardrail_decision", action="blocked")
            return {
                "message": GUARDRAIL_BLOCKED_MESSAGE,
                "generated_response": GUARDRAIL_BLOCKED_MESSAGE,
                "output_guardrail_intervened": True,
                "output_guardrail_blocked": True,
            }
        if intervened:
            GUARDRAIL_CHECKS_TOTAL.labels(source="OUTPUT", action="intervened").inc()
            logger.warning("output_guardrail_decision", action="intervened")
            return {
                "generated_response": modified_text,
                "output_guardrail_intervened": True,
                "output_guardrail_blocked": False,
            }
        GUARDRAIL_CHECKS_TOTAL.labels(source="OUTPUT", action="allowed").inc()
        return {
            "output_guardrail_intervened": False,
            "output_guardrail_blocked": False,
        }


def _extract_r1_text(content) -> str:
    """Extract the final text output from a DeepSeek R1 response via Bedrock.

    LangChain's ChatBedrockConverse returns response.content as a list of dicts
    for R1, e.g.:
      [{'type': 'text', 'text': '...'},
       {'type': 'reasoning_content', 'reasoning_content': {'text': '...'}}]
    This helper extracts only the 'text' block, ignoring the reasoning block.
    Falls back gracefully if content is already a plain string (other models).
    """
    if isinstance(content, list):
        parts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and "text" in block
        ]
        return "".join(parts).strip()
    return content  # plain string — other models


async def _invoke_structured(model, schema_cls, messages):
    """Invoke a model with structured output while preserving token usage."""
    result = await model.with_structured_output(
        schema_cls, include_raw=True, method="json_schema"
    ).ainvoke(messages)
    raw = result.get("raw")
    usage = getattr(raw, "usage_metadata", None) or {}
    if result.get("parsing_error") is not None:
        LLM_STRUCTURED_OUTPUT_ERRORS_TOTAL.labels(
            schema=schema_cls.__name__, error_type="parsing_error"
        ).inc()
        logger.error(
            "structured_output_parsing_failed",
            schema=schema_cls.__name__,
            error=str(result["parsing_error"]),
        )
        raise result["parsing_error"]
    parsed = result.get("parsed")
    if parsed is None:
        LLM_STRUCTURED_OUTPUT_ERRORS_TOTAL.labels(
            schema=schema_cls.__name__, error_type="none_returned"
        ).inc()
        logger.error(
            "structured_output_none",
            schema=schema_cls.__name__,
        )
        raise ValueError(
            f"Structured output returned None for {schema_cls.__name__}"
        )
    return parsed, usage


async def retrieval_decider_node(state: schema, config: RunnableConfig | None = None):
    with observe_node_duration("retrieval_decider_node"):
        inp = [
            SystemMessage(content=sys_prompt_for_retrieval_decider_node),
            HumanMessage(content=f"User Query - {state['user_query']}"),
        ]
        res, usage = await _invoke_structured(
            retrieval_decider_model, schema_for_retrieval_decider_node, inp
        )
        record_llm_tokens("retrieval_decider_node", usage)
        await _notify_token_usage(config, usage)
        return {
            "retrieval_required": res.retrieval_required,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            # reset all context accumulators and verification fields at the start of each turn
            "retrieved_contexts": ["-1"],
            "relevant_contexts": ["-1"],
            "scored_relevant_contexts": [{"context": "-1", "score": -1}],
            "is_grounded": None,
            "is_answer_relevant": None,
            "evidence": "",
            "relevance_explanation": "",
        }


async def generate_retriever_query_node(
    state: schema, config: RunnableConfig | None = None
):
    with observe_node_duration("generate_retriever_query_node"):
        inp = [
            SystemMessage(content=sys_prompt_for_retriever_query_node),
            HumanMessage(content=f"User Query - {state['user_query']}"),
        ]
        res, usage = await _invoke_structured(
            query_gen_model, schema_for_retriever_query_node, inp
        )
        record_llm_tokens("generate_retriever_query_node", usage)
        await _notify_token_usage(config, usage)
        # Enforce configured max queries hyperparameter
        max_queries = (
            state.get("max_retriever_queries")
            if state.get("max_retriever_queries") is not None
            else max_retriever_queries
        )
        queries = res.retriever_queries[:max_queries]

        queries_dicts = [
            {"query": item.query, "doc_type": item.doc_type, "number": item.number}
            for item in queries
        ]
        return {
            "retriever_queries": queries_dicts,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }


def fanout_retrieve_node(state: schema):
    queries = state.get("retriever_queries")
    if not queries:
        queries = [{"query": state["user_query"], "doc_type": "None", "number": None}]

    lst = []
    for q_item in queries:
        lst.append(
            Send(
                "retrieve_node",
                {"query_item": q_item, "user_query": state["user_query"]},
            )
        )

    return lst


async def retrieve_node(inp):
    with observe_node_duration("retrieve_node"):
        global vector_store

        q_item = inp.get("query_item")
        if not q_item:
            q_item = {"query": inp["user_query"], "doc_type": "None", "number": None}

        all_contexts = []
        seen = set()
        k_val = inp.get("k") or 3

        query_str = q_item.get("query")
        doc_type = q_item.get("doc_type") or "None"
        number = q_item.get("number")

        filter_dict = None
        if doc_type == "Constitution" and number:
            filter_dict = {"Article": str(number).strip()}
        elif doc_type == "IPC" and number:
            filter_dict = {"Section": str(number).strip()}

        filtered_label = "true" if filter_dict else "false"
        RAG_RETRIEVAL_QUERIES_TOTAL.labels(
            doc_type=str(doc_type), filtered=filtered_label
        ).inc()

        search_start = time.perf_counter()
        try:
            if filter_dict:
                retrieved_contexts = await vector_store.asimilarity_search(
                    query_str, k=k_val, filter=filter_dict
                )
            else:
                retrieved_contexts = await vector_store.asimilarity_search(
                    query_str, k=k_val
                )
        except Exception:
            VECTOR_SEARCH_ERRORS_TOTAL.inc()
            raise
        finally:
            VECTOR_SEARCH_DURATION_SECONDS.labels(filtered=filtered_label).observe(
                time.perf_counter() - search_start
            )

        for doc in retrieved_contexts:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                all_contexts.append(doc.page_content)
        RAG_RETRIEVED_DOCS_COUNT.observe(len(all_contexts))
        return {"retrieved_contexts": all_contexts}


def aggregate_retrieval(state: schema):
    """Sync barrier after all fanned-out retrieve_nodes complete.
    No state mutation — just ensures all retrieve_nodes finish before
    relevance evaluation begins."""

    return {}


async def direct_generation_node(state: schema, config: RunnableConfig | None = None):
    with observe_node_duration("direct_generation_node"):
        summary = state.get("local_memory_summary") or ""
        history_msgs = state.get("messages") or []
        msgs_to_include = state.get("messages_to_include") or 0

        num_msgs = msgs_to_include * 2
        recent_history = (
            history_msgs[-num_msgs:] if (num_msgs > 0 and history_msgs) else []
        )

        prompt_msgs = [SystemMessage(content=sys_prompt_for_direct_generation_node)]
        if summary:
            prompt_msgs.append(
                SystemMessage(content=f"Prior Conversation Summary:\n{summary}")
            )
        prompt_msgs.extend(recent_history)
        prompt_msgs.append(HumanMessage(content=state["user_query"]))

        response = await generation_model.ainvoke(prompt_msgs)
        usage = response.usage_metadata or {}
        record_llm_tokens("direct_generation_node", usage)
        await _notify_token_usage(config, usage)
        return {
            "generated_response": _extract_r1_text(response.content),
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }


def fanout_relevant_node(state: schema):
    contexts = state.get("retrieved_contexts", [])

    # Deduplicate contexts since operator.add reducer may accumulate duplicates
    seen = set()
    unique_contexts = []
    for ctx in contexts:
        if ctx not in seen:
            seen.add(ctx)
            unique_contexts.append(ctx)

    if not unique_contexts:
        return "aggregate_relevance"

    lst = []
    for context in unique_contexts:
        lst.append(
            Send(
                "is_relevant_node",
                {"context": context, "user_query": state["user_query"]},
            )
        )

    return lst


async def is_relevant_node(inp, config: RunnableConfig | None = None):
    with observe_node_duration("is_relevant_node"):
        sys_prompt = SystemMessage(content=sys_prompt_for_is_relevant_node)
        hmn_prompt = (
            f"Query - {inp['user_query']}" + f"\n Context - \n {inp['context']}"
        )

        res, usage = await _invoke_structured(
            decision_model,
            schema_for_is_relevant_node,
            [sys_prompt, HumanMessage(content=hmn_prompt)],
        )
        record_llm_tokens("is_relevant_node", usage)
        await _notify_token_usage(config, usage)
        RAG_RELEVANCE_SCORE.observe(res.relevance_score)

        out = {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }
        if res.is_relevant_context:
            # Write to scored buffer; aggregate_relevance will sort and write to relevant_contexts
            out["scored_relevant_contexts"] = [
                {"score": res.relevance_score, "context": inp["context"]}
            ]
        return out


def aggregate_relevance(state):
    """Sort all relevant contexts by descending relevance score, then
    write them to relevant_contexts in that order."""
    scored = state.get("scored_relevant_contexts") or []
    # Sort descending — highest relevance score first
    sorted_scored = sorted(scored, key=lambda x: x["score"], reverse=True)
    sorted_contexts = [item["context"] for item in sorted_scored]
    RAG_RELEVANT_DOCS_COUNT.observe(len(sorted_contexts))
    return {
        "relevant_contexts": sorted_contexts,
        # Reset the scored buffer so it doesn't bleed into the next turn
        "scored_relevant_contexts": [{"context": "-1", "score": -1}],
    }


async def answer_from_context_node(state: schema, config: RunnableConfig | None = None):
    with observe_node_duration("answer_from_context_node"):
        contexts = state["relevant_contexts"]
        sys_prompt = SystemMessage(content=sys_prompt_for_answer_from_context_node)
        msgs_to_include = state.get("messages_to_include") or 0

        context = ""
        for i in contexts:
            context += i
            context += "\n"

        summary = state.get("local_memory_summary") or ""
        history_msgs = state.get("messages") or []
        num_msgs = msgs_to_include * 2
        recent_history = (
            history_msgs[-num_msgs:] if (num_msgs > 0 and history_msgs) else []
        )

        history_str = ""
        if summary:
            history_str += f"Prior Conversation Summary:\n{summary}\n\n"
        if recent_history:
            history_str += f"Recent Conversation History ({msgs_to_include} turn(s)):\n"
            for m in recent_history:
                role = "Human" if isinstance(m, HumanMessage) else "AI"
                history_str += f"{role}: {m.content}\n"
            history_str += "\n"

        hmn_prompt = HumanMessage(
            content=f"{history_str}Query - {state['user_query']} \n\n Contexts - \n {context}"
        )
        inp = [sys_prompt, hmn_prompt]

        res, usage = await _invoke_structured(
            context_answer_model, schema_for_answer_from_context_node, inp
        )
        record_llm_tokens("answer_from_context_node", usage)
        await _notify_token_usage(config, usage)
        return {
            "generated_response": res.response,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }


async def check_answer_grounded_node(
    state: schema, config: RunnableConfig | None = None
):
    with observe_node_duration("check_answer_grounded_node"):
        if state["max_retry_for_groundness_checking"] <= 0:
            RAG_GROUNDING_CHECKS_TOTAL.labels(result="max_retries_exhausted").inc()
            return {
                # because max_retry_for_groundness_checking =0 so even if answer is not grounded we are not going to modify it so there is no sense of checking here
                "is_grounded": "fully_supported",
                "evidence": "max_retries_exhausted",
                "input_tokens": 0,
                "output_tokens": 0,
            }
        contexts = state["relevant_contexts"]
        sys_prompt = SystemMessage(content=sys_prompt_for_check_answer_grounded_node)
        context = ""
        for i in contexts:
            context += i
            context += "\n"

        human_pr = HumanMessage(
            content=f"Answer - {state['generated_response']} \n Contexts - {context}"
        )

        res, usage = await _invoke_structured(
            grounding_model,
            schema_for_check_answer_grounded_node,
            [sys_prompt, human_pr],
        )
        record_llm_tokens("check_answer_grounded_node", usage)
        await _notify_token_usage(config, usage)
        RAG_GROUNDING_CHECKS_TOTAL.labels(result=str(res.is_grounded)).inc()

        return {
            "is_grounded": res.is_grounded,
            "evidence": res.evidence,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }


async def revise_answer_node(state: schema, config: RunnableConfig | None = None):
    with observe_node_duration("revise_answer_node"):
        if state["max_retry_for_groundness_checking"] <= 0:
            return {
                # because max_retry_for_groundness_checking <= 0 so even if answer is not grounded we are not going to modify it
                "generated_response": state["generated_response"],
                "input_tokens": 0,
                "output_tokens": 0,
            }
        RAG_RETRY_LOOPS_TOTAL.labels(loop="grounding").inc()
        contexts = state["relevant_contexts"]
        context = ""
        for i in contexts:
            context += i
            context += "\n"
        generated_response = state["generated_response"]
        user_query = state["user_query"]
        evidence = state["evidence"]

        sys_prompt = SystemMessage(content=sys_prompt_for_revise_answer_node)

        human_pr = HumanMessage(
            content=f"""Query - {user_query} \n\n Generated Response - {generated_response} \n\n Contexts - {context} \n\n Evidence - {evidence}"""
        )

        revised_answer, usage = await _invoke_structured(
            critic_model,
            schema_for_revise_answer_node,
            [sys_prompt, human_pr],
        )
        record_llm_tokens("revise_answer_node", usage)
        await _notify_token_usage(config, usage)

        return {
            "generated_response": revised_answer.revised_response,
            "max_retry_for_groundness_checking": state[
                "max_retry_for_groundness_checking"
            ]
            - 1,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }


async def is_answer_relevant_node(state: schema, config: RunnableConfig | None = None):
    with observe_node_duration("is_answer_relevant_node"):
        if state["max_retry_for_answer_relevant_checking"] <= 0:
            RAG_ANSWER_RELEVANCE_CHECKS_TOTAL.labels(
                result="max_retries_exhausted"
            ).inc()
            return {
                # because max_retry_for_answer_relevant_checking =0 so even if answer is not relevant we are not going to modify it so there is no sense of checking here
                "is_answer_relevant": True,
                "relevance_explanation": "max_retries_exhausted",
                "input_tokens": 0,
                "output_tokens": 0,
            }
        user_query = state["user_query"]
        generated_response = state["generated_response"]

        sys_prompt = SystemMessage(content=sys_prompt_for_is_answer_relevant_node)
        human_pr = HumanMessage(
            content=f"Query - {user_query} \n\n Generated Response - {generated_response}"
        )

        res, usage = await _invoke_structured(
            judge_model,
            schema_for_is_answer_relevant_node,
            [sys_prompt, human_pr],
        )
        record_llm_tokens("is_answer_relevant_node", usage)
        await _notify_token_usage(config, usage)
        RAG_ANSWER_RELEVANCE_CHECKS_TOTAL.labels(
            result="relevant" if res.is_relevant else "irrelevant"
        ).inc()
        return {
            "is_answer_relevant": res.is_relevant,
            "relevance_explanation": res.explanation,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }


async def rewrite_answer_node(state: schema, config: RunnableConfig | None = None):
    with observe_node_duration("rewrite_answer_node"):
        RAG_RETRY_LOOPS_TOTAL.labels(loop="answer_relevance").inc()
        contexts = state["relevant_contexts"]
        context = ""
        for i in contexts:
            context += i
            context += "\n"

        generated_response = state["generated_response"]
        user_query = state["user_query"]
        relevance_explanation = state.get("relevance_explanation", "")

        sys_prompt = SystemMessage(content=sys_prompt_for_rewrite_answer_node)
        human_pr = HumanMessage(
            content=f"""Query - {user_query} \n\n Previous Answer - {generated_response} \n\n Contexts - {context} \n\n Relevance Explanation - {relevance_explanation}"""
        )

        res, usage = await _invoke_structured(
            answer_rewrite_model,
            schema_for_rewrite_answer_node,
            [sys_prompt, human_pr],
        )
        record_llm_tokens("rewrite_answer_node", usage)
        await _notify_token_usage(config, usage)
        return {
            "generated_response": res.rewritten_response,
            "max_retry_for_answer_relevant_checking": state[
                "max_retry_for_answer_relevant_checking"
            ]
            - 1,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }


async def generate_web_search_query_node(
    state: schema, config: RunnableConfig | None = None
):
    with observe_node_duration("generate_web_search_query_node"):
        inp = [
            SystemMessage(content=sys_prompt_for_web_search_query_node),
            HumanMessage(content=f"User Query - {state['user_query']}"),
        ]
        parsed, usage = await _invoke_structured(
            query_gen_model, schema_for_web_search_query_node, inp
        )
        record_llm_tokens("generate_web_search_query_node", usage)
        await _notify_token_usage(config, usage)
        res = parsed.web_search_queries[:3]
        return {
            "web_search_queries": res,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }


async def web_search_node(state: schema):
    with observe_node_duration("web_search_node"):
        queries = state.get("web_search_queries") or [state["user_query"]]
        if not queries:
            queries = [state["user_query"]]

        async def run_search(query):
            search_start = time.perf_counter()
            try:
                x = await tavily_tool.ainvoke(query)
                TAVILY_SEARCH_REQUESTS_TOTAL.labels(status="ok").inc()
                return x.get("results", [])
            except Exception:
                TAVILY_SEARCH_REQUESTS_TOTAL.labels(status="error").inc()
                logger.exception("tavily_search_failed", query=query)
                return []
            finally:
                TAVILY_SEARCH_DURATION_SECONDS.observe(
                    time.perf_counter() - search_start
                )

        import asyncio

        results_list = await asyncio.gather(*(run_search(q) for q in queries))

        res = []
        seen_urls = set()
        for results in results_list:
            for r in results:
                if r["url"] not in seen_urls:
                    seen_urls.add(r["url"])
                    p = f"Source - {r['url']} \n title - {r['title']} \n {r['content']}"
                    res.append(p)
        return {"relevant_contexts": res, "web_searched": True}


def memory_node(state: schema):
    messages = list(state.get("messages") or [])
    user_query = state.get("user_query", "")
    generated_response = state.get("generated_response", "")

    if user_query:
        messages.append(HumanMessage(id=str(uuid.uuid4()), content=user_query))
    if generated_response:
        messages.append(AIMessage(id=str(uuid.uuid4()), content=generated_response))

    current_counter = state.get("turns_until_summary_update")
    max_turns = state.get("max_turns_before_summarisation") or 2
    if current_counter is None:
        current_counter = max_turns

    new_counter = current_counter - 1

    messages_to_inc = state.get("messages_to_include")
    if messages_to_inc is None:
        messages_to_inc = 0
    new_messages_to_inc = messages_to_inc + 1

    return {
        "messages": messages,
        "turns_until_summary_update": new_counter,
        "messages_to_include": new_messages_to_inc,
    }


async def modify_short_term_memory_node(
    state: schema, config: RunnableConfig | None = None
):
    with observe_node_duration("modify_short_term_memory_node"):
        RAG_MEMORY_SUMMARIZATIONS_TOTAL.inc()
        summary = state.get("local_memory_summary") or "No prior summary."
        messages = state.get("messages") or []
        max_turns = state.get("max_turns_before_summarisation") or 2

        # Extract the conversation turns that occurred since last summary (latest max_turns * 2 messages)
        recent_msgs = messages[-(max_turns * 2) :]
        recent_conv_str = ""
        for msg in recent_msgs:
            role = "Human" if isinstance(msg, HumanMessage) else "AI"
            recent_conv_str += f"{role}: {msg.content}\n"

        prompt = [
            SystemMessage(content=sys_prompt_for_modify_short_term_memory_node),
            HumanMessage(
                content=f"Existing Summary:\n{summary}\n\nNew Conversation Turns:\n{recent_conv_str}\n\nPlease generate the updated consolidated summary:"
            ),
        ]

        response = await generation_model.ainvoke(prompt)
        usage = response.usage_metadata or {}
        record_llm_tokens("modify_short_term_memory_node", usage)
        await _notify_token_usage(config, usage)
        updated_summary = _extract_r1_text(response.content)

        return {
            "local_memory_summary": updated_summary,
            "turns_until_summary_update": max_turns,
            "messages_to_include": 0,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }
