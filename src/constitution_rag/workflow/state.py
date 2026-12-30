from typing import TypedDict, List, Literal, Optional, Annotated
import operator
from pydantic import Field
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


def deduplicate_reducer(existing: List[str], new: List[str]) -> List[str]:
    if existing is None:
        existing = []
    if new is None:
        new = []

    # to reset after turn
    if len(new) != 0 and new[0] == "-1":
        return []

    return list(dict.fromkeys(existing + new))


def scored_contexts_reducer(existing: List[dict], new: List[dict]) -> List[dict]:
    """Accumulates {score, context} dicts from each is_relevant_node fan-out.
    Resets on a sentinel dict where context == '-1'."""
    if existing is None:
        existing = []
    if new is None:
        new = []
    if len(new) != 0 and new[0].get("context") == "-1":
        return []
    return existing + new


class schema(TypedDict):
    retrieval_required: Literal["retrieval", "web_search", "None"]  # Routing decision: vector retrieval, web search, or direct answer.
    web_searched: bool  # Whether web search has been performed for the current turn.
    user_query: str  # Current user query (may be modified by input guardrails).
    retriever_queries: Optional[List[dict]]  # Optimized search query dicts with query, doc_type, and number.
    web_search_queries: Optional[List[str]]  # Optimized query strings generated for web search.
    retrieved_contexts: Annotated[List[str], deduplicate_reducer]  # Deduplicated raw chunks retrieved from the vector store.
    relevant_contexts: Annotated[List[str], deduplicate_reducer]  # Relevant contexts sorted by descending score or from web search.
    scored_relevant_contexts: Annotated[List[dict], scored_contexts_reducer]  # Temporary buffer of {score, context} dicts before sorting.
    answer_for_query: str  # Answer string for the query.
    generated_response: str  # Latest LLM-generated (or guardrail-blocked) response for the user.
    verify_answer: bool  # Whether to run post-generation grounding and answer-relevance verification loops.
    is_grounded: Optional[Literal["fully_supported", "not_fully_supported"]]  # Whether the generated response is fully grounded in contexts.
    is_supported: bool  # Boolean flag indicating whether the response is supported.
    is_answer_relevant: Optional[bool]  # Whether the generated response adequately answers the user query.
    relevance_explanation: str  # Reason why the answer is not relevant, or status message.
    evidence: str  # Evidence explaining why an answer is unsupported (or retry status).
    k: Optional[int] = Field(default=3)  # Number of documents to retrieve per vector search query.
    max_retriever_queries: Optional[int] = Field(default=3)  # Maximum number of retriever queries to generate.
    max_retry_for_groundness_checking: Optional[int] = Field(default=3)  # Remaining retries for revising ungrounded answers.
    max_retry_for_answer_relevant_checking: Optional[int] = Field(default=2)  # Remaining retries for rewriting irrelevant answers.
    messages: List[BaseMessage]  # Full conversation message history (HumanMessage and AIMessage).
    local_memory_summary: Optional[str]  # Rolling consolidated summary of older conversation turns.
    max_turns_before_summarisation: Optional[int]  # Number of turns before updating the rolling summary.
    turns_until_summary_update: Optional[int]  # Countdown of turns remaining until the next summary update.
    messages_to_include: Optional[int]  # Number of recent unsummarized turns to include in prompts.
    input_tokens: Annotated[int, operator.add]  # Cumulative input token count across workflow nodes.
    output_tokens: Annotated[int, operator.add]  # Cumulative output token count across workflow nodes.
    message: Optional[str]  # Status or error message (e.g., guardrail block notification).
    input_guardrail_intervened: bool  # Whether the input guardrail modified or blocked the query.
    output_guardrail_intervened: bool  # Whether the output guardrail modified or blocked the response.
    input_guardrail_blocked: bool  # Whether the input guardrail completely blocked the query.
    output_guardrail_blocked: bool  # Whether the output guardrail completely blocked the response.
