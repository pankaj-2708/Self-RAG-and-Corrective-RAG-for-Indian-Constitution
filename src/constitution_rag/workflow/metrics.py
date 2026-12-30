"""Prometheus metrics for the Self-RAG / Corrective-RAG workflow."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import time

from prometheus_client import Counter, Histogram

# --- Workflow routing & node execution ---

RAG_ROUTE_DECISIONS_TOTAL = Counter(
    "rag_route_decisions_total",
    "Total routing decisions made by the retrieval decider node.",
    ["route"],
)

RAG_NODE_DURATION_SECONDS = Histogram(
    "rag_node_duration_seconds",
    "Execution duration of each LangGraph workflow node in seconds.",
    ["node"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 45.0),
)

RAG_RETRIEVAL_QUERIES_TOTAL = Counter(
    "rag_retrieval_queries_total",
    "Total vector store retrieval queries executed.",
    ["doc_type", "filtered"],
)

RAG_RETRIEVED_DOCS_COUNT = Histogram(
    "rag_retrieved_docs_count",
    "Number of unique documents returned by a retrieval call.",
    buckets=(0, 1, 2, 3, 5, 8, 12, 20),
)

RAG_RELEVANT_DOCS_COUNT = Histogram(
    "rag_relevant_docs_count",
    "Number of contexts kept after relevance grading.",
    buckets=(0, 1, 2, 3, 5, 8, 12, 20),
)

RAG_RELEVANCE_SCORE = Histogram(
    "rag_relevance_score",
    "Relevance score assigned to retrieved contexts by the grader (0-10).",
    buckets=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
)

RAG_WEB_FALLBACK_TOTAL = Counter(
    "rag_web_fallback_total",
    "Total times the workflow fell back to web search.",
    ["trigger"],
)

RAG_GROUNDING_CHECKS_TOTAL = Counter(
    "rag_grounding_checks_total",
    "Outcomes of answer grounding verification checks.",
    ["result"],
)

RAG_ANSWER_RELEVANCE_CHECKS_TOTAL = Counter(
    "rag_answer_relevance_checks_total",
    "Outcomes of answer relevance verification checks.",
    ["result"],
)

RAG_RETRY_LOOPS_TOTAL = Counter(
    "rag_retry_loops_total",
    "Total answer revision or rewrite retry loops executed.",
    ["loop"],
)

RAG_MEMORY_SUMMARIZATIONS_TOTAL = Counter(
    "rag_memory_summarizations_total",
    "Total short-term memory summarization executions.",
)

# --- LLM usage & structured output health ---

LLM_TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "Total LLM input and output tokens consumed by workflow node.",
    ["node", "direction"],
)

LLM_STRUCTURED_OUTPUT_ERRORS_TOTAL = Counter(
    "llm_structured_output_errors_total",
    "Total structured output parsing or empty-result errors.",
    ["schema", "error_type"],
)

# --- External dependencies ---

GUARDRAIL_CHECKS_TOTAL = Counter(
    "guardrail_checks_total",
    "Total Bedrock Guardrail evaluations by source and action.",
    ["source", "action"],
)

GUARDRAIL_DURATION_SECONDS = Histogram(
    "guardrail_duration_seconds",
    "Latency of Bedrock Guardrail API calls in seconds.",
    ["source"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

GUARDRAIL_ERRORS_TOTAL = Counter(
    "guardrail_errors_total",
    "Total errors encountered calling Bedrock Guardrails.",
    ["source"],
)

TAVILY_SEARCH_REQUESTS_TOTAL = Counter(
    "tavily_search_requests_total",
    "Total Tavily web search requests by status.",
    ["status"],
)

TAVILY_SEARCH_DURATION_SECONDS = Histogram(
    "tavily_search_duration_seconds",
    "Latency of Tavily web search requests in seconds.",
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0),
)

VECTOR_SEARCH_DURATION_SECONDS = Histogram(
    "vector_search_duration_seconds",
    "Latency of ChromaDB similarity search calls in seconds.",
    ["filtered"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

VECTOR_SEARCH_ERRORS_TOTAL = Counter(
    "vector_search_errors_total",
    "Total errors encountered during vector store similarity searches.",
)


@contextmanager
def observe_node_duration(node: str) -> Iterator[None]:
    """Measure and record the execution duration of a workflow node."""
    start = time.perf_counter()
    try:
        yield
    finally:
        RAG_NODE_DURATION_SECONDS.labels(node=node).observe(
            time.perf_counter() - start
        )


def record_llm_tokens(node: str, usage: dict | None) -> None:
    """Record input and output token counts for a workflow node."""
    if not usage:
        return
    in_tokens = int(usage.get("input_tokens") or 0)
    out_tokens = int(usage.get("output_tokens") or 0)
    if in_tokens > 0:
        LLM_TOKENS_TOTAL.labels(node=node, direction="input").inc(in_tokens)
    if out_tokens > 0:
        LLM_TOKENS_TOTAL.labels(node=node, direction="output").inc(out_tokens)
