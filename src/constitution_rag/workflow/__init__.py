import os
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from contextlib import asynccontextmanager

from .state import schema
from .nodes import (
    retrieval_decider_node,
    retrieve_node,
    direct_generation_node,
    is_relevant_node,
    answer_from_context_node,
    check_answer_grounded_node,
    revise_answer_node,
    is_answer_relevant_node,
    rewrite_answer_node,
    web_search_node,
    generate_retriever_query_node,
    generate_web_search_query_node,
    fanout_relevant_node,
    aggregate_relevance,
    fanout_retrieve_node,
    aggregate_retrieval,
    memory_node,
    modify_short_term_memory_node,
    input_guardrail_node,
    output_guardrail_node,
)
from .edges import (
    retrieval_decider_condition,
    is_relevant_condition,
    verify_answer_condition,
    is_grounded_condition,
    is_answer_relevant_condition,
    memory_summary_condition,
    input_guardrail_condition,
    output_guardrail_condition,
)
from .observability import (
    build_langfuse_config,
    flush_langfuse,
    get_langfuse_handler,
    is_langfuse_enabled,
)

graph = StateGraph(state_schema=schema)

graph.add_node("input_guardrail_node", input_guardrail_node)
graph.add_node("output_guardrail_node", output_guardrail_node)
graph.add_node("retrieval_decider_node", retrieval_decider_node)
graph.add_node("generate_retriever_query_node", generate_retriever_query_node)
graph.add_node("retrieve_node", retrieve_node)
graph.add_node("direct_generation_node", direct_generation_node)
graph.add_node("is_relevant_node", is_relevant_node)
graph.add_node("answer_from_context_node", answer_from_context_node)
graph.add_node("check_answer_grounded_node", check_answer_grounded_node)
graph.add_node("revise_answer_node", revise_answer_node)
graph.add_node("is_answer_relevant_node", is_answer_relevant_node)
graph.add_node("rewrite_answer_node", rewrite_answer_node)
graph.add_node("generate_web_search_query_node", generate_web_search_query_node)
graph.add_node("web_search_node", web_search_node)
graph.add_node("aggregate_retrieval", aggregate_retrieval)
graph.add_node("aggregate_relevance", aggregate_relevance)
graph.add_node("memory_node", memory_node)
graph.add_node("modify_short_term_memory_node", modify_short_term_memory_node)

graph.add_edge(START, "input_guardrail_node")
graph.add_conditional_edges(
    "input_guardrail_node",
    input_guardrail_condition,
    {"allowed": "retrieval_decider_node", "blocked": END},
)
graph.add_conditional_edges(
    "retrieval_decider_node",
    retrieval_decider_condition,
    {
        "retrieval": "generate_retriever_query_node",
        "None": "direct_generation_node",
        "web_search": "generate_web_search_query_node",
    },
)
graph.add_conditional_edges(
    "generate_retriever_query_node",
    fanout_retrieve_node,
    path_map=["retrieve_node"],
)
graph.add_edge("generate_web_search_query_node", "web_search_node")
graph.add_edge("direct_generation_node", "output_guardrail_node")
graph.add_edge("retrieve_node", "aggregate_retrieval")
graph.add_conditional_edges(
    "aggregate_retrieval",
    fanout_relevant_node,
    path_map=["is_relevant_node", "aggregate_relevance"],
)
graph.add_edge("is_relevant_node", "aggregate_relevance")
graph.add_conditional_edges(
    "aggregate_relevance",
    is_relevant_condition,
    {True: "answer_from_context_node", False: "generate_web_search_query_node"},
)
graph.add_edge("web_search_node", "answer_from_context_node")
graph.add_conditional_edges(
    "answer_from_context_node",
    verify_answer_condition,
    {True: "check_answer_grounded_node", False: "output_guardrail_node"},
)
graph.add_conditional_edges(
    "check_answer_grounded_node",
    is_grounded_condition,
    {True: "is_answer_relevant_node", False: "revise_answer_node"},
)
graph.add_edge("revise_answer_node", "check_answer_grounded_node")
graph.add_conditional_edges(
    "is_answer_relevant_node",
    is_answer_relevant_condition,
    {True: "output_guardrail_node", False: "rewrite_answer_node"},
)
graph.add_edge("rewrite_answer_node", "is_answer_relevant_node")
graph.add_conditional_edges(
    "memory_node",
    memory_summary_condition,
    {"summarize": "modify_short_term_memory_node", "end": END},
)
graph.add_edge("modify_short_term_memory_node", END)
graph.add_conditional_edges(
    "output_guardrail_node",
    output_guardrail_condition,
    {"allowed": "memory_node", "blocked": END},
)


_initialized_uris: set[str] = set()


@asynccontextmanager
async def get_workflow(db_uri: str | None = None):
    if db_uri is None:
        db_uri = os.getenv("CHECKPOINTER_DB_URI")
    if not db_uri:
        raise ValueError("CHECKPOINTER_DB_URI environment variable is not set")
    async with AsyncPostgresSaver.from_conn_string(db_uri) as ck_ptr:
        if db_uri not in _initialized_uris:
            await ck_ptr.setup()
            _initialized_uris.add(db_uri)
        workflow = graph.compile(checkpointer=ck_ptr)
        langfuse_handler = get_langfuse_handler()
        if langfuse_handler is not None:
            workflow = workflow.with_config({"callbacks": [langfuse_handler]})
        yield workflow, ck_ptr


def save_workflow_image(output_path: str = "assets/workflow_image.png") -> None:
    """Compile the graph without a checkpointer and write its mermaid PNG."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    temp_workflow = graph.compile()
    graph_png_bytes = temp_workflow.get_graph().draw_mermaid_png()
    with open(output_path, "wb") as f:
        f.write(graph_png_bytes)
