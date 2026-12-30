import structlog

from .metrics import RAG_ROUTE_DECISIONS_TOTAL, RAG_WEB_FALLBACK_TOTAL
from .state import schema

logger = structlog.get_logger(__name__)


def retrieval_decider_condition(state: schema):
    decision = state["retrieval_required"]
    RAG_ROUTE_DECISIONS_TOTAL.labels(route=str(decision)).inc()
    logger.info("workflow_decision", edge="retrieval_decider", decision=decision)
    return decision


def input_guardrail_condition(state: schema):
    decision = "blocked" if state.get("input_guardrail_blocked") else "allowed"
    logger.info("workflow_decision", edge="input_guardrail", decision=decision)
    return decision


def output_guardrail_condition(state: schema):
    decision = "blocked" if state.get("output_guardrail_blocked") else "allowed"
    logger.info("workflow_decision", edge="output_guardrail", decision=decision)
    return decision


def is_relevant_condition(state: schema):
    decision = len(state["relevant_contexts"]) > 0
    if not decision:
        RAG_WEB_FALLBACK_TOTAL.labels(trigger="no_relevant_context").inc()
    logger.info(
        "workflow_decision",
        edge="is_relevant",
        decision=decision,
        relevant_count=len(state["relevant_contexts"]),
    )
    return decision


def verify_answer_condition(state: schema):
    decision = bool(state.get("verify_answer"))
    logger.info("workflow_decision", edge="verify_answer", decision=decision)
    return decision


def is_grounded_condition(state: schema):
    decision = (
        state["is_grounded"] == "fully_supported"
        or state["max_retry_for_groundness_checking"] <= 0
    )
    logger.info(
        "workflow_decision",
        edge="is_grounded",
        decision=decision,
        is_grounded=state["is_grounded"],
        retries_left=state["max_retry_for_groundness_checking"],
    )
    return decision


def is_answer_relevant_condition(state: schema):
    decision = (
        state["is_answer_relevant"]
        or state["max_retry_for_answer_relevant_checking"] <= 0
    )
    logger.info(
        "workflow_decision",
        edge="is_answer_relevant",
        decision=decision,
        is_answer_relevant=state["is_answer_relevant"],
        retries_left=state["max_retry_for_answer_relevant_checking"],
    )
    return decision


def memory_summary_condition(state: schema):
    counter = state.get("turns_until_summary_update")
    decision = "summarize" if (counter is not None and counter <= 0) else "end"
    logger.info(
        "workflow_decision",
        edge="memory_summary",
        decision=decision,
        turns_until_summary_update=counter,
    )
    return decision
