"""LangGraph workflow assembly: Router -> Parser -> Matcher -> Coach <-> Reviewer -> Approval."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.approval import make_approval_node
from app.agents.coach import make_coach_node
from app.agents.matcher import make_matcher_node
from app.agents.parser import make_parser_node
from app.agents.reviewer import reviewer_node
from app.agents.router import make_router_node
from app.agents.state import AxiomForgeState
from app.rag import CareerRAGStore


def _after_router(state: AxiomForgeState) -> str:
    decision = state.get("router_decision")
    if decision is None or decision.route == "invalid_input":
        return END
    return "parser"


def _after_matcher(state: AxiomForgeState) -> str:
    decision = state.get("router_decision")
    if decision is not None and decision.route == "quick_match":
        return END
    return "coach"


def _after_reviewer(state: AxiomForgeState) -> str:
    report = state.get("review_report")
    retries = int(state.get("review_retries", 0))
    max_retries = min(2, int(state.get("max_review_retries", 2)))
    # Note: reviewer_node increments review_retries when requesting a revision.
    # If not approved and we have feedback queued (meaning retry budget remains), loop to coach.
    if report is not None and not report.approved and state.get("reviewer_feedback") and retries <= max_retries:
        return "coach"
    return "approval_gate"


def build_axiomforge_graph(
    llm: BaseChatModel | None = None,
    rag_store: CareerRAGStore | None = None,
    bullets_path: str | None = None,
    checkpointer: InMemorySaver | None = None,
):
    """Compile the AxiomForge multi-agent LangGraph StateGraph with HITL checkpointing."""
    builder = StateGraph(AxiomForgeState)

    builder.add_node("router", make_router_node(llm=llm))
    builder.add_node("parser", make_parser_node(llm=llm))
    builder.add_node("matcher", make_matcher_node(rag_store=rag_store))
    builder.add_node("coach", make_coach_node(llm=llm))
    builder.add_node("reviewer", reviewer_node)
    builder.add_node("approval_gate", make_approval_node(bullets_path=bullets_path))

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        _after_router,
        {"parser": "parser", END: END},
    )
    builder.add_edge("parser", "matcher")
    builder.add_conditional_edges(
        "matcher",
        _after_matcher,
        {"coach": "coach", END: END},
    )
    builder.add_edge("coach", "reviewer")
    builder.add_conditional_edges(
        "reviewer",
        _after_reviewer,
        {"coach": "coach", "approval_gate": "approval_gate"},
    )
    builder.add_edge("approval_gate", END)

    saver = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=saver)
