"""Build and compile the simple LangGraph workflow."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from nodes import (
    answer_qa,
    ask_clarification,
    create_plan,
    do_research,
    evaluate_research,
    human_review,
    understand,
    write_report,
)
from state import ResearchState


def route_after_understand(state: ResearchState) -> str:
    """Conditional edge router based on request_type."""
    req_type = state.get("request_type", "research")
    if req_type == "clarify":
        return "ask_clarification"
    if req_type == "qa":
        return "answer_qa"
    return "create_plan"


def build_graph(checkpointer=None):
    """Assemble and compile the Research Assistant StateGraph."""
    builder = StateGraph(ResearchState)

    # 1. Add nodes
    builder.add_node("understand", understand)
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("answer_qa", answer_qa)
    builder.add_node("create_plan", create_plan)
    builder.add_node("human_review", human_review)
    builder.add_node("research", do_research)
    builder.add_node("evaluate", evaluate_research)
    builder.add_node("write_report", write_report)

    # 2. Wire edges
    builder.add_edge(START, "understand")
    builder.add_conditional_edges(
        "understand",
        route_after_understand,
        {
            "ask_clarification": "ask_clarification",
            "answer_qa": "answer_qa",
            "create_plan": "create_plan",
        },
    )
    builder.add_edge("create_plan", "human_review")
    builder.add_edge("research", "evaluate")
    # Note: `human_review` and `evaluate` choose the next node dynamically via `Command`

    builder.add_edge("ask_clarification", END)
    builder.add_edge("answer_qa", END)
    builder.add_edge("write_report", END)

    # 3. Compile with MemorySaver checkpointer (required for interrupt/resume!)
    return builder.compile(checkpointer=checkpointer or MemorySaver())
