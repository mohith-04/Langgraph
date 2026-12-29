from langgraph.graph import StateGraph, START, END
from research_assistant.graph.state import AgentState
from research_assistant.graph.nodes import (
    classify_node, route_after_classification, answer_node, task_plan_node,
    plan_node, research_node, analyze_node, verify_node, report_node, approval_gate
)

def build_workflow():
    graph = StateGraph(AgentState)
    graph.add_node("classifier", classify_node)
    graph.add_node("answer", answer_node)
    graph.add_node("task_planner", task_plan_node)
    graph.add_node("planner", plan_node)
    graph.add_node("research", research_node)
    graph.add_node("analysis", analyze_node)
    graph.add_node("verification", verify_node)
    graph.add_node("approval", approval_gate)
    graph.add_node("report", report_node)

    graph.add_edge(START, "classifier")
    graph.add_conditional_edges("classifier", route_after_classification, {
        "question_answering": "answer",
        "task_planning": "task_planner",
        "research": "planner",
    })
    graph.add_edge("answer", END)
    graph.add_edge("task_planner", END)
    graph.add_edge("planner", "research")
    graph.add_edge("research", "analysis")
    graph.add_edge("analysis", "verification")
    graph.add_edge("verification", "approval")
    graph.add_conditional_edges("approval",
        lambda s: "report" if s.get("approval_status", "approved") == "approved" else END,
        {"report": "report", END: END})
    graph.add_edge("report", END)
    return graph.compile()
