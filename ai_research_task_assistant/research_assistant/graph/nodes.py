from research_assistant.agents.classifier import classify_request
from research_assistant.agents.planner import create_research_plan
from research_assistant.agents.web_researcher import conduct_web_research
from research_assistant.agents.document_researcher import conduct_document_research
from research_assistant.agents.answerer import answer_question
from research_assistant.agents.task_planner import create_task_plan
from research_assistant.agents.analyst import analyze_evidence
from research_assistant.agents.verifier import verify_analysis
from research_assistant.agents.reporter import generate_report

def classify_node(state):
    data = classify_request(state["user_request"])
    return {**data, "current_stage": "classified"}

def route_after_classification(state):
    return state["request_type"]

def answer_node(state):
    return {"final_report": answer_question(state["user_request"]),
            "current_stage": "answered"}

def task_plan_node(state):
    plan = create_task_plan(state["user_request"])
    return {"final_report": "\n".join(f"{i+1}. {s}" for i, s in enumerate(plan["steps"])),
            "current_stage": "task_plan_created"}

def plan_node(state):
    plan = create_research_plan(state["user_request"], {
        "request_type": state["request_type"], "topic": state["topic"],
        "objectives": state["objectives"], "constraints": state["constraints"],
        "expected_output": state["expected_output"]
    })
    return {"research_plan": plan["tasks"], "current_stage": "planned"}

def research_node(state):
    web, docs = [], []
    paths = state.get("uploaded_files", [])
    for task in state.get("research_plan", []):
        types = task.get("source_types", [])
        if "web" in types or "both" in types:
            try:
                web.append(conduct_web_research(task))
            except Exception as exc:
                web.append({"task_id": task["task_id"], "error": str(exc), "sources": []})
        if ("documents" in types or "both" in types) and paths:
            try:
                docs.append(conduct_document_research(task, paths))
            except Exception as exc:
                docs.append({"task_id": task["task_id"], "error": str(exc), "sources": []})
    return {"web_results": web, "document_results": docs, "current_stage": "researched"}

def analyze_node(state):
    analysis = analyze_evidence(state["user_request"],
        state.get("web_results", []), state.get("document_results", []))
    return {"analysis": analysis, "current_stage": "analyzed"}

def verify_node(state):
    result = verify_analysis(state["user_request"], state["analysis"],
        state.get("web_results", []), state.get("document_results", []))
    return {"verification": result, "current_stage": "verified"}

def report_node(state):
    report = generate_report(state["user_request"], state["analysis"],
        state.get("verification", {}), state.get("web_results", []),
        state.get("document_results", []))
    return {"final_report": report, "current_stage": "reported"}

def approval_gate(state):
    if state.get("approval_status", "approved") != "approved":
        return {"final_report": "Report generation paused: approval_status is not 'approved'.",
                "current_stage": "awaiting_approval"}
    return {"current_stage": "approved"}
