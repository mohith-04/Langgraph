"""Simple pytest checks verifying the graph works end-to-end (with fake LLM/search)."""

from __future__ import annotations

from types import SimpleNamespace

from langgraph.types import Command

import nodes
from graph import build_graph
from tools import calculate


class FakeStructuredLLM:
    def __init__(self, schema):
        self.schema = schema
        self.eval_calls = 0

    def invoke(self, _messages):
        name = self.schema.__name__
        if name == "Classification":
            return nodes.Classification(request_type="research", topic="AI in healthcare")
        if name == "ResearchPlan":
            return nodes.ResearchPlan(
                steps=["Search web", "Check sources", "Write report"],
                search_queries=["AI in healthcare 2025"],
            )
        if name == "Evaluation":
            return nodes.Evaluation(enough_info=True)
        raise AssertionError(f"Unexpected schema: {name}")


class FakeLLM:
    def with_structured_output(self, schema):
        return FakeStructuredLLM(schema)

    def invoke(self, _messages):
        return SimpleNamespace(content="## Summary\nAI helps doctors with diagnostics [1].")


def test_calculate():
    assert calculate("(120 - 80) / 80 * 100") == 50.0


def test_short_request_asks_clarification():
    app = build_graph()
    result = app.invoke(
        {"user_request": "hi", "sources": [], "logs": []},
        config={"configurable": {"thread_id": "t1"}},
    )
    assert result["request_type"] == "clarify"
    assert "more detail" in result["report"]


def test_full_research_flow_with_human_approval(monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeLLM())
    monkeypatch.setattr(
        nodes,
        "web_search",
        lambda q, max_results=3: [
            {"title": "Healthcare AI Report", "url": "https://example.com/ai", "snippet": "AI improves imaging.", "type": "web"}
        ],
    )
    monkeypatch.setattr(nodes, "search_pdfs", lambda q, max_results=2: [])

    app = build_graph()
    cfg = {"configurable": {"thread_id": "t2"}}

    # 1. Run until human_review interrupts
    paused = app.invoke(
        {"user_request": "Research Generative AI in healthcare", "sources": [], "logs": []},
        config=cfg,
    )
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["topic"] == "AI in healthcare"

    # 2. Resume with approval -> runs research, evaluate, write_report
    done = app.invoke(Command(resume={"action": "approve"}), config=cfg)
    assert done["plan_approved"] is True
    assert "Healthcare AI Report" in done["report"]
    assert len(done["sources"]) == 1


def test_human_reject_stops_workflow(monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeLLM())
    app = build_graph()
    cfg = {"configurable": {"thread_id": "t3"}}

    app.invoke(
        {"user_request": "Research Generative AI in healthcare", "sources": [], "logs": []},
        config=cfg,
    )
    done = app.invoke(Command(resume={"action": "reject"}), config=cfg)
    assert done["plan_approved"] is False
    assert "cancelled" in done["report"].lower()
