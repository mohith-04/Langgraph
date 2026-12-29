"""All LangGraph nodes in one simple, easy-to-read file.

Flow:
  understand -> (clarify | answer_qa | plan)
  plan -> human_review (interrupt!) -> research -> evaluate
  evaluate -> (loop back to research if not enough info, max 2 times) -> write_report -> END
"""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from state import ResearchState
from tools import get_llm, search_pdfs, web_search


# ---------------------------------------------------------------------------
# Small Pydantic schemas so Gemini returns clean structured JSON
# ---------------------------------------------------------------------------
class Classification(BaseModel):
    request_type: Literal["research", "qa", "clarify"]
    topic: str


class ResearchPlan(BaseModel):
    steps: list[str] = Field(description="3 to 5 short plan steps")
    search_queries: list[str] = Field(description="2 to 3 focused web search queries")


class Evaluation(BaseModel):
    enough_info: bool
    missing_info: str = ""
    followup_query: str = ""


# ---------------------------------------------------------------------------
# Helper: deduplicate sources by URL or title
# ---------------------------------------------------------------------------
def _dedupe_sources(sources: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for src in sources:
        key = (src.get("url") or src.get("title") or "").strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(src)
    return unique


# ---------------------------------------------------------------------------
# Node 1: Understand & classify the user request
# ---------------------------------------------------------------------------
def understand(state: ResearchState) -> dict:
    request = state["user_request"].strip()
    if len(request.split()) < 3:
        return {
            "request_type": "clarify",
            "topic": request,
            "logs": ["[understand] Request too short -> clarify"],
        }

    llm = get_llm().with_structured_output(Classification)
    result = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Classify the user request:\n"
                    "- 'research': needs web/document research and a report\n"
                    "- 'qa': simple direct question\n"
                    "- 'clarify': too vague to answer"
                )
            ),
            HumanMessage(content=request),
        ]
    )
    return {
        "request_type": result.request_type,
        "topic": result.topic,
        "logs": [f"[understand] type={result.request_type} | topic={result.topic}"],
    }


# ---------------------------------------------------------------------------
# Node 2a: Ask for clarification
# ---------------------------------------------------------------------------
def ask_clarification(state: ResearchState) -> dict:
    msg = (
        "Could you give a little more detail? "
        "Tell me the exact topic and what you want in the report."
    )
    return {
        "report": msg,
        "logs": ["[ask_clarification] Asked user for more details"],
    }


# ---------------------------------------------------------------------------
# Node 2b: Direct Q&A (skip full research pipeline)
# ---------------------------------------------------------------------------
def answer_qa(state: ResearchState) -> dict:
    llm = get_llm()
    reply = llm.invoke(
        [
            SystemMessage(content="Answer the question clearly and briefly."),
            HumanMessage(content=state["user_request"]),
        ]
    )
    return {
        "report": str(reply.content),
        "logs": ["[answer_qa] Answered directly with Gemini"],
    }


# ---------------------------------------------------------------------------
# Node 3: Planner — create steps & search queries
# ---------------------------------------------------------------------------
def create_plan(state: ResearchState) -> dict:
    llm = get_llm().with_structured_output(ResearchPlan)
    result = llm.invoke(
        [
            SystemMessage(
                content="Create a short research plan with 3-5 steps and 2-3 focused search queries."
            ),
            HumanMessage(content=state["user_request"]),
        ]
    )
    return {
        "plan_steps": result.steps,
        "search_queries": result.search_queries,
        "iterations": 0,
        "logs": [f"[create_plan] Created {len(result.steps)} steps and {len(result.search_queries)} queries"],
    }


# ---------------------------------------------------------------------------
# Node 4: Human-in-the-loop — pause and ask user to approve the plan
# ---------------------------------------------------------------------------
def human_review(state: ResearchState) -> Command[Literal["research", "__end__"]]:
    # `interrupt()` pauses the graph and sends this dict to the user.
    decision = interrupt(
        {
            "topic": state.get("topic", ""),
            "plan_steps": state.get("plan_steps", []),
            "search_queries": state.get("search_queries", []),
        }
    )

    action = (decision or {}).get("action", "approve")
    if action == "reject":
        return Command(
            goto="__end__",
            update={
                "plan_approved": False,
                "report": "Research cancelled because you rejected the plan.",
                "logs": ["[human_review] Plan rejected by user"],
            },
        )

    custom_queries = (decision or {}).get("search_queries")
    return Command(
        goto="research",
        update={
            "plan_approved": True,
            "search_queries": custom_queries if custom_queries else state.get("search_queries", []),
            "logs": ["[human_review] Plan approved by user"],
        },
    )


# ---------------------------------------------------------------------------
# Node 5: Research — search the web (Tavily) + local PDFs (`pdfs/`)
# ---------------------------------------------------------------------------
def do_research(state: ResearchState) -> dict:
    queries = state.get("search_queries", [])
    found: list[dict] = []

    for q in queries:
        found.extend(web_search(q, max_results=3))
        found.extend(search_pdfs(q, max_results=2))

    # Avoid adding duplicate sources
    existing = state.get("sources", [])
    unique_new = _dedupe_sources(existing + found)[len(_dedupe_sources(existing)):]
    count = int(state.get("iterations", 0)) + 1

    return {
        "sources": unique_new,
        "iterations": count,
        "logs": [f"[research] Pass #{count}: ran {len(queries)} queries, added {len(unique_new)} new sources"],
    }


# ---------------------------------------------------------------------------
# Node 6: Evaluate — do we have enough info, or should we loop once more?
# ---------------------------------------------------------------------------
def evaluate_research(state: ResearchState) -> Command[Literal["research", "write_report"]]:
    sources = _dedupe_sources(state.get("sources", []))
    iterations = int(state.get("iterations", 0))
    max_loops = 2

    if iterations >= max_loops:
        return Command(
            goto="write_report",
            update={
                "enough_info": True,
                "logs": [f"[evaluate] Max loops ({max_loops}) reached -> write_report"],
            },
        )

    llm = get_llm().with_structured_output(Evaluation)
    result = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Check if these sources are enough to write a good answer. "
                    "If not, provide ONE short `followup_query` to search next."
                )
            ),
            HumanMessage(
                content=(
                    f"Request: {state['user_request']}\n\n"
                    f"Sources collected:\n{json.dumps(sources, indent=2)[:4000]}"
                )
            ),
        ]
    )

    if not result.enough_info and result.followup_query.strip():
        return Command(
            goto="research",
            update={
                "enough_info": False,
                "missing_info": result.missing_info,
                "search_queries": [result.followup_query.strip()],
                "logs": [f"[evaluate] Need more info -> looping with query: '{result.followup_query}'"],
            },
        )

    return Command(
        goto="write_report",
        update={
            "enough_info": True,
            "logs": [f"[evaluate] Enough info ({len(sources)} sources) -> write_report"],
        },
    )


# ---------------------------------------------------------------------------
# Node 7: Write final report with real citations [1], [2], ...
# ---------------------------------------------------------------------------
def write_report(state: ResearchState) -> dict:
    sources = _dedupe_sources(state.get("sources", []))

    source_lines = []
    for i, src in enumerate(sources, start=1):
        loc = src["url"] if src["url"] else "local PDF"
        source_lines.append(f"[{i}] {src['title']} ({loc})\n{src['snippet']}")
    sources_text = "\n\n".join(source_lines) or "No sources found."

    llm = get_llm()
    reply = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Write a clear, well-structured Markdown report answering the user's request. "
                    "Use ONLY facts from the provided sources and cite them inline like [1], [2]."
                )
            ),
            HumanMessage(
                content=f"Request: {state['user_request']}\n\nSources:\n{sources_text}"
            ),
        ]
    )

    refs = "\n".join(
        f"- [{i}] {src['title']}" + (f" — {src['url']}" if src["url"] else " *(Local PDF)*")
        for i, src in enumerate(sources, start=1)
    )
    final_report = f"{str(reply.content).strip()}\n\n## References\n{refs or 'None'}\n"

    return {
        "report": final_report,
        "logs": [f"[write_report] Generated final report with {len(sources)} citations"],
    }
