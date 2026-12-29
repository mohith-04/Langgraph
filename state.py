"""Shared state passed between every node in our LangGraph workflow."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class ResearchState(TypedDict, total=False):
    # User input
    user_request: str
    request_type: str          # "research" | "qa" | "clarify"
    topic: str

    # Planning
    plan_steps: list[str]
    search_queries: list[str]
    plan_approved: bool

    # Research data (operator.add appends instead of overwriting)
    sources: Annotated[list[dict], operator.add]
    iterations: int
    enough_info: bool
    missing_info: str

    # Final output
    report: str

    # Simple log so you can see what ran
    logs: Annotated[list[str], operator.add]
