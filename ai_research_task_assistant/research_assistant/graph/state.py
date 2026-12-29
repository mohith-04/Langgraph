from typing import TypedDict, Annotated, Any
import operator

class AgentState(TypedDict, total=False):
    user_request: str
    request_type: str
    topic: str
    objectives: list[str]
    constraints: list[str]
    expected_output: str
    research_plan: list[dict]
    web_results: Annotated[list[dict[str, Any]], operator.add]
    document_results: Annotated[list[dict[str, Any]], operator.add]
    analysis: str
    verification: dict
    final_report: str
    approval_status: str
    uploaded_files: list[str]
    research_iterations: int
    errors: Annotated[list[str], operator.add]
    current_stage: str
