from typing import Literal
from pydantic import BaseModel, Field

class Classification(BaseModel):
    request_type: Literal["research", "question_answering", "task_planning"]
    topic: str
    objectives: list[str]
    constraints: list[str]
    expected_output: str

class PlannedTask(BaseModel):
    task_id: str
    title: str
    description: str
    expected_output: str
    source_types: list[Literal["web", "documents", "both"]]

class ResearchPlan(BaseModel):
    tasks: list[PlannedTask]

class Findings(BaseModel):
    summary: str
    key_points: list[str]
    information_gaps: list[str]

class Verification(BaseModel):
    status: Literal["supported", "partially_supported", "insufficient_evidence"]
    supported_claims: list[str]
    unsupported_or_unclear_claims: list[str]
    recommendations: list[str]
