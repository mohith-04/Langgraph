from pydantic import BaseModel, Field
from research_assistant.config import get_llm

class ActionPlan(BaseModel):
    objective: str
    steps: list[str]

def create_task_plan(request: str) -> dict:
    result = get_llm(0.2).with_structured_output(ActionPlan).invoke(
        f"Create a concise, ordered, actionable plan. Do not invent constraints.\n\n{request}"
    )
    return result.model_dump()
