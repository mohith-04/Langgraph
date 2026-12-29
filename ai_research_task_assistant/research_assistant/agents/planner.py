from research_assistant.config import get_llm
from research_assistant.schemas import ResearchPlan

def create_research_plan(request: str, classification: dict) -> dict:
    prompt = f'''
Create 2 to 6 specific research tasks for this request.
Each task must have a unique ID (task_1, task_2...),
a title, description, expected output, and source_types
chosen from web, documents, both.
Avoid redundant tasks. Use documents only if uploaded documents
are relevant; web is appropriate for external/current information.

REQUEST: {request}
CLASSIFICATION: {classification}
'''
    result = get_llm(0).with_structured_output(ResearchPlan).invoke(prompt)
    return result.model_dump()
