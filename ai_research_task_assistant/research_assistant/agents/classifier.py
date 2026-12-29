from research_assistant.config import get_llm
from research_assistant.schemas import Classification

def classify_request(request: str) -> dict:
    prompt = f'''
Classify the user request into exactly one type:
- research: detailed investigation requiring evidence
- question_answering: a direct explanatory answer
- task_planning: an actionable plan or schedule

Extract the topic, objectives, explicit constraints, and expected output.
Do not invent constraints.

USER REQUEST:
{request}
'''
    result = get_llm(0).with_structured_output(Classification).invoke(prompt)
    return result.model_dump()
