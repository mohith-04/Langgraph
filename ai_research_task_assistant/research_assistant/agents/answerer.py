from research_assistant.config import get_llm

def answer_question(request: str) -> str:
    response = get_llm(0.2).invoke(
        "Answer clearly and directly. State uncertainty when needed.\n\n" + request
    )
    return response.content
