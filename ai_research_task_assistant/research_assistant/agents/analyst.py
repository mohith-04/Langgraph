from research_assistant.config import get_llm

def analyze_evidence(request: str, web_results: list[dict], document_results: list[dict]) -> str:
    prompt = f'''
Analyze the evidence collected for the user's request.
Synthesize agreement and disagreement, identify limitations,
and distinguish evidence from inference. Do not invent facts.
Preserve source identifiers/URLs in the analysis.

USER REQUEST:
{request}

WEB EVIDENCE:
{web_results}

DOCUMENT EVIDENCE:
{document_results}
'''
    return get_llm(0.2).invoke(prompt).content
