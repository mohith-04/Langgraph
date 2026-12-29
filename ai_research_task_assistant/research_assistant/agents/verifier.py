from research_assistant.config import get_llm
from research_assistant.schemas import Verification

def verify_analysis(request: str, analysis: str, web_results: list[dict],
                    document_results: list[dict]) -> dict:
    prompt = f'''
Check whether the analysis is supported by the supplied evidence.
Do not use outside knowledge. Identify unsupported specifics,
contradictions, and missing evidence. Be conservative.

REQUEST: {request}
ANALYSIS: {analysis}
WEB RESULTS: {web_results}
DOCUMENT RESULTS: {document_results}
'''
    result = get_llm(0).with_structured_output(Verification).invoke(prompt)
    return result.model_dump()
