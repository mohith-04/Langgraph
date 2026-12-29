from research_assistant.config import get_llm

def generate_report(request: str, analysis: str, verification: dict,
                    web_results: list[dict], document_results: list[dict]) -> str:
    prompt = f'''
Write a clear Markdown research report answering the request.
Include: executive summary, findings, limitations, conclusion,
and a Sources section. Use only the supplied evidence.
Cite web sources with their exact URLs. Cite PDFs by filename and page.
Do not fabricate citations. Clearly label claims that verification
found unsupported or unclear.

REQUEST:
{request}

ANALYSIS:
{analysis}

VERIFICATION:
{verification}

WEB SOURCES AND FINDINGS:
{web_results}

DOCUMENT SOURCES AND FINDINGS:
{document_results}
'''
    return get_llm(0.2).invoke(prompt).content
