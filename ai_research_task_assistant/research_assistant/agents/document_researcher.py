from research_assistant.config import get_llm
from research_assistant.schemas import Findings
from research_assistant.tools.document_store import retrieve_documents

def conduct_document_research(task: dict, paths: list[str]) -> dict:
    query = f"{task['title']}: {task['description']}"
    docs = retrieve_documents(query, paths, k=5)
    if not docs:
        return {"task_id": task["task_id"], "summary": "No relevant PDF content found.",
                "key_points": [], "information_gaps": ["No extractable matching PDF text."],
                "sources": []}
    context = "\n\n".join(
        f"DOCUMENT: {d['source']} | PAGE: {d['page']}\n{d['content']}"
        for d in docs
    )
    prompt = f'''
Answer the research task using ONLY the provided document excerpts.
Do not add outside facts. Cite document name and page in key points where possible.
If the excerpts do not support an answer, say so.

TASK: {task['title']}
DESCRIPTION: {task['description']}
EXPECTED OUTPUT: {task['expected_output']}

DOCUMENT EXCERPTS:
{context}
'''
    findings = get_llm(0.2).with_structured_output(Findings).invoke(prompt)
    return {
        "task_id": task["task_id"],
        **findings.model_dump(),
        "sources": [
            {"title": d["source"], "page": d["page"]}
            for d in docs
        ]
    }
