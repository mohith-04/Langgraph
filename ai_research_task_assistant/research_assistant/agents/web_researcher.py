from research_assistant.config import get_llm
from research_assistant.schemas import Findings
from research_assistant.tools.web_search import search_web

def conduct_web_research(task: dict) -> dict:
    query = f"{task['title']}: {task['description']}"
    sources = search_web(query, max_results=5)
    if not sources:
        return {"task_id": task["task_id"], "summary": "No results found.",
                "key_points": [], "information_gaps": ["No web sources retrieved."],
                "sources": []}
    context = "\n\n".join(
        f"TITLE: {s['title']}\nURL: {s['url']}\nCONTENT: {s['content']}"
        for s in sources
    )
    prompt = f'''
Synthesize the search results for the assigned task.
Use only the supplied material. Do not invent facts, numbers, or sources.
Mention uncertainty and gaps. Do not imply that snippets are full-page verification.

TASK: {task['title']}
DESCRIPTION: {task['description']}
EXPECTED OUTPUT: {task['expected_output']}

SEARCH RESULTS:
{context}
'''
    findings = get_llm(0.2).with_structured_output(Findings).invoke(prompt)
    return {
        "task_id": task["task_id"],
        **findings.model_dump(),
        "sources": [{"title": s["title"], "url": s["url"]} for s in sources]
    }
