import os
from tavily import TavilyClient

def search_web(query: str, max_results: int = 5) -> list[dict]:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("Set TAVILY_API_KEY in the environment.")
    client = TavilyClient(api_key=key)
    response = client.search(query=query, max_results=max_results, search_depth="basic")
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
            "score": item.get("score", 0),
        }
        for item in response.get("results", [])
    ]
