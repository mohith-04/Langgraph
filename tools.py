"""Simple tools used by our research assistant."""

from __future__ import annotations

import ast
import operator
import os
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()


# ---------------------------------------------------------------------------
# 1. Gemini LLM helper
# ---------------------------------------------------------------------------
def get_llm():
    """Return a Google Gemini chat model using GOOGLE_API_KEY from `.env`."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is empty. Open `.env` and paste your Gemini API key."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=0.2,
    )


# ---------------------------------------------------------------------------
# 2. Web search tool (Tavily)
# ---------------------------------------------------------------------------
def web_search(query: str, max_results: int = 4) -> list[dict]:
    """Search the web with Tavily and return a list of simple source dicts."""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "TAVILY_API_KEY is empty. Open `.env` and paste your Tavily API key."
        )
    from tavily import TavilyClient

    client = TavilyClient(api_key=api_key)
    response = client.search(query=query, max_results=max_results)

    results = []
    for item in response.get("results", []):
        results.append(
            {
                "title": item.get("title", "Untitled"),
                "url": item.get("url", ""),
                "snippet": item.get("content", "").strip()[:500],
                "type": "web",
            }
        )
    return results


# ---------------------------------------------------------------------------
# 3. Local PDF search tool (put PDFs inside the `pdfs/` folder)
# ---------------------------------------------------------------------------
def search_pdfs(query: str, folder: str = "pdfs", max_results: int = 3) -> list[dict]:
    """Simple keyword search over any PDF files placed in the `pdfs/` folder."""
    pdf_dir = Path(folder)
    if not pdf_dir.exists():
        return []

    words = [w.lower() for w in query.split() if len(w) > 2]
    if not words:
        return []

    matches = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            lower = text.lower()
            score = sum(lower.count(w) for w in words)
            if score > 0:
                matches.append(
                    {
                        "title": f"{pdf_path.name} (page {page_num})",
                        "url": "",
                        "snippet": text[:500],
                        "type": "pdf",
                        "score": score,
                    }
                )

    matches.sort(key=lambda x: x["score"], reverse=True)
    return matches[:max_results]


# ---------------------------------------------------------------------------
# 4. Safe calculator helper (no eval)
# ---------------------------------------------------------------------------
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def calculate(expression: str) -> float:
    """Safely evaluate basic arithmetic like '(120 - 80) / 80 * 100'."""
    tree = ast.parse(expression, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
        raise ValueError(f"Unsupported expression: {expression}")

    return _eval(tree)
