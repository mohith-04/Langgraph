# Simple LangGraph Research Assistant

A small, easy-to-read **AI Research Assistant** built with LangGraph — no Docker, no database setup, no frontend boilerplate.

## Files (only 5 Python files!)

| File | What it does |
|---|---|
| `state.py` | Shared `ResearchState` (`TypedDict` + `operator.add` reducers) |
| `tools.py` | Gemini LLM helper, Tavily web search, local PDF search (`pdfs/`), calculator |
| `nodes.py` | All LangGraph nodes (`understand`, `create_plan`, `human_review`, `research`, `evaluate`, `write_report`) |
| `graph.py` | Connects nodes into a `StateGraph` with routing, loop, `interrupt`, and `MemorySaver` |
| `app.py` | Terminal runner (streams step-by-step, asks you to approve the plan, saves Markdown report to `reports/`) |
| `test_app.py` | Simple `pytest` checks (runs without API keys) |

## Setup

1. Open `.env` and paste your two API keys:
   ```env
   GOOGLE_API_KEY=your_gemini_key_here
   GEMINI_MODEL=gemini-2.5-flash
   TAVILY_API_KEY=your_tavily_key_here
   ```
   - Gemini free key: https://aistudio.google.com/apikey
   - Tavily free key: https://tavily.com

2. *(Optional)* Drop any `.pdf` files into the `pdfs/` folder and the assistant will search them too!

## Run

```powershell
# Ask anything interactively
.\.venv\Scripts\python app.py

# Or pass the prompt directly
.\.venv\Scripts\python app.py "Research Generative AI in healthcare"

# Print the LangGraph Mermaid diagram
.\.venv\Scripts\python app.py --diagram

# Run tests (works even with blank API keys)
.\.venv\Scripts\pytest -v
```
