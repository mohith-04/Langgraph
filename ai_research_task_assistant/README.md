# AI-Powered Multi-Step Research and Task Assistant

Colab-first modular implementation using:
- Gemini through `langchain-google-genai`
- Tavily for web search
- PyPDF for PDF text extraction
- FAISS for local vector retrieval
- LangGraph for orchestration
- Gradio for a lightweight Colab UI

## 1. Colab setup

```python
%pip install -q -r requirements.txt
import os, getpass
os.environ["GOOGLE_API_KEY"] = getpass.getpass("Gemini API key: ")
os.environ["TAVILY_API_KEY"] = getpass.getpass("Tavily API key: ")
```

Upload/unzip this project in Colab, then run from the directory containing `research_assistant/`.

## 2. Quick start

```python
from research_assistant.graph.workflow import build_workflow

app = build_workflow()
result = app.invoke({
    "user_request": "Research the current uses, benefits, and limitations of RAG.",
    "uploaded_files": [],
    "approval_status": "approved",
    "research_iterations": 0,
    "web_results": [],
    "document_results": [],
    "errors": []
})
print(result.get("final_report", result))
```

For PDF research, upload PDFs into `data/` or pass their paths in `uploaded_files`.

## 3. Gradio UI

```python
from research_assistant.ui import launch
launch()
```

## 4. Environment variables

Set `GOOGLE_API_KEY` and `TAVILY_API_KEY` in the Colab runtime. Do not put real keys in source files or commit them.

## 5. Architecture

`classifier -> planner -> research (web + PDF) -> analysis -> verification -> report`

The implementation is a practical starter system. Search snippets and extracted PDF text are evidence inputs, not independently guaranteed truth. The verifier checks whether report claims are supported by the collected evidence; it cannot guarantee factual correctness. Always review important claims and source pages.

## 6. Notes

- FAISS indexes are local to the current Colab runtime unless saved to Drive.
- The Gradio interface is a lightweight UI, not a React frontend.
- PostgreSQL, production authentication, cloud deployment, and a hardened multi-user API are intentionally outside this Colab-first bundle.
- The approval field is included as a workflow gate. Set it to `approved` to generate a report. In a later production version, replace this simple gate with a persistent interrupt/resume approval flow.
