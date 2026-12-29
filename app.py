"""Run the simple AI Research Assistant from your terminal.

Usage:
    python app.py
    python app.py "Research Generative AI in healthcare"
    python app.py --diagram
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from graph import build_graph


def ask_user_to_review(payload: dict) -> dict:
    """Pause in the terminal so the user can approve, edit queries, or reject."""
    print("\n--- HUMAN REVIEW ---")
    print(f"Topic: {payload.get('topic', '')}")
    print("Plan steps:")
    for step in payload.get("plan_steps", []):
        print(f"  - {step}")
    print("Search queries:")
    for q in payload.get("search_queries", []):
        print(f"  * {q}")

    choice = input("\nType [approve / edit / reject] (default: approve): ").strip().lower()
    if choice == "reject":
        return {"action": "reject"}
    if choice == "edit":
        raw = input("Enter new queries separated by commas: ").strip()
        queries = [q.strip() for q in raw.split(",") if q.strip()]
        return {"action": "approve", "search_queries": queries}
    return {"action": "approve"}


def save_report(topic: str, content: str) -> Path:
    """Save the finished Markdown report inside `reports/`."""
    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    safe = "".join(c if c.isalnum() or c in " -_" else "" for c in topic)[:50].strip().replace(" ", "_")
    path = out_dir / f"{safe or 'report'}.md"
    path.write_text(content, encoding="utf-8")
    return path


def run(prompt: str) -> None:
    app = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    current_input: object = {
        "user_request": prompt,
        "sources": [],
        "logs": [],
        "iterations": 0,
    }

    final_report = ""
    topic = "report"

    try:
        while True:
            interrupted = False
            for event in app.stream(current_input, config=config, stream_mode="updates"):
                if "__interrupt__" in event:
                    payload = event["__interrupt__"][0].value
                    decision = ask_user_to_review(payload)
                    current_input = Command(resume=decision)
                    interrupted = True
                    break

                for node_name, update in event.items():
                    print(f"-> {node_name}")
                    if isinstance(update, dict):
                        for line in update.get("logs", []):
                            print(f"   {line}")
                        if update.get("topic"):
                            topic = update["topic"]
                        if update.get("report"):
                            final_report = update["report"]

            if not interrupted:
                break
    except RuntimeError as exc:
        print(f"\n[Setup needed] {exc}")
        return

    if final_report:
        print("\n" + "=" * 60)
        print(final_report)
        print("=" * 60)
        saved = save_report(topic, final_report)
        print(f"\nSaved report to: {saved}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--diagram":
        print(build_graph().get_graph().draw_mermaid())
    elif len(sys.argv) > 1:
        run(" ".join(sys.argv[1:]))
    else:
        prompt = input("What would you like to research or ask? ").strip()
        if prompt:
            run(prompt)
