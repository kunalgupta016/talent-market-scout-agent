"""Interactive CLI runner for the Talent Market Scout Agent."""

import argparse
import json
import uuid
from pathlib import Path

from langgraph.types import Command

from src.graph import build_graph


def run_cli(raw_request: str, save_prefix: str | None = None) -> None:
    """Execute the LangGraph agent in the terminal, handling HITL interrupts."""
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n[Scout] Starting run (thread_id={thread_id}) for: {raw_request!r}\n")
    result = graph.invoke({"raw_request": raw_request}, config=config)

    questions_asked: list[str] = []
    answers_given: list[str] = []

    # Check if the graph paused at Step 2 interrupt()
    while "__interrupt__" in result and result["__interrupt__"]:
        intr = result["__interrupt__"][0]
        payload = intr.value if hasattr(intr, "value") else intr
        questions = payload.get("questions", [])
        reason = payload.get("reason", "")

        print(f"[Scout] Clarification needed: {reason}")
        questions_asked.extend(questions)
        current_answers: list[str] = []
        for idx, q in enumerate(questions, start=1):
            ans = input(f"  Q{idx}: {q}\n  Your answer: ").strip()
            current_answers.append(ans or "No preference")
        answers_given.extend(current_answers)

        print("\n[Scout] Resuming graph with your answers...\n")
        result = graph.invoke(Command(resume=current_answers), config=config)

    brief = result.get("market_brief")
    md_brief = result.get("markdown_brief", "")

    print("=" * 70)
    print(md_brief)
    print("=" * 70)

    if save_prefix and brief is not None:
        out_dir = Path("samples") / save_prefix
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "brief.json").write_text(
            json.dumps(brief.model_dump(), indent=2), encoding="utf-8"
        )
        (out_dir / "brief.md").write_text(md_brief, encoding="utf-8")
        (out_dir / "qa.json").write_text(
            json.dumps(
                {"questions_asked": questions_asked, "answers_given": answers_given},
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n[Scout] Saved sample outputs to {out_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Talent Market Scout Agent.")
    parser.add_argument(
        "request",
        nargs="?",
        help="Hiring request, e.g. 'Data Analyst, Bangalore' or 'Engineer, Texas'",
    )
    parser.add_argument(
        "--save-sample",
        default=None,
        help="Optional folder name under samples/ to save JSON, Markdown, and Q&A.",
    )
    args = parser.parse_args()

    raw_request = args.request or input("Enter hiring request (role, location, details): ").strip()
    if not raw_request:
        print("Error: hiring request cannot be empty.")
        return

    run_cli(raw_request, save_prefix=args.save_sample)


if __name__ == "__main__":
    main()
