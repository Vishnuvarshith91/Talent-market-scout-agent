"""Interactive CLI runner and sample-output exporter for Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.graph.builder import build_graph


def run_interactive(
    query: str,
    save_sample: str | None = None,
    auto_approve: bool = False,
    date_days: int = 30,
    target_postings: int = 50,
) -> dict:
    graph = build_graph(checkpointer=MemorySaver())
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke(
        {
            "thread_id": thread_id,
            "raw_input": query,
            "requested_date_days": date_days,
            "requested_target_postings": target_postings,
        },
        config=config,
    )

    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        if payload.get("type") == "clarification":
            print("\nClarification Questions:")
            answers = []
            for idx, q in enumerate(payload.get("questions", []), start=1):
                print(f"  {idx}. {q}")
                answers.append(input("  Your answer: ").strip())
            result = graph.invoke(Command(resume=answers), config=config)
        elif payload.get("type") == "plan_approval":
            plan = payload.get("search_plan", {})
            print("\nProposed Search Plan:")
            print(json.dumps(plan, indent=2))
            if auto_approve:
                result = graph.invoke(Command(resume={"approved": True}), config=config)
            else:
                ans = input("Approve plan? [y]es / [e]dit / [n]o (abort): ").strip().lower()
                if ans == "n":
                    result = graph.invoke(Command(resume={"approved": False, "abort": True}), config=config)
                elif ans == "e":
                    titles = input(f"  Title variants ({', '.join(plan.get('title_variants', []))}): ").strip()
                    loc = input(f"  Location ({plan.get('location', '')}): ").strip()
                    country = input(f"  Country ({plan.get('country', 'us')}): ").strip()
                    days_raw = input(f"  Lookback days ({plan.get('date_days', 30)}): ").strip()
                    target_raw = input(f"  Target postings ({plan.get('target_postings', 50)}): ").strip()
                    edited = {
                        "title_variants": [t.strip() for t in titles.split(",") if t.strip()] if titles else plan.get("title_variants", []),
                        "location": loc or plan.get("location", ""),
                        "country": (country or plan.get("country", "us")).lower(),
                        "date_days": int(days_raw) if days_raw.isdigit() else plan.get("date_days", 30),
                        "target_postings": int(target_raw) if target_raw.isdigit() else plan.get("target_postings", 50),
                    }
                    result = graph.invoke(Command(resume={"approved": True, "search_plan": edited}), config=config)
                else:
                    result = graph.invoke(Command(resume={"approved": True}), config=config)
        else:
            break

    markdown = result.get("report_markdown", "")
    final_report = result.get("final_report", {})
    print("\n" + markdown)

    if save_sample:
        out_dir = Path("samples") / save_sample
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "brief.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
        (out_dir / "brief.md").write_text(markdown, encoding="utf-8")
        qa = {
            "query": query,
            "questions": (final_report.get("run_notes") or {}).get("clarification_questions", []),
            "answers": (final_report.get("run_notes") or {}).get("clarification_answers", []),
        }
        (out_dir / "clarification_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
        print(f"Saved sample outputs to {out_dir}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Talent Market Scout Agent from CLI.")
    parser.add_argument("--query", required=True, help="Hiring request text")
    parser.add_argument("--save-sample", default=None, help="Optional folder name under samples/")
    parser.add_argument("--auto-approve", action="store_true", help="Auto-approve proposed search plan")
    parser.add_argument("--days", type=int, default=30, help="Lookback window in days")
    parser.add_argument("--target", type=int, default=50, help="Target postings count")
    args = parser.parse_args()
    run_interactive(
        args.query,
        save_sample=args.save_sample,
        auto_approve=args.auto_approve,
        date_days=args.days,
        target_postings=args.target,
    )
