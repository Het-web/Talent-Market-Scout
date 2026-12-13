"""CLI. Handles the clarifying pause and saves the brief.
python -m src.main "Data Analyst" "Bangalore" [--seniority S] [--remote R]
                   [--currency C] [--out DIR] [--confirm]
"""
import argparse
import json
import os
import re
import sys
import uuid

from langgraph.types import Command

from src.graph import build_graph
from src.report import render_markdown


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # Windows console safety
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("role")
    ap.add_argument("location")
    ap.add_argument("--seniority")
    ap.add_argument("--remote")
    ap.add_argument("--currency")
    ap.add_argument("--out", help="output folder (default out/<role>_<location>)")
    ap.add_argument("--confirm", action="store_true",
                    help="pause to approve the search plan before fetching")
    args = ap.parse_args()

    req = {"role": args.role, "location": args.location, "seniority": args.seniority,
           "remote": args.remote, "currency": args.currency}
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}   # one thread per run
    result = graph.invoke({"request": req, "require_plan_approval": args.confirm}, cfg)
    while graph.get_state(cfg).next:            # paused at interrupt()
        val = graph.get_state(cfg).tasks[0].interrupts[0].value
        if val.get("kind") == "confirm":
            p = val["plan"]
            print(f"\nPlanned search: titles={p['titles']}, location='{p['location']}', "
                  f"country={p['country']}, last {p['date_range']} days")
            reply = input("Run this search? (yes / describe a change): ")
        else:
            print("\nThe agent needs more detail:")
            for i, q in enumerate(val["questions"], 1):
                print(f"  {i}. {q}")
            reply = input("Your answer: ")
        result = graph.invoke(Command(resume=reply), cfg)

    brief = result["brief"]
    out = args.out or os.path.join("out", slug(f"{args.role} {args.location}"))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "brief.json"), "w", encoding="utf-8") as f:
        json.dump(brief, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "brief.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(brief))
    with open(os.path.join(out, "questions.json"), "w", encoding="utf-8") as f:
        json.dump({"questions": result.get("questions", []),
                   "answers": result.get("answers", [])}, f, ensure_ascii=False, indent=2)
    print("\n" + render_markdown(brief))
    print(f"Saved brief.json, brief.md and questions.json to {out}")


if __name__ == "__main__":
    main()