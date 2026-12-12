"""CLI. Handles the clarifying pause and saves the brief.
python -m src.main "Data Analyst" "Bangalore" [--seniority S] [--remote R]
                   [--currency C] [--out DIR]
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
    args = ap.parse_args()

    req = {"role": args.role, "location": args.location, "seniority": args.seniority,
           "remote": args.remote, "currency": args.currency}
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}   # one thread per run
    result = graph.invoke({"request": req}, cfg)
    while graph.get_state(cfg).next:            # paused at interrupt()
        qs = graph.get_state(cfg).tasks[0].interrupts[0].value["questions"]
        print("\nThe agent needs more detail:")
        for i, q in enumerate(qs, 1):
            print(f"  {i}. {q}")
        result = graph.invoke(Command(resume=input("Your answer: ")), cfg)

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