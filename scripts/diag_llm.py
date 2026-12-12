"""Replay the brief-writing call on EACH model separately, no retries, no fallback,
printing raw output and full errors. Rebuilds the input from a saved brief.json,
so there are no Adzuna calls. Usage:
python -m scripts.diag_llm out/practice_da_blr/brief.json
"""
import json
import sys
import time

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm import get_chain
from src.nodes import BRIEF_SYSTEM
from src.schemas import BriefProse


def context_from_brief(b):
    # The failed run used template text = fact + ".", so this recovers the facts exactly.
    facts = [{"id": i["id"], "fact": i["text"].rstrip("."), "postings": i["postings"],
              "confidence": i["confidence"]} for i in b["insights"]]
    return {"role": b["role"], "location": b["location"], "facts": facts,
            "hiring_outlook": b["hiring_outlook"]}


def attempt(llm, method, msgs):
    t0 = time.monotonic()
    try:
        r = llm.with_structured_output(BriefProse, method=method,
                                       include_raw=True).invoke(msgs)
    except Exception as exc:
        print(f"    EXCEPTION {type(exc).__name__} status={getattr(exc, 'status_code', None)}")
        print("    " + str(exc)[:1500])
        return
    raw = r["raw"]
    meta = getattr(raw, "response_metadata", {}) or {}
    print(f"    parsed: {'YES' if r['parsed'] else 'NO'}  ({time.monotonic() - t0:.1f}s)")
    if r.get("parsing_error"):
        print("    parsing_error:", str(r["parsing_error"])[:1500])
    print("    finish_reason:", meta.get("finish_reason"))
    print("    usage:", getattr(raw, "usage_metadata", None))
    print("    tool_calls:", json.dumps(getattr(raw, "tool_calls", None),
                                        ensure_ascii=False)[:1500])
    print("    content:", repr(str(getattr(raw, "content", "")))[:800])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(sys.argv[1], encoding="utf-8") as f:
        ctx = context_from_brief(json.load(f))
    msgs = [SystemMessage(BRIEF_SYSTEM), HumanMessage(json.dumps(ctx, ensure_ascii=False))]
    print(f"Facts: {len(ctx['facts'])}, prompt chars: {len(msgs[1].content)}\n")
    for label, llm in get_chain():
        for method in ("function_calling", "json_schema"):
            print(f"== {label} | method={method}")
            attempt(llm, method, msgs)
            print()


if __name__ == "__main__":
    main()