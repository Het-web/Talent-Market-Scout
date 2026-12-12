"""LLM access with an ordered fallback chain (LLM_CHAIN in .env).

- Rate limit (429), timeout, connection or 5xx error: move to the next model at once
  and skip this one for COOLDOWN_S, so later batches don't keep hitting it.
- Bad key / unknown model (401/403/404): skip that model for the rest of the run.
- Anything else (invalid structured output, malformed tool call): retry ONCE on the
  same model with the error shown, then move on.
Client-side retries are off (max_retries=0): waiting on a rate-limited model is what
made runs look stuck. Returns None only if every model fails; callers handle None.
"""
import os
import sys
import time
from collections import Counter
from datetime import datetime
from functools import lru_cache

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from src import config

COOLDOWN_S = 60
BROKEN_S = 3600
_cooldown_until: dict[str, float] = {}   # model label -> monotonic time usable again
USAGE: Counter = Counter()               # successful calls per model (for run notes)
ERROR_LOG = "tmp/llm_errors.log"         # full text of every failed attempt; None disables


def _log_error(what, label, attempt, kind, exc):
    """Append the FULL error (stderr summaries are truncated) for diagnosis."""
    if not ERROR_LOG:
        return
    os.makedirs(os.path.dirname(ERROR_LOG), exist_ok=True)
    with open(ERROR_LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} | {what} | {label} | "
                f"attempt {attempt} | {kind} | {type(exc).__name__} | "
                f"status={_status(exc)}\n{str(exc)[:3000]}\n---\n")


@lru_cache(maxsize=1)
def get_chain():
    """[(label, chat_model)] in LLM_CHAIN order, skipping unknown providers/missing keys."""
    chain = []
    for entry in config.LLM_CHAIN:
        provider, _, model = entry.partition(":")
        if provider == "groq" and not config._unset(config.GROQ_API_KEY):
            llm = ChatGroq(model=model, api_key=config.GROQ_API_KEY, temperature=0,
                           timeout=60, max_retries=0)
        elif provider == "nebius" and not config._unset(config.NEBIUS_API_KEY):
            llm = ChatOpenAI(model=model, api_key=config.NEBIUS_API_KEY,
                             base_url=config.NEBIUS_BASE_URL, temperature=0,
                             timeout=60, max_retries=0)
        else:
            print(f"[llm] skipping '{entry}': unknown provider or missing key",
                  file=sys.stderr)
            continue
        chain.append((entry, llm))
    if not chain:
        raise RuntimeError("No usable model in LLM_CHAIN; check .env")
    return chain


def _status(exc):
    s = getattr(exc, "status_code", None)
    if s is None:
        s = getattr(getattr(exc, "response", None), "status_code", None)
    return s if isinstance(s, int) else None


def _kind(exc) -> str:
    """busy = try another model now; broken = this model is unusable; else bad_output."""
    s, name = _status(exc), type(exc).__name__.lower()
    if s == 429 or (s is not None and s >= 500) or "timeout" in name or "connection" in name:
        return "busy"
    if s in (401, 403, 404):
        return "broken"
    return "bad_output"


def run_with_fallback(make_runner, messages, what):
    """make_runner(chat_model) -> runnable. Returns (output, label) or (None, None)."""
    chain = get_chain()
    now = time.monotonic()
    candidates = [c for c in chain if _cooldown_until.get(c[0], 0) <= now] or chain
    skipped = [c[0] for c in chain if c not in candidates]
    if skipped:
        print(f"[llm] {what}: skipping cooled-down model(s) {skipped}", file=sys.stderr)
    problems = []
    for label, llm in candidates:
        msgs = list(messages)
        for attempt in (1, 2):
            try:
                out = make_runner(llm).invoke(msgs)
                if out is None:
                    raise ValueError("model returned no structured output")
                USAGE[label] += 1
                return out, label
            except Exception as exc:
                kind = _kind(exc)
                _log_error(what, label, attempt, kind, exc)
                problems.append(f"{label}: {kind} ({str(exc)[:120]})")
                if kind == "busy":
                    _cooldown_until[label] = time.monotonic() + COOLDOWN_S
                    break
                if kind == "broken":
                    _cooldown_until[label] = time.monotonic() + BROKEN_S
                    break
                if attempt == 1:   # one repair attempt on the same model
                    msgs = list(messages) + [HumanMessage(
                        f"Your previous answer was invalid: {str(exc)[:500]}\n"
                        "Reply again, following the schema exactly.")]
    print(f"[llm] {what} failed on every model: {problems[-3:]}", file=sys.stderr)
    return None, None


def structured_call(schema, messages):
    """Pydantic object, or None if every model failed."""
    out, _ = run_with_fallback(
        lambda llm: llm.with_structured_output(schema, method="function_calling"),
        messages, schema.__name__)
    return out


def tool_call(tool_list, messages):
    """AIMessage (may contain no tool_calls), or None if every model failed."""
    out, _ = run_with_fallback(lambda llm: llm.bind_tools(tool_list), messages, "tool call")
    return out


if __name__ == "__main__":
    # python -m src.llm --list : Nebius model ids on your account
    # python -m src.llm        : smoke-test every model in LLM_CHAIN (2 tiny calls each)
    import requests
    from pydantic import BaseModel

    from src.tools import adzuna_search

    if "--list" in sys.argv:
        r = requests.get(config.NEBIUS_BASE_URL.rstrip("/") + "/models", timeout=30,
                         headers={"Authorization": f"Bearer {config.NEBIUS_API_KEY}"})
        r.raise_for_status()
        for mid in sorted(m["id"] for m in r.json().get("data", [])):
            print(mid)
        sys.exit(0)

    class Ping(BaseModel):
        city: str
        country_code: str

    for label, llm in get_chain():
        t0 = time.monotonic()
        try:
            s = llm.with_structured_output(Ping, method="function_calling").invoke(
                "Bangalore: give the city and its two-letter ISO country code.")
            tc = llm.bind_tools([adzuna_search]).invoke(
                "Find data analyst jobs in Bangalore, India.")
            ok = s is not None and bool(tc.tool_calls)
            print(f"{label}: {'OK' if ok else 'WEAK'} structured={s} "
                  f"tool_calls={len(tc.tool_calls)} ({time.monotonic() - t0:.1f}s)")
        except Exception as exc:
            print(f"{label}: FAIL {type(exc).__name__}: {str(exc)[:150]}")