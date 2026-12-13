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
CRITICAL_WAIT_S = 20          # critical calls: one wait, then one more pass over the chain
_sleep = time.sleep           # patched in tests
_broken: set[str] = set()     # bad key / unknown model: never retried this run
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


def run_with_fallback(make_runner, messages, what, critical=False):
    """make_runner(chat_model, attempt) -> runnable. Returns (output, label) or (None, None).
    Normal calls skip cooled-down models (fast, never blocks). Critical calls (the brief:
    one per run, user-facing) ignore cooldowns and, if every model fails, wait
    CRITICAL_WAIT_S and try the chain once more."""
    chain = get_chain()
    problems = []
    for p in range(2 if critical else 1):
        if p:
            print(f"[llm] {what}: every model failed; waiting {CRITICAL_WAIT_S}s for one "
                  "more pass", file=sys.stderr)
            _sleep(CRITICAL_WAIT_S)
        now = time.monotonic()
        usable = [c for c in chain if c[0] not in _broken]
        candidates = usable if critical else (
            [c for c in usable if _cooldown_until.get(c[0], 0) <= now] or usable)
        skipped = [c[0] for c in chain if c not in candidates]
        if skipped:
            print(f"[llm] {what}: skipping model(s) {skipped}", file=sys.stderr)
        for label, llm in candidates:
            msgs = list(messages)
            for attempt in (1, 2):
                try:
                    out = make_runner(llm, attempt).invoke(msgs)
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
                        _broken.add(label)
                        break
                    if attempt == 1:   # one repair attempt on the same model
                        msgs = list(messages) + [HumanMessage(
                            f"Your previous answer was invalid: {str(exc)[:500]}\n"
                            "Reply again, following the schema exactly.")]
    print(f"[llm] {what} failed on every model: {problems[-3:]}", file=sys.stderr)
    return None, None


def structured_call(schema, messages, critical=False):
    """Pydantic object, or None if every model failed. Attempt 1 uses function calling;
    the repair attempt uses json_schema, since providers fail the two in different ways."""
    out, _ = run_with_fallback(
        lambda llm, attempt: llm.with_structured_output(
            schema, method="function_calling" if attempt == 1 else "json_schema"),
        messages, schema.__name__, critical)
    return out


def tool_call(tool_list, messages):
    """AIMessage (may contain no tool_calls), or None if every model failed."""
    out, _ = run_with_fallback(lambda llm, attempt: llm.bind_tools(tool_list),
                               messages, "tool call")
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