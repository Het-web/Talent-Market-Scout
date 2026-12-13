# Talent Market Scout Agent — One-Page Write-Up

## Architecture

**Graph + Typed State.** The agent is a `StateGraph` with `MemorySaver` checkpointing. State fields:
- `request` — role, location, seniority, remote, currency, country
- `questions`, `answers`, `clarify_rounds`, `pending_questions` — clarification loop
- `plan` — titles, location, country, date_range, target_count
- `postings` — raw Adzuna postings (deduped)
- `search_log` — per-query metadata (fetched, new_unique, errors)
- `api_calls`, `llm_batches`, `retries` — budget counters
- `analysis` — pure-Python computed facts (pay, demand, skills, coverage)
- `brief` — final Pydantic `Brief` model
- `run_notes` — append-only log (reducer) with assumptions, model usage, provenance

**Why this design:** Routing decisions are plain Python functions over state, so they are deterministic and unit-tested. The LLM *proposes* (search plan, tool calls, broader titles, labels, prose); Python *enforces* (country support, date range 7–60, API budget, coverage of the plan, relevance threshold).

---

## Human-in-the-Loop

Two pause points:

1. **Clarity pause** (`check_clarity` → `clarify`): LLM produces a structured `ClarityCheck` with 1–3 specific questions. `clarify` calls `interrupt()`; `MemorySaver` checkpoints by `thread_id`; resume with `Command(resume=...)` re-runs `clarify` from the top. Vague answers ("any", "not sure") are asked once more (max 2 rounds), then an assumption is recorded and the run proceeds.

2. **Plan-approval pause** (`plan_search` → `confirm_plan`): Enabled by `--confirm` flag (CLI) or default in chat mode. The agent shows the full search plan (titles, location, date range, seniority, work mode, currency). User replies "yes" to proceed or describes changes (e.g. "senior only, last 14 days"). The graph routes back to `plan_search` on edits, forward to `fetch_postings` on approval.

The web UI resumes the same `thread_id` with `Command(resume=...)`, exactly like the CLI.

---

## Failure Modes (from Real Runs)

1. **Under-fetch via narrow tool call.** The model called `adzuna_search` once with "Software Engineer I" and got 23 postings. Fixed by Python guaranteeing coverage of the full plan and sizing `pages` to meet the target.

2. **Groq rate limits looked like hangs.** Free tier (8k tokens/min) exhausted mid-run. Fixed with an ordered fallback chain (Groq → Nebius) and **no client-side retries** — the chain moves to the next model immediately on 429.

3. **Brief prose failed on every model.** Groq rate-limited at the *end* of a long run (extraction + brief). Fixed by treating the brief as a **critical call**: ignores cooldown, waits once (20 s), retries the full chain, and switches to `json_schema` on repair.

4. **Wording errors the number guard can't catch.** The LLM wrote "broader postings" (implying a different pool) and implied candidate supply from demand counts. Fixed with prompt rules, but wording errors remain possible — the guard only checks digits.

5. **Role types extracted as skills.** "full-stack", "back-end" sometimes appear in the skills list because they appear in snippets.

6. **Thin skills evidence.** Adzuna snippets are short (≤500 chars); many postings yield zero skills.

---

## What's Next

- `Send` API for parallel extraction batches.
- Persistent checkpointer + LangGraph Store for currency preference.
- Dated FX rates for real currency conversion.
- Full-description sources (partner APIs or scraping) for richer skills.
- Hiring outlook that incorporates supply-side data.