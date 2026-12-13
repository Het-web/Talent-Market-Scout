# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief covering demand, pay, skills, and hiring outlook.

**Salary and vacancy data: The Adzuna API (https://www.adzuna.co.uk). No scraping.**

---
## Live Demo

**Live Link:** [Access Here](https://talent-market-scout-nyvirbs2yf9mgrhi8krf8p.streamlit.app/)

For access credentials email: hetbpms@gmail.com


---
## Sample Output

- **Clear request (no pause):** [`samples/data_analyst_bangalore/brief.md`](samples/data_analyst_bangalore/brief.md) — "Data Analyst" in "Bangalore"
- **Ambiguous request (1 clarifying question):** [`samples/engineer_texas/brief.md`](samples/engineer_texas/brief.md) — "Engineer" in "Texas" → asks for discipline and city/state

---

## Setup

**Requirements:** Python 3.12+ (Windows tested)

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
copy .env.example .env        # Windows
# cp .env.example .env        # Linux/macOS
```

### Keys needed in `.env`

| Key | Source |
|-----|--------|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | https://developer.adzuna.com |
| `GROQ_API_KEY` | https://console.groq.com |
| `NEBIUS_API_KEY` | https://studio.nebius.com |

### Verify

```bash
python -m src.config
# Must print: "Missing keys: none"

python -m src.llm
# Smoke-tests every model in LLM_CHAIN
```

---

## Run

```bash
# Clear request — runs straight through
python -m src.main "Data Analyst" "Bangalore"

# Ambiguous request — pauses for clarification
python -m src.main "Engineer" "Texas"
# Type answer when prompted, e.g.: software, whole state

# Any request — pause to approve the search plan (adds second pause)
python -m src.main "Data Analyst" "Bangalore" --confirm
# Type "yes" to run the shown plan, or describe a change like "senior only, last 14 days"
```

### Options

| Flag | Description |
|------|-------------|
| `--seniority` | e.g. "senior" |
| `--remote` | "remote" or "on-site" |
| `--currency` | e.g. "USD", "INR" |
| `--out DIR` | Output directory (default: `samples/<slug>/`) |
| `--confirm` | Pause to approve the search plan before fetching |

### Outputs

Each run writes three files to the output directory:
- `brief.json` — full structured brief (Pydantic model)
- `brief.md` — human-readable markdown
- `questions.json` — clarification questions and answers

### Tests

```bash
PYTHONPATH=. python -m pytest -q
# 71 tests, all offline (fake Adzuna + fake LLM)
```

---

## Web UI

```bash
streamlit run app.py   # opens http://localhost:8501
```

Two modes (switchable via radio button):

- **Form mode** — enter role, location, optional details; runs the graph once.
- **Chat mode** — type naturally (e.g. "I'm hiring data analysts in Delhi"). The agent asks clarifying questions, shows the search plan for your confirmation, then builds the brief.

Both modes display a pipeline stepper (green = done, amber = waiting, strikethrough = skipped), KPI cards, salary band track bar, skill/employer bar charts, and a run-notes expander. If the request is ambiguous, the app shows the clarifying questions and resumes the same LangGraph thread when you answer. The graph is cached per server process so its `MemorySaver` survives Streamlit reruns.

**Known limitation (UI):** a server restart loses paused runs (in-memory checkpointer).

**Live demo:** `<URL>` (password shared with reviewers). Hosted on Streamlit Community Cloud with `APP_ENV=deployed` (200 Adzuna calls per run cap). The app sleeps when idle and its in-memory checkpointer resets on restart.

---

## Architecture

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	check_clarity(check_clarity)
	clarify(clarify)
	plan_search(plan_search)
	confirm_plan(confirm_plan)
	fetch_postings(fetch_postings)
	extract_postings(extract_postings)
	broaden(broaden)
	analyse(analyse)
	write_brief(write_brief)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse --> write_brief;
	broaden --> fetch_postings;
	check_clarity -.-> clarify;
	check_clarity -.-> plan_search;
	clarify --> check_clarity;
	confirm_plan -.-> fetch_postings;
	confirm_plan -.-> plan_search;
	extract_postings -.-> analyse;
	extract_postings -.-> broaden;
	fetch_postings --> extract_postings;
	intake --> check_clarity;
	plan_search -.-> confirm_plan;
	plan_search -.-> fetch_postings;
	write_brief --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### Nodes

| Node | Purpose |
|------|---------|
| `intake` | Normalise request, initialise state |
| `check_clarity` | LLM checks if role+location are specific enough |
| `clarify` | `interrupt()` for human answers; resumes via `Command(resume=...)` |
| `plan_search` | LLM proposes titles/location/dates; Python enforces coverage |
| `confirm_plan` | Optional second pause: `interrupt()` to approve the plan |
| `fetch_postings` | Model-driven tool calls + Python budget/coverage guards |
| `extract_postings` | Batched LLM labels (relevance, skills, pay period) |
| `broaden` | Fixed 2-step ladder: widen titles → widen location |
| `analyse` | Pure Python: counts, quartiles, skill shares, demand |
| `write_brief` | Python computes every number; LLM only phrases sentences |

### Routing Decisions

1. **Clarity check** (`check_clarity`): `is_clear=True` → `plan_search`; `is_clear=False` → `clarify` (loops back to `check_clarity`, max 2 rounds, then records assumption)
2. **Plan approval** (`plan_search`): if `--confirm` flag used and not yet approved → `confirm_plan`; else → `fetch_postings`
3. **Confirm response** (`confirm_plan`): `plan_approved=True` → `fetch_postings`; `plan_approved=False` → `plan_search` (edit the plan)
4. **Enough relevant postings?** (`extract_postings`): `relevant_count ≥ TARGET_POSTINGS` → `analyse`; else → `broaden` (runs before the "enough?" decision so broadening targets *relevant* postings, not raw fetch count)

### Deliberate Differences from Reference Flow

- `clarify` loops back to `check_clarity` (not to `plan_search`): vague answers are asked once more (max 2 rounds), then an assumption is recorded and the run proceeds.
- `extract_postings` sits **before** the "enough?" decision: the spec broadens on too few *relevant* postings, so labelling must happen first.
- Optional second pause at `confirm_plan` (enabled by `--confirm` flag or chat mode): user approves or edits the search plan before any API calls are made.

---

## How Numbers Stay Honest

- **Python computes everything:** every count, median, percentile, skill share, confidence tag, and hiring outlook.
- **LLM only labels** postings (relevance, skills, pay period) and writes prose sentences.
- **Number guard:** any LLM sentence containing a number not present in the computed facts is replaced by the deterministic fact text. The brief never invents numbers.

---

## Configuration Table

| Variable | Default | Meaning |
|----------|---------|---------|
| `APP_ENV` | `dev` | `dev` or `deployed` — picks API call cap |
| `MAX_API_CALLS_DEV` | `100` | Adzuna call budget in dev |
| `MAX_API_CALLS_DEPLOYED` | `200` | Adzuna call budget in deployed |
| `TARGET_POSTINGS` | `250` | Target postings to fetch (kept >200 for batched analysis) |
| `REQUEST_TIMEOUT_S` | `15` | Seconds before HTTP request times out |
| `BATCH_SIZE` | `25` | Postings per LLM extraction call |
| `MAX_EXTRACT_BATCHES` | `0` | Max LLM extraction batches per run (0 = no limit) |
| `LLM_CHAIN` | `groq:openai/gpt-oss-120b,nebius:zai-org/GLM-5.3-Flash,nebius:openai/gpt-oss-120b` | Ordered fallback chain (provider:model-id) |
| `NEBIUS_BASE_URL` | `https://api.tokenfactory.nebius.com/v1/` | Nebius OpenAI-compatible endpoint |
| `GROQ_API_KEY` | *(required)* | Groq API key |
| `NEBIUS_API_KEY` | *(required if nebius in chain)* | Nebius API key |
| `ADZUNA_APP_ID` | *(required)* | Adzuna app ID |
| `ADZUNA_APP_KEY` | *(required)* | Adzuna app key |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Fallback single model if `LLM_CHAIN` unset |

---

## Confidence Thresholds

| Level | Condition |
|-------|-----------|
| **High** | 30+ postings **and** consistent evidence |
| **Medium** | 10–29 postings **or** mixed evidence |
| **Low** | Under 10 postings |

**Mixed evidence** means one or more of:
- Adjacent roles are included in the analysed set
- Pay middle-50% range is wider than half the median
- Top skill appears in under 25% of skill-bearing postings

---

## Known Limitations

- Adzuna returns short description snippets, so skill counts are low and partial.
- Postings analysed are Adzuna's top-ranked results, not a random sample of the market.
- Postings measure employer demand, not candidate supply; the outlook is a demand-side rule.
- Pay uses employer-disclosed salaries only; in the US most salaries are Adzuna estimates and are excluded. Unstated pay periods are inferred from magnitude.
- Currency conversion is implemented but no exchange rates are shipped, so pay stays in the local currency unless you add dated rates to `FX_PER_USD`.
- MemorySaver keeps checkpoints in memory: a paused run can only resume in the same process. A server restart loses paused runs.
- Groq's free tier (8,000 tokens/min) rate-limits extraction; the fallback chain moves calls to Nebius. Results vary slightly between runs (live data, LLM planning).
- The number guard checks digits only; numbers written as words or misleading wording are not caught.
- Cost: about `<FILL_IN>` USD of Nebius credit per full run (user will fill this in).
- Adzuna's free API permits personal and academic research; commercial use requires a licence from Adzuna. This project is a technical assessment.
- Adzuna returns only a snippet of each job description (per its API docs), so skill counts are partial.
- API limits are set per Adzuna account; `MAX_API_CALLS` is this project's own safety cap.

---

## Project Structure

```
.
├── README.md
├── writeup.md
├── requirements.txt
├── .env.example
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── state.py
│   ├── schemas.py
│   ├── tools.py
│   ├── analysis.py
│   ├── llm.py
│   ├── report.py
│   ├── nodes.py
│   ├── graph.py
│   └── main.py
├── tests/
│   ├── conftest.py
│   ├── test_analysis.py
│   ├── test_brief.py
│   ├── test_broaden.py
│   ├── test_edge_cases.py
│   ├── test_extract.py
│   ├── test_fetch.py
│   ├── test_graph.py
│   ├── test_llm.py
│   ├── test_nodes.py
│   ├── test_outage.py
│   └── test_tools.py
├── scripts/
│   └── diag_llm.py
├── samples/
│   ├── .gitkeep
│   ├── data_analyst_bangalore/
│   │   ├── brief.json
│   │   ├── brief.md
│   │   └── questions.json
│   └── engineer_texas/
│       ├── brief.json
│       ├── brief.md
│       └── questions.json
└── tmp/
    └── llm_errors.log
```
