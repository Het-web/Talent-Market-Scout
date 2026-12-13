"""Typed graph state. Every node reads this and returns a partial update."""
import operator
from typing import Annotated, Optional, TypedDict


class Request(TypedDict):
    role: str
    location: str
    seniority: Optional[str]   # e.g. "senior"; None = not specified
    remote: Optional[str]      # "remote" / "onsite" / "hybrid"; None = any
    currency: Optional[str]    # e.g. "INR"; None = use the country's default
    country: Optional[str]     # Adzuna country code, e.g. "in"; set by check_clarity
    days: Optional[int]        # time window the user asked for; None = planner default


class Plan(TypedDict):
    titles: list[str]          # title variants to search
    location: str              # Adzuna "where"; "" = whole country
    country: str               # Adzuna country code, e.g. "in"
    date_range: int            # max_days_old
    target_count: int          # postings we aim for


class Analysis(TypedDict):
    basis: str                 # "exact" or "exact+adjacent": which postings were analysed
    coverage: dict             # how postings were labelled (LLM vs rule) + top unclassified titles
    demand: dict
    pay: dict
    skills: dict


class AgentState(TypedDict, total=False):
    request: Request
    is_clear: bool             # set by check_clarity; drives routing decision 1
    questions: list[str]       # all clarifying questions asked (for run notes)
    answers: list[str]         # all answers given, same order
    clarify_rounds: int        # how many times we paused; capped at 2
    pending_questions: list[str]  # questions check_clarity wants asked next
    plan: Plan
    postings: list[dict]       # deduped, normalized; after extract_postings each also has
                               # relevance, skills, pay_period, labelled_by ("llm"/"rule")
    api_calls: int             # Adzuna HTTP calls used this run (cap in config)
    llm_batches: int           # extraction LLM batches used this run (cap: MAX_EXTRACT_BATCHES)
    search_log: list[dict]     # one entry per executed tool call (query, pages, counts, errors)
    retries: int               # broaden attempts used; max 2 (decision 2)
    analysis: Analysis
    brief: dict
    require_plan_approval: bool  # True in chat mode / --confirm: pause to approve the plan
    plan_approved: bool          # set by confirm_plan
    plan_edits: int              # plan changes requested at the confirmation (max 2)
    # Reducer: nodes return {"run_notes": ["..."]} and LangGraph APPENDS,
    # so no node can accidentally erase another node's notes.
    run_notes: Annotated[list[str], operator.add]