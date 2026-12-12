"""Graph nodes. Each takes the state and returns ONLY the keys it changes.
Step 4: intake, check_clarity, clarify are real. Later nodes are still stubs."""
import json
import sys
from functools import lru_cache

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.types import interrupt

from src import config
from src.schemas import ClarityCheck
from src.tools import SUPPORTED_COUNTRIES

MAX_CLARIFY_ROUNDS = 2
FALLBACK_Q = "Could you restate the job role and the city/region and country to search?"
COUNTRY_Q = ("Adzuna only covers these countries: "
             + ", ".join(sorted(c.upper() for c in SUPPORTED_COUNTRIES))
             + ". Which country (and city or region) should I search?")

CLARITY_SYSTEM = f"""You check whether a hiring request is specific enough to search a jobs API.
Supported Adzuna country codes: {", ".join(sorted(SUPPORTED_COUNTRIES))}.

CLEAR when:
- the role is a specific job family a recruiter would search for
  (e.g. "Data Analyst", "Civil Engineer", "Registered Nurse"), and
- the location maps to exactly one supported country.

UNCLEAR when:
- the role is a broad family covering very different labour markets
  (e.g. "Engineer" could be software, civil or mechanical; "Consultant"; "Manager"), or
- the location could be in more than one country, or is outside the supported countries.

Rules:
- A state or region (e.g. "Texas") is acceptable: search the whole region and record
  that as an assumption. Only ask whether they mean a specific city if you are already
  asking about something else.
- Seniority, remote/on-site and currency are OPTIONAL. Never ask only about them.
- If UNCLEAR, write 1-3 short, specific questions, each answerable in a few words.
  Offer options where possible.
- Use the previous questions and answers. If the answers resolve the issue, mark CLEAR.
  If an answer is vague ("any", "not sure"), ask once more with concrete options.
- refined_request: the request rewritten with everything known so far, e.g. role
  "Software Engineer" after the user answered "software". country = the supported
  two-letter code, or null. currency only if the user stated one.
- assumptions: anything you had to assume.
"""


# ---------- LLM helpers ----------

@lru_cache(maxsize=1)
def get_llm():
    """One shared client. temperature=0 keeps classification as repeatable as possible."""
    return ChatGroq(model=config.LLM_MODEL, api_key=config.GROQ_API_KEY,
                    temperature=0, timeout=60, max_retries=2)


def structured_call(schema, messages):
    """Ask the model for a Pydantic object. If it fails validation, errors, or
    returns no structured output, retry ONCE with the error shown to the model.
    Returns the object, or None if both attempts fail (callers must handle None)."""
    runner = get_llm().with_structured_output(schema)

    def _once(msgs):
        out = runner.invoke(msgs)
        if out is None:  # model replied without a tool call
            raise ValueError("model returned no structured output")
        return out

    try:
        return _once(messages)
    except Exception as exc:
        first_error = str(exc)[:500]
    retry = messages + [HumanMessage(
        f"Your previous answer was invalid: {first_error}\n"
        "Reply again, following the schema exactly.")]
    try:
        return _once(retry)
    except Exception as exc:
        print(f"[structured_call] {schema.__name__} failed twice: {str(exc)[:200]}",
              file=sys.stderr)
        return None


def assess_clarity(request, questions, answers):
    """One LLM call -> ClarityCheck or None. Tests replace this function."""
    human = (f"Hiring request:\n{json.dumps(request, ensure_ascii=False)}\n\n"
             f"Questions asked so far: {json.dumps(questions, ensure_ascii=False)}\n"
             f"User answers so far (one per round): {json.dumps(answers, ensure_ascii=False)}")
    return structured_call(ClarityCheck, [SystemMessage(CLARITY_SYSTEM), HumanMessage(human)])


def merge_request(old, refined):
    """The model's refined fields win, but null/empty never erases a known value."""
    new = dict(old)
    for key, value in refined.model_dump().items():
        if value not in (None, ""):
            new[key] = value
    return new


# ---------- Nodes ----------

def intake(state):
    req = {"country": None, **state["request"]}
    return {"request": req, "retries": 0, "api_calls": 0, "clarify_rounds": 0,
            "questions": [], "answers": [], "pending_questions": [], "postings": [],
            "run_notes": [f"Request: {req['role']}, {req['location']}"]}


def check_clarity(state):
    rounds = state.get("clarify_rounds", 0)
    result = assess_clarity(state["request"], state.get("questions", []),
                            state.get("answers", []))

    if result is None:  # LLM failed twice: fall back to safe deterministic behaviour
        if rounds == 0:
            return {"is_clear": False, "pending_questions": [FALLBACK_Q],
                    "run_notes": ["LLM clarity check failed; asked a generic question."]}
        return {"is_clear": True, "pending_questions": [], "run_notes": [
            "Assumption: LLM clarity check failed; proceeding with the request as given."]}

    req = merge_request(state["request"], result.refined_request)
    notes = [f"Assumption: {a}" for a in result.assumptions]
    is_clear, questions = result.is_clear, result.questions[:3]

    # Python guard: never trust the model on which countries Adzuna supports.
    if is_clear and req.get("country") not in SUPPORTED_COUNTRIES:
        is_clear, questions = False, [COUNTRY_Q]

    if is_clear:
        return {"request": req, "is_clear": True, "pending_questions": [],
                "run_notes": [f"Clarity: clear. {result.reason}"] + notes}
    if rounds >= MAX_CLARIFY_ROUNDS:
        # Asked twice and still unclear: don't loop forever, proceed and say so.
        return {"request": req, "is_clear": True, "pending_questions": [],
                "run_notes": notes + [f"Assumption: still unclear after {rounds} rounds "
                                      f"({result.reason}); proceeding with best interpretation."]}
    return {"request": req, "is_clear": False, "pending_questions": questions}


def clarify(state):
    questions = state.get("pending_questions") or [FALLBACK_Q]
    # Nothing above interrupt() has side effects: this node RE-RUNS from the top
    # on resume, and interrupt() then returns the resume value instead of pausing.
    answer = interrupt({"questions": questions})
    answer = "" if answer is None else str(answer).strip()
    return {"questions": state.get("questions", []) + questions,
            "answers": state.get("answers", []) + [answer],
            "clarify_rounds": state.get("clarify_rounds", 0) + 1,
            "pending_questions": []}


# ---------- Stubs (replaced in later steps) ----------

def plan_search(state):
    req = state["request"]
    return {"plan": {"titles": [req["role"]], "location": req["location"],
                     "country": req.get("country") or "in", "date_range": 30,
                     "target_count": 250}}


def fetch_postings(state):
    # STUB: adds 12 fake postings per call so the broaden loop is exercised.
    existing = state.get("postings", [])
    start = len(existing)
    new = [{"title": "Fake", "company": f"Co{i}", "location": "X"}
           for i in range(start, start + 12)]
    return {"postings": existing + new, "api_calls": state.get("api_calls", 0) + 1}


def broaden(state):
    n = state.get("retries", 0) + 1
    return {"retries": n, "run_notes": [f"Broadened search (retry {n}/2)."]}


def analyse(state):
    return {"analysis": {"demand": {"count": len(state["postings"])},
                         "pay": {}, "skills": {}}}


def write_brief(state):
    return {"brief": {"summary": f"STUB brief from {len(state['postings'])} postings."}}


if __name__ == "__main__":
    # Live check of the clarity classifier only (2 LLM calls).
    for role, loc in [("Data Analyst", "Bangalore"), ("Engineer", "Texas")]:
        req = {"role": role, "location": loc, "seniority": None,
               "remote": None, "currency": None}
        r = assess_clarity(req, [], [])
        print(f"\n== {role}, {loc} ==")
        print(r.model_dump_json(indent=2) if r else "LLM failed twice (see stderr)")