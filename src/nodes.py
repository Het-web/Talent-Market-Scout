"""Graph nodes. Each takes the state and returns ONLY the keys it changes.
Stubs for now: no LLM, no API. Later steps replace the bodies."""
from langgraph.types import interrupt

MAX_CLARIFY_ROUNDS = 2
VAGUE_ROLES = {"engineer", "developer", "manager", "analyst"}  # stub rule only


def intake(state):
    req = state["request"]
    return {"retries": 0, "api_calls": 0, "clarify_rounds": 0,
            "questions": [], "answers": [], "postings": [],
            "run_notes": [f"Request: {req['role']}, {req['location']}"]}


def check_clarity(state):
    # STUB: Step 4 replaces this with an LLM classifier.
    vague = state["request"]["role"].strip().lower() in VAGUE_ROLES
    if vague and state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS:
        # Asked twice and still vague: don't loop forever, record an assumption.
        return {"is_clear": True, "run_notes": [
            "Assumption: request still vague after 2 questions; proceeding as given."]}
    return {"is_clear": not vague}


def clarify(state):
    questions = ["Which kind of engineer: software, civil, or mechanical?"]
    # interrupt() pauses the graph HERE and saves state to the checkpointer.
    # On Command(resume=value), the node re-runs and interrupt() returns value.
    answer = interrupt({"questions": questions})
    req = dict(state["request"])
    if isinstance(answer, str) and answer.strip():
        req["role"] = f"{answer.strip()} {req['role']}"   # stub merge
    return {"request": req,
            "questions": state.get("questions", []) + questions,
            "answers": state.get("answers", []) + [str(answer)],
            "clarify_rounds": state.get("clarify_rounds", 0) + 1}


def plan_search(state):
    req = state["request"]
    return {"plan": {"titles": [req["role"]], "location": req["location"],
                     "country": "in", "date_range": 30, "target_count": 250}}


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