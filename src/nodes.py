"""Graph nodes. Each takes the state and returns ONLY the keys it changes.
Step 4: intake, check_clarity, clarify are real. Later nodes are still stubs."""
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from src import config, tools
from src.llm import USAGE, structured_call, tool_call
from src.schemas import (BatchFacts, Brief, BriefProse, BroadenSuggestion, ClarityCheck,
                         HiringOutlook, Insight, ParsedRequest, Recommendations, RunNotes,
                         SalaryBand, SearchPlan)
from src.tools import SUPPORTED_COUNTRIES, adzuna_search
from src.analysis import (analyse_postings, brief_caveats, build_facts, canonical_skills,
                          dedupe_postings, hiring_outlook, relevant_count, suggested_title)
from src.report import allowed_numbers, unsupported_numbers

MAX_CLARIFY_ROUNDS = 2
FALLBACK_Q = "Could you restate the job role and the city/region and country to search?"
COUNTRY_Q = ("Adzuna only covers these countries: "
             + ", ".join(sorted(c.upper() for c in SUPPORTED_COUNTRIES))
             + ". Which country (and city or region) should I search?")
ROLE_Q = "Which role are you hiring for? (e.g. Data Analyst, Software Engineer)"
LOC_Q = "Which city or region should I search? (e.g. Delhi, Bangalore, Texas)"
MAX_PLAN_EDITS = 2
YES = {"yes", "y", "ok", "okay", "confirm", "confirmed", "go", "go ahead", "run", "run it",
       "looks good", "sure", "proceed", "yes please"}
PARSE_SYSTEM = """Extract a hiring request from the user's message.
Fill ONLY what the user actually said; use "" or null for anything not stated.
Never guess a role or a location. If a current request is given, apply the user's
change to it and return the full updated request."""

ADZUNA_DOMAINS = {"in": "https://www.adzuna.in", "us": "https://www.adzuna.com",
                  "gb": "https://www.adzuna.co.uk", "au": "https://www.adzuna.com.au",
                  "ca": "https://www.adzuna.ca", "de": "https://www.adzuna.de"}

MAX_TITLES = 4
DEFAULT_DAYS = 30
TOOL_ARGS = ("what", "where", "country", "max_days_old", "pages")

PLAN_SYSTEM = """You plan a job-postings search on the Adzuna API for a hiring request.
- titles: 1-4 title variants a recruiter would treat as the SAME job: the exact role
  first, then common synonyms or spellings. Do NOT add adjacent roles (e.g. no
  "Data Scientist" for "Data Analyst"); broadening happens later only if needed.
- If a seniority is given, include it in one title (e.g. "Senior Data Analyst").
- Do NOT add seniority-level variants (e.g. "I", "II", "Entry Level", "Senior")
  unless a seniority was given.
- location: the user's location as a short place name (e.g. "Bangalore", "Texas").
  Do not widen it.
- date_range: 30 unless the user asked otherwise (allowed 7-60).
- If the request has plan_feedback, apply it to the plan.
"""

FETCH_SYSTEM = """You fetch job postings by calling the adzuna_search tool.
Make one call per title variant in the plan, using the plan's location, country and
date_range. Choose `pages` (1-5, 50 postings each) per call: give the first, most
specific title the most pages, aiming for about {needed} pages in total and never
more than {budget}. Respond only with tool calls.
You may return several tool calls in one reply; include the exact role first."""

MAX_EXTRA_TITLES = 3
BROADENED_DAYS = 60
SENIORITY_WORDS = {"senior", "sr", "sr.", "junior", "jr", "jr.", "lead", "principal",
                   "staff", "entry", "level", "entry-level", "intern", "i", "ii", "iii",
                   "fresher", "graduate", "trainee", "associate", "mid", "mid-level"}

BROADEN_SYSTEM = """A job search returned too few postings. Suggest how to broaden it.
- titles: 1-3 broader or adjacent job titles that share most skills and pay with the
  requested role, most similar first (e.g. for "Marine Biologist": "Biologist",
  "Environmental Scientist"). Do not repeat titles already in the plan. Stay in the
  same job family.
- wider_location: a larger region in the SAME country that contains the current
  location (e.g. "Karnataka" for "Mysore", "Texas" for "Austin"). Use "" if the
  current location is already a state/region or the whole country.
- rationale: one sentence.
"""

EXTRACT_SYSTEM = """You label job postings for a market analysis of the role: {role}.
For EACH numbered posting return exactly one item with the same ref.
- relevance:
  "exact" = the same job as the requested role (any seniority; synonyms count).
  "adjacent" = a related role sharing most skills (e.g. "Environmental Scientist"
  for "Marine Biologist").
  "irrelevant" = a different job that only matched a keyword.
- skills: up to 10 concrete skills, tools, languages or certifications that the
  posting text EXPLICITLY mentions. Never add skills that are not in the text.
  Use [] if none. Short names (e.g. "SQL", "Power BI").
- pay_period: only if the text states it ("per hour", "per month", "LPA" = annual);
  otherwise "unknown".
"""

BRIEF_SYSTEM = """You write a short talent-market brief for a recruiting client.
You receive FACTS computed in code from real job postings.
- Use ONLY the facts. Copy every number exactly as written (same digits, same currency
  code). Never calculate, round, convert, estimate or add a number.
- Posting counts measure employer DEMAND, not candidate supply. Never claim anything
  about how many candidates exist or how deep the talent pool is.
- "Adzuna lists N postings" is the full market count for the SAME title; the analysed
  postings are a sample of it. Never call it a broader or different pool.
- Postings with only an Adzuna estimate did NOT disclose pay. Only "disclose pay" counts
  as employer-stated compensation.
- summary: 2-3 sentences on the market for this role and location; mention the hiring
  outlook rating.
- insights: one item per fact, with the same id, one clear sentence a client can act on.
  If a fact's confidence is Low, say the evidence is thin.
- Plain business English, no markdown.
"""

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


def parse_message(text, current=None):
    """One LLM call -> ParsedRequest or None. Tests replace this function."""
    human = text if current is None else (
        f"Current request: {json.dumps(current, ensure_ascii=False)}\nUser's change: {text}")
    return structured_call(ParsedRequest, [SystemMessage(PARSE_SYSTEM), HumanMessage(human)])


def _apply_parsed(req, parsed):
    """Parsed values win, but empty values never erase known ones; unsupported country ignored."""
    new = dict(req)
    for k, v in parsed.model_dump().items():
        if v in (None, ""):
            continue
        if k == "country" and v not in SUPPORTED_COUNTRIES:
            continue
        new[k] = v
    return new


def _missing_fields(req):
    return [f for f in ("role", "location") if not str(req.get(f) or "").strip()]


def _missing_questions(req):
    return [{"role": ROLE_Q, "location": LOC_Q}[f] for f in _missing_fields(req)]


# ---------- Nodes ----------

def intake(state):
    req = {"country": None, "days": None, **state["request"]}
    msg = req.pop("message", None)          # chat mode sends free text here
    notes = []
    if msg:
        parsed = parse_message(msg)
        if parsed:
            req = _apply_parsed(req, parsed)
            notes.append(f"Parsed from chat message: {msg!r}")
        else:
            notes.append("LLM could not parse the chat message; asking for the details.")
    return {"request": req, "retries": 0, "api_calls": 0, "llm_batches": 0,
            "clarify_rounds": 0, "questions": [], "answers": [], "pending_questions": [],
            "postings": [], "search_log": [], "plan_approved": False, "plan_edits": 0,
            "run_notes": [f"Request: {req.get('role') or '?'}, {req.get('location') or '?'}"]
                         + notes}


def check_clarity(state):
    rounds = state.get("clarify_rounds", 0)
    result = assess_clarity(state["request"], state.get("questions", []),
                            state.get("answers", []))

    if result is None:  # LLM failed twice: fall back to safe deterministic behaviour
        req = dict(state["request"])
        miss = _missing_fields(req)
        answers = state.get("answers", [])
        if len(miss) == 1 and answers and answers[-1].strip():
            # LLM down: can't parse, so use the user's last answer as the one missing field.
            req[miss[0]] = answers[-1].strip()
            return {"request": req, "is_clear": True, "pending_questions": [], "run_notes": [
                f"Assumption: LLM unavailable; used your answer as the {miss[0]}."]}
        if miss:
            return {"is_clear": False, "pending_questions": _missing_questions(req),
                    "run_notes": ["LLM clarity check failed; asked for the missing details."]}
        if rounds == 0:
            return {"is_clear": False, "pending_questions": [FALLBACK_Q],
                    "run_notes": ["LLM clarity check failed; asked a generic question."]}
        return {"is_clear": True, "pending_questions": [], "run_notes": [
            "Assumption: LLM clarity check failed; proceeding with the request as given."]}

    req = merge_request(state["request"], result.refined_request)
    notes = [f"Assumption: {a}" for a in result.assumptions]
    is_clear, questions = result.is_clear, result.questions[:3]

    # Python guard: never search without a role and a location, whatever the
    # model says and however many rounds have passed.
    if _missing_fields(req):
        qs = _missing_questions(req)
        qs += [q for q in result.questions if q not in qs][:max(0, 3 - len(qs))]
        return {"request": req, "is_clear": False, "pending_questions": qs,
                "run_notes": notes}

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
    answer = interrupt({"kind": "questions", "questions": questions})
    answer = "" if answer is None else str(answer).strip()
    return {"questions": state.get("questions", []) + questions,
            "answers": state.get("answers", []) + [answer],
            "clarify_rounds": state.get("clarify_rounds", 0) + 1,
            "pending_questions": []}


# ---------- Stubs (replaced in later steps) ----------

def propose_plan(request):
    """One LLM call -> SearchPlan or None. Tests replace this function."""
    return structured_call(SearchPlan, [SystemMessage(PLAN_SYSTEM),
                                        HumanMessage(json.dumps(request, ensure_ascii=False))])


def _clean_titles(primary, titles, limit=MAX_TITLES):
    """Original role first, case-insensitive dedupe, at most `limit`."""
    seen, out = set(), []
    for t in [primary] + list(titles or []):
        t = " ".join(str(t).split())
        if t and t.casefold() not in seen:
            seen.add(t.casefold())
            out.append(t)
    return out[:limit]


def _has_seniority(title):
    words = re.sub(r"[()\-,/]", " ", title).casefold().split()
    return any(w in SENIORITY_WORDS for w in words)


def plan_search(state):
    req = state["request"]
    notes = []
    proposal = propose_plan(req)
    if proposal is None:
        titles, location, days = [req["role"]], req["location"], DEFAULT_DAYS
        notes.append("LLM plan failed; searching the requested role only.")
    else:
        titles = _clean_titles(req["role"], proposal.titles)
        if not req.get("seniority"):
            dropped = [t for t in titles[1:] if _has_seniority(t)]
            titles = [titles[0]] + [t for t in titles[1:] if not _has_seniority(t)]
            if dropped:
                notes.append(f"Dropped seniority variants {dropped} (no seniority requested).")
        location = proposal.location.strip() or req["location"]
        days = min(max(int(proposal.date_range), 7), 60)   # Python enforces the range
        notes.append(f"Plan rationale: {proposal.rationale}")
    if req.get("days"):
        days = min(max(int(req["days"]), 7), 60)   # the user's stated window wins
    country = req.get("country")
    if country not in SUPPORTED_COUNTRIES:
        country = "in"
        notes.append("Assumption: country unknown; defaulted to 'in'.")
    plan = {"titles": titles, "location": location, "country": country,
            "date_range": days, "target_count": config.TARGET_POSTINGS}
    notes.append(f"Plan: titles={titles}, location='{location}', country={country}, "
                 f"last {days} days, target {plan['target_count']} postings.")
    return {"plan": plan, "run_notes": notes}


def confirm_plan(state):
    """Second pause: the user approves the plan or asks for a change. Nothing with side
    effects sits above interrupt(): on resume this node re-runs from the top."""
    reply = interrupt({"kind": "confirm", "plan": state["plan"], "request": state["request"]})
    text = "" if reply is None else str(reply).strip()
    edits = state.get("plan_edits", 0)
    if not text or text.casefold().strip(" .!") in YES:
        return {"plan_approved": True, "run_notes": ["Plan confirmed by the user."]}
    if edits >= MAX_PLAN_EDITS:
        return {"plan_approved": True, "run_notes": [
            f"Plan change {text!r} not applied: {MAX_PLAN_EDITS} edits already used; "
            "ran the current plan."]}
    parsed = parse_message(text, current=state["request"])
    req = _apply_parsed(state["request"], parsed) if parsed else dict(state["request"])
    req["plan_feedback"] = text
    return {"request": req, "plan_approved": False, "plan_edits": edits + 1,
            "run_notes": [f"Plan change requested: {text!r}"]}


def choose_tool_calls(plan, needed, budget):
    """The MODEL decides the queries and pages. Returns a list of tool-arg dicts,
    or None if the model made no usable call (caller falls back)."""
    msgs = [SystemMessage(FETCH_SYSTEM.format(needed=needed, budget=budget)),
            HumanMessage(f"Search plan:\n{json.dumps(plan, ensure_ascii=False)}")]
    reply = tool_call([adzuna_search], msgs)
    if reply is None:
        return None
    calls = [c["args"] for c in (reply.tool_calls or []) if c.get("name") == "adzuna_search"]
    return calls or None


def _query_key(args):
    return (str(args.get("what", "")).casefold(), str(args.get("where", "")).casefold(),
            args.get("country"), args.get("max_days_old"))


def ensure_coverage(plan, calls):
    """The model proposes calls; Python guarantees coverage. The exact role goes first
    (added if the model skipped it), then the model's calls, then any plan titles the
    model left out. Later calls only run while the target is unmet.
    Returns (calls, number_added_by_python)."""
    primary = plan["titles"][0].casefold()
    chosen = {str(c.get("what", "")).casefold() for c in calls}
    missing = [{"what": t} for t in plan["titles"] if t.casefold() not in chosen]
    ordered = missing[:1] if primary not in chosen else []      # primary, if skipped
    ordered += sorted(calls, key=lambda c: str(c.get("what", "")).casefold() != primary)
    ordered += [m for m in missing if m["what"].casefold() != primary]
    return ordered, len(missing)


def fetch_postings(state):
    plan = state["plan"]
    postings = list(state.get("postings", []))
    log = list(state.get("search_log", []))
    api_calls = state.get("api_calls", 0)
    done = {_query_key(e) for e in log}

    needed = max(1, math.ceil((plan["target_count"] - len(postings)) / tools.RESULTS_PER_PAGE))
    budget = max(0, (config.MAX_API_CALLS - api_calls) // tools.MAX_ATTEMPTS)
    model_calls = choose_tool_calls(plan, needed, budget) or []
    calls, added_by_python = ensure_coverage(plan, model_calls)
    source = (f"model chose {len(model_calls)} call(s)" if model_calls
              else "fallback: model made no tool call")
    notes = [f"Fetch: {source}; Python added {added_by_python} to cover the plan."]

    for raw in calls:
        if len(postings) >= plan["target_count"]:
            notes.append("Target reached; skipped remaining tool calls.")
            break
        # Guards: keep only known args, and force the plan's place/country/dates.
        args = {k: raw[k] for k in TOOL_ARGS if k in raw}
        args.update(where=plan["location"], country=plan["country"],
                    max_days_old=plan["date_range"])
        key = _query_key(args)
        if key in done:
            notes.append(f"Skipped repeat query '{args.get('what')}'.")
            continue
        # Strict budget: worst case every page costs MAX_ATTEMPTS HTTP calls.
        allowed = (config.MAX_API_CALLS - api_calls) // tools.MAX_ATTEMPTS
        if allowed < 1:
            notes.append(f"API-call budget ({config.MAX_API_CALLS}) reached; stopped fetching.")
            break
        try:
            pages = int(args.get("pages", 1))
        except (TypeError, ValueError):
            pages = 1
        # The model cannot know how many results exist, so Python raises pages to cover
        # what is still needed. Cheap: the tool stops early on a short last page.
        still_needed = math.ceil((plan["target_count"] - len(postings)) / tools.RESULTS_PER_PAGE)
        pages = max(pages, still_needed)
        args["pages"] = max(1, min(pages, allowed, tools.MAX_PAGES_PER_CALL))
        try:
            out = adzuna_search.invoke(args)
        except Exception as exc:   # e.g. the model omitted 'what'
            out = {"postings": [], "total_available": 0, "api_calls": 0,
                   "errors": [f"invalid tool args: {str(exc)[:200]}"]}
        postings, added = dedupe_postings(postings, out["postings"])
        api_calls += out["api_calls"]
        done.add(key)
        log.append({**args, "fetched": len(out["postings"]), "new_unique": added,
                    "total_available": out["total_available"],
                    "api_calls": out["api_calls"], "errors": out["errors"]})
        err = f" Errors: {out['errors']}" if out["errors"] else ""
        notes.append(f"Searched '{args.get('what')}' in '{args['where']}' "
                     f"({args['pages']} page(s)): {len(out['postings'])} fetched, "
                     f"{added} new unique, {out['total_available']} available.{err}")

    notes.append(f"Total unique postings: {len(postings)}; API calls used: {api_calls}.")
    return {"postings": postings, "api_calls": api_calls, "search_log": log,
            "run_notes": notes}


def propose_broader(request, plan, have):
    """One LLM call -> BroadenSuggestion or None. Tests replace this function."""
    human = (f"Request: {json.dumps(request, ensure_ascii=False)}\n"
             f"Current plan: {json.dumps(plan, ensure_ascii=False)}\n"
             f"Postings found so far: {have}")
    return structured_call(BroadenSuggestion,
                           [SystemMessage(BROADEN_SYSTEM), HumanMessage(human)])


def _simpler_title(role):
    """Rule-based fallback: drop seniority words/brackets; else keep the last word.
    'Senior Underwater Welder' -> 'Underwater Welder'; 'Data Analyst' -> 'Analyst'."""
    words = [w for w in re.sub(r"\(.*?\)", " ", role).split()
             if w.casefold() not in SENIORITY_WORDS]
    core = " ".join(words)
    if core and core.casefold() != role.casefold():
        return core
    return words[-1] if len(words) > 1 else None


def broaden(state):
    """Fixed ladder: retry 1 widens titles (+dates), retry 2 widens the place.
    The LLM proposes the content; Python decides the order and the fallbacks."""
    n = state.get("retries", 0) + 1
    plan = {**state["plan"], "titles": list(state["plan"]["titles"])}
    have = relevant_count(state.get("postings", []))
    sugg = propose_broader(state["request"], plan, have)
    why = f" Reason: {sugg.rationale}" if sugg and sugg.rationale else ""
    notes = []

    if n == 1:
        extra = list(sugg.titles) if sugg else []
        if not extra:
            simpler = _simpler_title(state["request"]["role"])
            extra = [simpler] if simpler else []
        before = len(plan["titles"])
        plan["titles"] = _clean_titles(plan["titles"][0], plan["titles"][1:] + extra,
                                       limit=MAX_TITLES + MAX_EXTRA_TITLES)
        plan["date_range"] = max(plan["date_range"], BROADENED_DAYS)
        notes.append(f"Broadened search (retry 1/2): only {have} postings; added titles "
                     f"{plan['titles'][before:]}, date range to last {plan['date_range']} days.{why}")
        notes.append("Assumption: adjacent titles may not match the exact role; "
                     "the relevance filter decides what is analysed.")
    else:
        current = plan["location"]
        wider = sugg.wider_location.strip() if sugg else ""
        if wider.casefold() == current.casefold():
            wider = ""
        if not current:
            notes.append(f"Broadened search (retry {n}/2): location is already the whole "
                         "country; nothing further to widen.")
        else:
            plan["location"] = wider
            label = wider or f"whole country ({plan['country'].upper()})"
            notes.append(f"Broadened search (retry {n}/2): only {have} postings; location "
                         f"widened from '{current}' to '{label}'.{why}")
            notes.append(f"Assumption: postings outside '{current}' are included.")
    return {"plan": plan, "retries": n, "run_notes": notes}


def analyse(state):
    """Pure Python: every number in the brief is computed here, none by the LLM."""
    a = analyse_postings(state.get("postings", []), state["plan"],
                         state.get("search_log", []), state["request"])
    pay, d, cov = a["pay"], a["demand"], a["coverage"]
    notes = [f"Analyse: basis={a['basis']} ({d['analysed']} postings); pay disclosed "
             f"{pay['disclosed']}, predicted {pay['predicted']}, none {pay['none']}; "
             f"skills from {a['skills']['basis_postings']} LLM-labelled postings."]
    notes += pay["notes"]
    if cov["top_unclassified_titles"]:
        notes.append(f"Top unclassified titles: {cov['top_unclassified_titles']}")
    return {"analysis": a, "run_notes": notes}



def write_prose(context):
    """One LLM call -> BriefProse or None. Tests replace this function."""
    return structured_call(BriefProse, [SystemMessage(BRIEF_SYSTEM),
                                        HumanMessage(json.dumps(context, ensure_ascii=False))],
                           critical=True)


def write_brief(state):
    """Python decides every number, confidence tag and the outlook; the LLM only phrases
    them. Any LLM sentence with a number not in the facts is replaced by the fact text."""
    a, plan, req = state["analysis"], state["plan"], state["request"]
    facts = build_facts(a)
    rating, reason = hiring_outlook(a)
    allowed = allowed_numbers([f["fact"] for f in facts]
                              + [reason, req["role"], req["location"], *plan["titles"]])
    texts = {f["id"]: f["fact"] + "." for f in facts}          # template fallback
    summary = (f"{a['demand']['analysed']} relevant postings were analysed for {req['role']} "
               f"in {req['location']}. Hiring outlook: {rating}. {reason}")
    notes = []
    prose = write_prose({"role": req["role"], "location": req["location"], "facts": facts,
                         "hiring_outlook": {"rating": rating, "reason": reason}})
    if prose is None:
        notes.append("Brief: LLM prose failed on every model; template sentences used.")
    else:
        bad = unsupported_numbers(prose.summary, allowed)
        if bad:
            notes.append(f"Brief: LLM summary used numbers not in the data {bad}; template used.")
        else:
            summary = prose.summary
        for it in prose.insights:
            if it.id not in texts:
                continue
            bad = unsupported_numbers(it.text, allowed)
            if bad:
                notes.append(f"Brief: insight '{it.id}' used numbers not in the data {bad}; "
                             "fact text used.")
            else:
                texts[it.id] = it.text
    log = list(state.get("run_notes", [])) + notes
    pay, q = a["pay"], a["pay"]["annual"]
    if q:
        band = SalaryBand(currency=pay["currency"], p25=q["p25"], median=q["median"],
                          p75=q["p75"], postings=q["n"])
        salary_note = ("Directional only: based on fewer than 10 disclosed salaries."
                       if q["n"] < 10 else "Based on employer-disclosed salaries only.")
    else:
        band = None
        salary_note = "No analysed posting disclosed a salary, so no band is given (not estimated)."
    brief = Brief(
        role=req["role"], location=req["location"],
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        summary=summary, caveats=brief_caveats(a, state.get("retries", 0)),
        insights=[Insight(id=f["id"], text=texts[f["id"]], confidence=f["confidence"],
                          postings=f["postings"]) for f in facts],
        recommendations=Recommendations(
            job_title=suggested_title(a, req["role"]), salary_band=band,
            salary_note=salary_note, top_skills=[s["skill"] for s in a["skills"]["top"][:5]]),
        hiring_outlook=HiringOutlook(rating=rating, reason=reason),
        run_notes=RunNotes(
            data_source=("The Adzuna API ("
                         + ADZUNA_DOMAINS.get(plan["country"], "https://www.adzuna.co.uk") + ")"),
            questions_asked=state.get("questions", []), answers_given=state.get("answers", []),
            postings_fetched=len(state.get("postings", [])),
            postings_analysed=a["demand"]["analysed"], analysis_basis=a["basis"],
            retries_used=state.get("retries", 0), api_calls=state.get("api_calls", 0),
            llm_models_used=dict(USAGE),
            assumptions=[x for x in log if x.startswith("Assumption")], log=log))
    return {"brief": brief.model_dump(), "run_notes": notes}




def extract_batch(role, batch):
    """One LLM call for up to BATCH_SIZE postings -> {ref: PostingFacts} or None.
    Tests replace this function."""
    lines = [f"[{i}] {p.get('title', '')} | {p.get('company', '')} | "
             f"{p.get('location', '')}\n{p.get('description', '')}"
             for i, p in enumerate(batch)]
    out = structured_call(BatchFacts, [SystemMessage(EXTRACT_SYSTEM.format(role=role)),
                                       HumanMessage("\n\n".join(lines))])
    if out is None:
        return None
    # Match by ref, not list order, so a skipped item can't shift every label.
    return {it.ref: it for it in out.items if 0 <= it.ref < len(batch)}


def title_relevance(title, plan_titles, role):
    """Rule fallback when the LLM gives no label: crude but never invents."""
    t = str(title or "").casefold()
    if role.casefold() in t:
        return "exact"
    if any(x.casefold() in t for x in plan_titles):
        return "adjacent"
    return "unclassified"


def extract_postings(state):
    """Label NEW postings only (relevance, skills, pay period) in batches. Runs before
    the 'enough?' decision so routing counts RELEVANT postings, as the PDF asks."""
    postings = [dict(p) for p in state.get("postings", [])]
    role, titles = state["request"]["role"], state["plan"]["titles"]
    todo = [i for i, p in enumerate(postings) if "relevance" not in p]
    size = max(1, config.BATCH_SIZE)
    cap, used = config.MAX_EXTRACT_BATCHES, state.get("llm_batches", 0)
    batches = by_rule = capped = 0
    for start in range(0, len(todo), size):
        idx = todo[start:start + size]
        # Per-run budget: once the cap is used, label by title rule (free, no LLM).
        skip = bool(cap) and used >= cap
        facts = {} if skip else (extract_batch(role, [postings[i] for i in idx]) or {})
        if skip:
            capped += len(idx)
        else:
            used += 1
            batches += 1
        for ref, i in enumerate(idx):
            f = facts.get(ref)
            if f:
                postings[i].update(relevance=f.relevance, skills=canonical_skills(f.skills),
                                   pay_period=f.pay_period, labelled_by="llm")
            else:
                if not skip:
                    by_rule += 1
                postings[i].update(relevance=title_relevance(postings[i].get("title"),
                                                             titles, role),
                                   skills=[], pay_period="unknown", labelled_by="rule")
    c = Counter(p.get("relevance") for p in postings)
    notes = [f"Extract: {len(todo)} new posting(s); {batches} LLM batch(es) of up to "
             f"{size} this step, {used} used this run."]
    if capped:
        notes.append(f"Batch cap ({cap}) reached: {capped} posting(s) labelled by title "
                     "rule only; no skills or pay period extracted for those.")
    if by_rule:
        notes.append(f"{by_rule} posting(s) labelled by title rule (LLM failed or skipped "
                     "them); no skills extracted for those.")
    notes.append(f"Relevance so far: exact {c['exact']}, adjacent {c['adjacent']}, "
                 f"irrelevant {c['irrelevant']}, unclassified {c['unclassified']}.")
    notes.append(f"LLM calls by model so far: {dict(USAGE)}")
    return {"postings": postings, "llm_batches": used, "run_notes": notes}


if __name__ == "__main__":
    # Live check of the clarity classifier only (2 LLM calls).
    for role, loc in [("Data Analyst", "Bangalore"), ("Engineer", "Texas")]:
        req = {"role": role, "location": loc, "seniority": None,
               "remote": None, "currency": None}
        r = assess_clarity(req, [], [])
        print(f"\n== {role}, {loc} ==")
        print(r.model_dump_json(indent=2) if r else "LLM failed twice (see stderr)")