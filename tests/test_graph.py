from langgraph.types import Command

from src import config
from src.graph import build_graph, route_after_clarity, route_after_fetch


def req(role):
    return {"request": {"role": role, "location": "X", "seniority": None,
                        "remote": None, "currency": None}}


def test_route_after_clarity():
    assert route_after_clarity({"is_clear": True}) == "plan_search"
    assert route_after_clarity({"is_clear": False}) == "clarify"


def test_route_after_fetch():
    assert route_after_fetch({"postings": [{}] * 30, "retries": 0}) == "analyse"
    assert route_after_fetch({"postings": [{}] * 5, "retries": 0}) == "broaden"
    assert route_after_fetch({"postings": [{}] * 5, "retries": 2}) == "analyse"
    assert route_after_fetch({"postings": [{}] * 5, "retries": 0,
                              "api_calls": config.MAX_API_CALLS}) == "analyse"


def test_clear_request_runs_straight_through():
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t-clear"}}
    out = g.invoke(req("Data Analyst"), cfg)
    assert out["questions"] == [] and "brief" in out
    # stub fetch: 12 -> 24 -> 36 postings, so 2 broadens
    assert out["retries"] == 2 and len(out["postings"]) == 36


def test_vague_request_pauses_and_resumes_same_thread():
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t-vague"}}
    g.invoke(req("Engineer"), cfg)
    assert g.get_state(cfg).next == ("clarify",)
    out = g.invoke(Command(resume="software"), cfg)
    assert out["request"]["role"] == "software Engineer"
    assert out["answers"] == ["software"] and "brief" in out


def test_vague_answer_asks_again_then_records_assumption():
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t-blank"}}
    g.invoke(req("Engineer"), cfg)
    g.invoke(Command(resume=""), cfg)          # vague answer -> asked again
    assert g.get_state(cfg).next == ("clarify",)
    out = g.invoke(Command(resume=""), cfg)    # still vague -> assumption
    assert out["clarify_rounds"] == 2
    assert any("Assumption" in n for n in out["run_notes"])