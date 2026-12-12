import pytest
from langgraph.types import Command

from src import config, nodes, tools
from src.graph import build_graph, route_after_clarity, route_after_fetch
from src.schemas import ClarityCheck, RefinedRequest
from helpers import make_fake_search


def fake_assess(request, questions, answers):
    """Mimics the LLM: 'Engineer' is vague until a non-blank answer arrives."""
    answered = [a for a in answers if a.strip()]
    role = request["role"]
    if answered and role.lower() == "engineer":
        role = f"{answered[-1]} {role}"
    refined = RefinedRequest(role=role, location=request["location"], country="us")
    if role.strip().lower() == "engineer":
        return ClarityCheck(is_clear=False, reason="role too broad",
                            questions=["Which kind of engineer?"], refined_request=refined)
    return ClarityCheck(is_clear=True, reason="specific", refined_request=refined)


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch, offline_fetch):
    monkeypatch.setattr(nodes, "assess_clarity", fake_assess)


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
    # 12 < 30 -> broaden twice; broaden is still a stub, so repeats are skipped
    assert out["retries"] == 2 and len(out["postings"]) == 12
    assert any("Skipped repeat" in n for n in out["run_notes"])


def test_enough_postings_skips_broaden(monkeypatch):
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(60))
    g = build_graph()
    out = g.invoke(req("Data Analyst"), {"configurable": {"thread_id": "t-enough"}})
    assert out["retries"] == 0 and len(out["postings"]) == 60


def test_vague_request_pauses_and_resumes_same_thread():
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t-vague"}}
    g.invoke(req("Engineer"), cfg)
    snap = g.get_state(cfg)
    assert snap.next == ("clarify",)
    assert snap.tasks[0].interrupts[0].value["questions"] == ["Which kind of engineer?"]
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