import uuid

import pytest
from langgraph.types import Command

from src import nodes
from src.graph import build_graph
from src.schemas import ClarityCheck, ParsedRequest, RefinedRequest


@pytest.fixture(autouse=True)
def offline(monkeypatch, offline_fetch):
    monkeypatch.setattr(nodes, "assess_clarity", lambda r, q, a: ClarityCheck(
        is_clear=True, reason="ok", refined_request=RefinedRequest(
            role=r["role"], location=r["location"], country="in")))


def start(g, cfg, message):
    req = {"role": "", "location": "", "seniority": None, "remote": None,
           "currency": None, "message": message}
    return g.invoke({"request": req, "require_plan_approval": True}, cfg)


def cfg():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_chat_message_is_parsed_into_request(monkeypatch):
    monkeypatch.setattr(nodes, "parse_message", lambda t, current=None: ParsedRequest(
        role="Data Analyst", location="Delhi", country="in"))
    g, c = build_graph(), cfg()
    start(g, c, "I'm hiring data analysts in Delhi")
    snap = g.get_state(c)
    assert snap.next == ("confirm_plan",)
    assert snap.values["request"]["role"] == "Data Analyst"


def test_missing_role_is_always_asked(monkeypatch):
    monkeypatch.setattr(nodes, "parse_message", lambda t, current=None: ParsedRequest(
        location="Delhi", country="in"))
    g, c = build_graph(), cfg()
    start(g, c, "I'm looking for jobs in Delhi")
    snap = g.get_state(c)
    assert snap.next == ("clarify",)
    assert snap.tasks[0].interrupts[0].value["questions"][0] == nodes.ROLE_Q


def test_llm_down_uses_answer_for_the_one_missing_field(monkeypatch):
    monkeypatch.setattr(nodes, "assess_clarity", lambda r, q, a: None)
    out = nodes.check_clarity({
        "request": {"role": "", "location": "Delhi", "seniority": None, "remote": None,
                    "currency": None, "country": "in"},
        "questions": [nodes.ROLE_Q], "answers": ["Data Analyst"], "clarify_rounds": 1})
    assert out["is_clear"] is True and out["request"]["role"] == "Data Analyst"


def test_confirm_yes_runs_the_search(monkeypatch):
    monkeypatch.setattr(nodes, "parse_message", lambda t, current=None: ParsedRequest(
        role="Data Analyst", location="Delhi", country="in"))
    g, c = build_graph(), cfg()
    start(g, c, "data analysts in Delhi")
    assert g.get_state(c).tasks[0].interrupts[0].value["kind"] == "confirm"
    out = g.invoke(Command(resume="yes"), c)
    assert "brief" in out and any("Plan confirmed" in n for n in out["run_notes"])


def test_plan_change_replans_and_asks_again(monkeypatch):
    def parse(text, current=None):
        if current is None:
            return ParsedRequest(role="Data Analyst", location="Delhi", country="in")
        return ParsedRequest(seniority="senior", days=14)
    monkeypatch.setattr(nodes, "parse_message", parse)
    g, c = build_graph(), cfg()
    start(g, c, "data analysts in Delhi")
    g.invoke(Command(resume="senior only, last 14 days"), c)
    snap = g.get_state(c)
    assert snap.next == ("confirm_plan",)
    assert snap.values["plan"]["date_range"] == 14
    assert snap.values["request"]["seniority"] == "senior"
    out = g.invoke(Command(resume="yes"), c)
    assert "brief" in out and out["plan_edits"] == 1