import pytest
from pydantic import ValidationError

from src import nodes
from src.graph import build_graph
from src.schemas import ClarityCheck, RefinedRequest


class FakeRunner:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def invoke(self, msgs):
        self.calls.append(msgs)
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeLLM:
    def __init__(self, runner):
        self.runner = runner

    def with_structured_output(self, schema):
        return self.runner


def req(role, location="X"):
    return {"request": {"role": role, "location": location, "seniority": None,
                        "remote": None, "currency": None}}


def test_schema_rejects_unclear_without_questions():
    with pytest.raises(ValidationError):
        ClarityCheck(is_clear=False, reason="x",
                     refined_request=RefinedRequest(role="a", location="b"))


def test_structured_call_retries_once_then_succeeds(monkeypatch):
    runner = FakeRunner([None, "OK"])   # first: no tool call; second: valid
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeLLM(runner))
    assert nodes.structured_call(ClarityCheck, ["msg"]) == "OK"
    assert len(runner.calls) == 2 and len(runner.calls[1]) == 2  # error appended


def test_structured_call_returns_none_after_two_failures(monkeypatch):
    runner = FakeRunner([ValueError("bad"), ValueError("bad again")])
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeLLM(runner))
    assert nodes.structured_call(ClarityCheck, ["msg"]) is None


def test_unsupported_country_forces_question(monkeypatch):
    def fake(request, q, a):
        return ClarityCheck(is_clear=True, reason="ok", refined_request=RefinedRequest(
            role="Data Analyst", location="Dubai", country="ae"))
    monkeypatch.setattr(nodes, "assess_clarity", fake)
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t-country"}}
    g.invoke(req("Data Analyst", "Dubai"), cfg)
    snap = g.get_state(cfg)
    assert snap.next == ("clarify",)
    assert "Adzuna" in snap.tasks[0].interrupts[0].value["questions"][0]


def test_llm_failure_asks_generic_then_proceeds(monkeypatch, offline_fetch):
    from langgraph.types import Command
    monkeypatch.setattr(nodes, "assess_clarity", lambda r, q, a: None)
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t-fail"}}
    g.invoke(req("Data Analyst"), cfg)
    assert g.get_state(cfg).next == ("clarify",)
    out = g.invoke(Command(resume="Data Analyst in Pune, India"), cfg)
    assert "brief" in out
    assert any("Assumption" in n for n in out["run_notes"])