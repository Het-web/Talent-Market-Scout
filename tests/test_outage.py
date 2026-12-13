"""Every LLM down: the graph must still finish with rule-based fallbacks."""
import uuid

from langgraph.types import Command

from helpers import make_fake_search
from src import llm, tools
from src.graph import build_graph
from src.nodes import FALLBACK_Q


class Down(Exception):
    status_code = 500


class DeadModel:
    def with_structured_output(self, schema, method=None):
        return self

    def bind_tools(self, tool_list):
        return self

    def invoke(self, msgs):
        raise Down("HTTP 500")


def test_all_llms_down_still_produces_brief(monkeypatch):
    monkeypatch.setattr(llm, "get_chain", lambda: [("dead", DeadModel())])
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(40))
    g = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore",
                          "seniority": None, "remote": None, "currency": None}}, cfg)
    assert g.get_state(cfg).next == ("clarify",)           # generic question asked
    out = g.invoke(Command(resume="Data Analyst in Bangalore, India"), cfg)
    b = out["brief"]
    log = " ".join(b["run_notes"]["log"])
    assert b["run_notes"]["questions_asked"] == [FALLBACK_Q]
    assert "LLM plan failed" in log and "title rule" in log and "template" in log
    assert b["run_notes"]["postings_analysed"] == 40