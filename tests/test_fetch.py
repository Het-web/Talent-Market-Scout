from langchain_core.messages import AIMessage

from helpers import make_fake_search
from src import config, nodes, tools
from src.schemas import SearchPlan


def state(**over):
    s = {"request": {"role": "Data Analyst", "location": "Bangalore", "seniority": None,
                     "remote": None, "currency": None, "country": "in"},
         "plan": {"titles": ["Data Analyst"], "location": "Bangalore", "country": "in",
                  "date_range": 30, "target_count": 250},
         "postings": [], "api_calls": 0, "search_log": []}
    s.update(over)
    return s


class FakeToolLLM:
    def __init__(self, msg):
        self.msg = msg

    def bind_tools(self, tool_list):
        return self

    def invoke(self, msgs):
        return self.msg


def test_plan_guards(monkeypatch):
    monkeypatch.setattr(nodes, "propose_plan", lambda r: SearchPlan(
        titles=["Sr DA", "data analyst", "A", "B", "C"], location="",
        date_range=365, rationale="x"))
    plan = nodes.plan_search(state())["plan"]
    assert plan["titles"] == ["Data Analyst", "Sr DA", "A", "B"]
    assert plan["location"] == "Bangalore" and plan["date_range"] == 60
    assert plan["country"] == "in" and plan["target_count"] == config.TARGET_POSTINGS


def test_model_tool_calls_are_used_but_guarded(monkeypatch):
    msg = AIMessage(content="", tool_calls=[{"name": "adzuna_search", "id": "c1",
        "args": {"what": "Data Analyst", "where": "Mumbai", "country": "gb", "pages": 2}}])
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeToolLLM(msg))
    calls = []
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(5, calls))
    out = nodes.fetch_postings(state())
    assert calls == [{"what": "Data Analyst", "where": "Bangalore", "country": "in",
                      "max_days_old": 30, "pages": 2}]
    assert len(out["postings"]) == 5 and "model" in out["run_notes"][0]


def test_budget_is_never_exceeded(monkeypatch):
    monkeypatch.setattr(config, "MAX_API_CALLS", 7)
    monkeypatch.setattr(nodes, "choose_tool_calls", lambda *a: [
        {"what": w, "pages": 5} for w in ("A", "B", "C")])
    calls = []
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(3, calls, cost_per_page=3))
    out = nodes.fetch_postings(state())
    assert len(calls) == 1 and calls[0]["pages"] == 2   # 7 // 3 = 2 pages allowed
    assert out["api_calls"] == 6 <= config.MAX_API_CALLS
    assert any("budget" in n for n in out["run_notes"])


def test_repeat_query_is_skipped(monkeypatch):
    monkeypatch.setattr(nodes, "choose_tool_calls", lambda *a: None)
    calls = []
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(3, calls))
    first = nodes.fetch_postings(state())
    nodes.fetch_postings(state(postings=first["postings"], search_log=first["search_log"],
                               api_calls=first["api_calls"]))
    assert len(calls) == 1


def test_bad_tool_args_do_not_crash(monkeypatch):
    monkeypatch.setattr(nodes, "choose_tool_calls", lambda *a: [{"pages": 2}])  # no 'what'
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(3))
    out = nodes.fetch_postings(state())
    assert out["postings"] == []
    assert "invalid tool args" in out["search_log"][0]["errors"][0]