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


def test_plan_guards(monkeypatch):
    monkeypatch.setattr(nodes, "propose_plan", lambda r: SearchPlan(
        titles=["Sr DA", "data analyst", "A", "B", "C"], location="",
        date_range=365, rationale="x"))
    plan = nodes.plan_search(state())["plan"]
    # Sr DA dropped because no seniority requested; primary + 3 kept
    assert plan["titles"] == ["Data Analyst", "A", "B"]
    assert plan["location"] == "Bangalore" and plan["date_range"] == 60
    assert plan["country"] == "in" and plan["target_count"] == config.TARGET_POSTINGS


def test_model_tool_calls_are_used_but_guarded(monkeypatch):
    msg = AIMessage(content="", tool_calls=[{"name": "adzuna_search", "id": "c1",
        "args": {"what": "Data Analyst", "where": "Mumbai", "country": "gb", "pages": 2}}])
    monkeypatch.setattr(nodes, "tool_call", lambda tool_list, msgs: msg)
    calls = []
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(5, calls))
    out = nodes.fetch_postings(state())
    # model asked for 2 pages; Python raised it to cover the 250 target (capped at 5)
    assert calls == [{"what": "Data Analyst", "where": "Bangalore", "country": "in",
                      "max_days_old": 30, "pages": 5}]
    assert len(out["postings"]) == 5 and "model chose 1" in out["run_notes"][0]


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
    # Python still searched the exact role first; the bad call was logged, not raised.
    assert len(out["postings"]) == 3
    assert "invalid tool args" in out["search_log"][-1]["errors"][0]


def test_primary_title_added_and_first_when_model_skips_it(monkeypatch):
    monkeypatch.setattr(nodes, "choose_tool_calls",
                        lambda *a: [{"what": "Software Engineer I", "pages": 1}])
    calls = []
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(10, calls))
    s = state(plan={"titles": ["Software Engineer", "Software Engineer I"],
                    "location": "Texas", "country": "us", "date_range": 30,
                    "target_count": 250})
    out = nodes.fetch_postings(s)
    assert [c["what"] for c in calls] == ["Software Engineer", "Software Engineer I"]
    assert "Python added 1" in out["run_notes"][0]


def test_target_reached_skips_top_up(monkeypatch):
    monkeypatch.setattr(nodes, "choose_tool_calls", lambda *a: None)
    calls = []
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(300, calls))
    s = state(plan={"titles": ["Data Analyst", "BI Analyst"], "location": "Bangalore",
                    "country": "in", "date_range": 30, "target_count": 250})
    out = nodes.fetch_postings(s)
    assert len(calls) == 1
    assert any("Target reached" in n for n in out["run_notes"])


def test_seniority_variants_dropped_without_seniority(monkeypatch):
    monkeypatch.setattr(nodes, "propose_plan", lambda r: SearchPlan(
        titles=["AI Engineer", "Fresher AI Engineer", "Senior AI Engineer"],
        location="India", rationale="x"))
    out = nodes.plan_search(state())
    # _clean_titles keeps up to MAX_TITLES (4) total; then seniority filter drops 2
    assert out["plan"]["titles"] == ["Data Analyst", "AI Engineer"]
    assert any("Dropped seniority" in n for n in out["run_notes"])