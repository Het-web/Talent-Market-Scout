"""Full-graph edge cases from the PDF, offline (fake Adzuna + fake LLM helpers)."""
import uuid

import pytest

from helpers import make_fake_search
from src import analysis as A
from src import config, nodes, tools
from src.graph import build_graph
from src.schemas import ClarityCheck, PostingFacts, RefinedRequest


@pytest.fixture(autouse=True)
def offline(monkeypatch, offline_fetch):
    monkeypatch.setattr(nodes, "assess_clarity", lambda r, q, a: ClarityCheck(
        is_clear=True, reason="ok", refined_request=RefinedRequest(
            role=r["role"], location=r["location"], country="in")))
    monkeypatch.setattr(config, "MAX_API_CALLS", 100)
    monkeypatch.setattr(config, "TARGET_POSTINGS", 250)


def run(role, location="X"):
    g = build_graph()
    req = {"role": role, "location": location, "seniority": None,
           "remote": None, "currency": None}
    return g.invoke({"request": req}, {"configurable": {"thread_id": str(uuid.uuid4())}})


def test_zero_postings_still_produces_brief(monkeypatch):
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(0))
    out = run("Data Analyst")
    b = out["brief"]
    assert out["retries"] == 2
    assert b["hiring_outlook"]["rating"] == "Hard to fill"
    assert b["recommendations"]["salary_band"] is None
    assert b["insights"][0]["confidence"] == "Low"


def test_adzuna_down_is_reported_not_crashed(monkeypatch):
    def down(what, where, country, max_days_old=30, pages=1, sleep=None):
        return {"postings": [], "total_available": 0, "api_calls": 3,
                "errors": ["page 1: gave up after 3 attempts (HTTP 503)"]}
    monkeypatch.setattr(tools, "search_jobs", down)
    out = run("Data Analyst")
    assert "brief" in out and out["api_calls"] <= config.MAX_API_CALLS
    assert any("HTTP 503" in n for n in out["brief"]["run_notes"]["log"])


def test_niche_role_broadens_and_uses_adjacent(monkeypatch):
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(3))
    monkeypatch.setattr(nodes, "extract_batch", lambda role, batch: {
        i: PostingFacts(ref=i, relevance="exact" if role.lower() in p["title"].lower()
                        else "adjacent") for i, p in enumerate(batch)})
    out = run("Marine Biologist", "Mysore")
    b = out["brief"]
    assert out["retries"] == 2 and out["plan"]["location"] == ""   # widened to whole country
    assert b["run_notes"]["analysis_basis"] == "exact+adjacent"
    assert b["hiring_outlook"]["rating"] == "Hard to fill"
    assert any("adjacent" in c for c in b["caveats"])


def test_over_200_postings_are_batched(monkeypatch):
    monkeypatch.setattr(config, "BATCH_SIZE", 50)
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(250))
    sizes = []

    def fake(role, batch):
        sizes.append(len(batch))
        return {i: PostingFacts(ref=i, relevance="exact") for i in range(len(batch))}
    monkeypatch.setattr(nodes, "extract_batch", fake)
    out = run("Data Analyst")
    vol = out["brief"]["insights"][0]
    assert sizes == [50] * 5 and out["retries"] == 0
    assert vol["postings"] == 250 and vol["confidence"] == "High"
    assert out["brief"]["hiring_outlook"]["rating"] == "Competitive"


def job(**kw):
    base = {"title": "Data Analyst", "company": "Acme", "location": "X",
            "salary_min": None, "salary_max": None, "salary_is_predicted": False,
            "pay_period": "unknown", "relevance": "exact", "labelled_by": "llm",
            "skills": [], "created": None}
    base.update(kw)
    return base


def test_mixed_salary_periods_normalized_never_invented():
    ps = [job(salary_min=25, salary_max=25),                          # hourly -> 52,000
          job(salary_min=5000, salary_max=5000),                      # monthly -> 60,000
          job(salary_min=80000, salary_max=80000),                    # annual
          job(salary_min=40, salary_max=40, pay_period="hourly"),     # stated -> 83,200
          job(salary_min=70000, salary_is_predicted=True),            # predicted: unused
          job(salary_min=1),                                          # implausible
          job()]                                                      # none
    pay = A.pay_summary(ps, "us")
    assert (pay["disclosed"], pay["predicted"], pay["none"]) == (5, 1, 1)
    assert pay["annual"]["n"] == 4 and pay["annual"]["median"] == 70000
    assert any("implausible" in n for n in pay["notes"])
    assert any("inferred" in n for n in pay["notes"])