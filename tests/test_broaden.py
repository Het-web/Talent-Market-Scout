from src import nodes
from src.graph import route_after_fetch
from src.schemas import BroadenSuggestion


def state(location="Bangalore", retries=0, role="Data Analyst"):
    return {"request": {"role": role, "location": location, "seniority": None,
                        "remote": None, "currency": None, "country": "in"},
            "plan": {"titles": [role], "location": location, "country": "in",
                     "date_range": 30, "target_count": 250},
            "postings": [{}] * 5, "retries": retries}


def suggest(monkeypatch):
    monkeypatch.setattr(nodes, "propose_broader", lambda r, p, h: BroadenSuggestion(
        titles=["BI Analyst", "data analyst"], wider_location="Karnataka", rationale="x"))


def test_retry1_adds_llm_titles_and_widens_dates(monkeypatch):
    suggest(monkeypatch)
    out = nodes.broaden(state())
    assert out["retries"] == 1
    assert out["plan"]["titles"] == ["Data Analyst", "BI Analyst"]
    assert out["plan"]["date_range"] == 60 and out["plan"]["location"] == "Bangalore"


def test_retry2_widens_location_to_region(monkeypatch):
    suggest(monkeypatch)
    out = nodes.broaden(state(retries=1))
    assert out["retries"] == 2 and out["plan"]["location"] == "Karnataka"
    assert out["plan"]["titles"] == ["Data Analyst"]


def test_fallback_without_llm(monkeypatch):
    monkeypatch.setattr(nodes, "propose_broader", lambda r, p, h: None)
    first = nodes.broaden(state(role="Senior Underwater Welder"))
    assert first["plan"]["titles"] == ["Senior Underwater Welder", "Underwater Welder"]
    second = nodes.broaden(state(retries=1))
    assert second["plan"]["location"] == ""
    assert any("whole country" in n for n in second["run_notes"])


def test_retry2_when_already_whole_country(monkeypatch):
    monkeypatch.setattr(nodes, "propose_broader", lambda r, p, h: None)
    out = nodes.broaden(state(location="", retries=1))
    assert out["plan"]["location"] == "" and out["retries"] == 2
    assert any("nothing further" in n for n in out["run_notes"])


def test_enough_counts_only_relevant_postings():
    rel = ([{"relevance": "exact"}] * 20 + [{"relevance": "adjacent"}] * 5 + [{}] * 5
           + [{"relevance": "irrelevant"}] * 50)
    assert route_after_fetch({"postings": rel, "retries": 0, "api_calls": 0}) == "analyse"
    few = rel[:29] + [{"relevance": "unclassified"}] * 50
    assert route_after_fetch({"postings": few, "retries": 0, "api_calls": 0}) == "broaden"