from src import analysis as A
from src import nodes
from src.report import allowed_numbers, render_markdown, unsupported_numbers
from src.schemas import Brief, BriefProse, InsightText


def analysis(exact=40, employers=25, top5=0.3, volume=211, annual=None):
    disclosed = min(5, exact)
    return {
        "basis": "exact",
        "coverage": {"total": exact, "labelled_by_llm": exact, "labelled_by_rule": 0,
                     "top_unclassified_titles": []},
        "top_titles": [("Data Analyst", 20)],
        "demand": {"relevance": {"exact": exact}, "analysed": exact,
                   "recency": {"dated": exact, "median_age_days": 9.6,
                               "last_7_days": 12, "last_30_days": exact},
                   "distinct_employers": employers,
                   "top_employers": [{"company": "Acme", "postings": 3}],
                   "top5_share": top5,
                   "market_volume": {"what": "Data Analyst", "where": "Bangalore",
                                     "days": 30, "total_available": volume}},
        "pay": {"currency": "INR", "basis_postings": exact, "disclosed": disclosed,
                "predicted": 0, "none": exact - disclosed,
                "disclosed_share": round(disclosed / exact, 3) if exact else 0.0,
                "used_in_stats": disclosed, "periods": {}, "annual": annual, "notes": []},
        "skills": {"basis_postings": exact, "with_skills": exact,
                   "top": [{"skill": "SQL", "postings": 12, "share": 0.3}]}}


def state(a):
    return {"analysis": a,
            "plan": {"titles": ["Data Analyst"], "location": "Bangalore", "country": "in",
                     "date_range": 30, "target_count": 250},
            "request": {"role": "Data Analyst", "location": "Bangalore", "seniority": None,
                        "remote": None, "currency": None, "country": "in"},
            "questions": [], "answers": [], "postings": [{}] * 40, "retries": 0,
            "api_calls": 5, "run_notes": ["Assumption: x"]}


def test_confidence_thresholds():
    assert A.confidence(30) == "High"
    assert A.confidence(30, consistent=False) == "Medium"
    assert A.confidence(29) == "Medium" and A.confidence(10) == "Medium"
    assert A.confidence(9) == "Low"


def test_outlook_niche_is_hard_to_fill():
    assert A.hiring_outlook(analysis(exact=3))[0] == "Hard to fill"


def test_outlook_many_employers_is_competitive():
    assert A.hiring_outlook(analysis())[0] == "Competitive"


def test_outlook_low_demand_is_favourable():
    rating, _ = A.hiring_outlook(analysis(exact=15, employers=8, top5=0.7, volume=40))
    assert rating == "Favourable"


def test_number_guard():
    allowed = allowed_numbers(["median INR 1,100,000 from 5 postings", "9.6 days"])
    assert unsupported_numbers("Median pay is INR 1,100,000 across 5 postings.", allowed) == []
    assert unsupported_numbers("Pay is about 12 lakh.", allowed) == ["12.0"]


def test_write_brief_template_when_llm_fails(monkeypatch):
    monkeypatch.setattr(nodes, "write_prose", lambda c: None)
    out = nodes.write_brief(state(analysis()))
    b = Brief(**out["brief"])
    assert b.hiring_outlook.rating == "Competitive"
    assert b.recommendations.salary_band is None and "not estimated" in b.recommendations.salary_note
    assert all(i.confidence in ("High", "Medium", "Low") for i in b.insights)
    assert any("template" in n for n in out["run_notes"])


def test_invented_number_is_replaced(monkeypatch):
    prose = BriefProse(summary="A busy market with many employers.", insights=[
        InsightText(id="demand_volume", text="About 500 roles are open."),          # invented
        InsightText(id="demand_employers", text="25 distinct employers are hiring.")])
    monkeypatch.setattr(nodes, "write_prose", lambda c: prose)
    b = nodes.write_brief(state(analysis()))["brief"]
    texts = {i["id"]: i["text"] for i in b["insights"]}
    assert texts["demand_volume"].startswith("40 relevant postings")
    assert texts["demand_employers"] == "25 distinct employers are hiring."
    assert b["summary"] == "A busy market with many employers."


def test_markdown_has_all_sections(monkeypatch):
    monkeypatch.setattr(nodes, "write_prose", lambda c: None)
    annual = {"p25": 900000, "median": 1100000, "p75": 1400000, "min": 1, "max": 2, "n": 5}
    md = render_markdown(nodes.write_brief(state(analysis(annual=annual)))["brief"])
    for s in ("## Summary", "## Insights", "## Recommendations", "## Hiring outlook",
              "## Run notes", "Adzuna", "INR 900,000 to 1,400,000"):
        assert s in md