from datetime import datetime, timezone

from src.analysis import canonical_skills, dedupe_postings
from src import analysis as A


def test_dedupe_ignores_case_and_spaces():
    a = {"title": "Data Analyst", "company": "Acme", "location": "Bangalore"}
    b = {"title": "data  analyst", "company": "ACME", "location": "bangalore "}
    merged, added = dedupe_postings([], [a, b])
    assert added == 1 and merged == [a]


def test_dedupe_keeps_existing_and_counts_new():
    a = {"title": "A", "company": "X", "location": "L"}
    c = {"title": "C", "company": "X", "location": "L"}
    merged, added = dedupe_postings([a], [a, c])
    assert added == 1 and merged == [a, c]


def test_canonical_skills_merge_variants_once_per_posting():
    raw = ["Postgres", "postgresql", "MS Excel", "excel", "Power BI", "PowerBI",
           "  Data  Visualization ", ""]
    assert canonical_skills(raw) == ["PostgreSQL", "Excel", "Power BI", "Data Visualization"]


def job(**kw):
    base = {"title": "Data Analyst", "company": "Acme", "location": "X",
            "salary_min": None, "salary_max": None, "salary_is_predicted": False,
            "pay_period": "unknown", "relevance": "exact", "labelled_by": "llm",
            "skills": [], "created": None}
    base.update(kw)
    return base


def test_basis_prefers_exact_when_enough():
    ps = [job()] * 10 + [job(relevance="adjacent")] * 5 + [job(relevance="unclassified")] * 3
    basis, name = A.select_basis(ps)
    assert name == "exact" and len(basis) == 10
    basis, name = A.select_basis(ps[5:])
    assert name == "exact+adjacent" and len(basis) == 10


def test_infer_period_from_magnitude():
    assert A.infer_period(25, "USD", "unknown") == ("hourly", "inferred")
    assert A.infer_period(5000, "USD", "unknown") == ("monthly", "inferred")
    assert A.infer_period(80000, "USD", "unknown") == ("annual", "inferred")
    assert A.infer_period(40000, "INR", "unknown") == ("monthly", "inferred")
    assert A.infer_period(30, "USD", "monthly") == ("monthly", "stated")
    assert A.infer_period(1, "USD", "unknown") == (None, "implausible")


def test_pay_summary_counts_only_disclosed_and_normalizes():
    ps = [job(salary_min=500000, salary_max=700000),
          job(salary_min=50000, salary_max=50000),          # monthly -> 600k
          job(salary_min=900000, salary_max=1100000),
          job(salary_min=800000, salary_is_predicted=True),  # predicted: not used
          job()]                                             # no salary
    pay = A.pay_summary(ps, "in")
    assert (pay["disclosed"], pay["predicted"], pay["none"]) == (3, 1, 1)
    assert pay["disclosed_share"] == 0.6 and pay["currency"] == "INR"
    assert pay["annual"]["median"] == 600000 and pay["annual"]["n"] == 3
    assert pay["annual"]["p25"] == 600000 and pay["annual"]["p75"] == 800000


def test_pay_none_disclosed_never_invents():
    pay = A.pay_summary([job(), job(salary_min=1, salary_is_predicted=True)], "us")
    assert pay["disclosed"] == 0 and pay["annual"] is None and pay["disclosed_share"] == 0.0


def test_currency_without_rate_stays_local(monkeypatch):
    monkeypatch.setattr(A, "FX_PER_USD", {"USD": 1.0})
    pay = A.pay_summary([job(salary_min=600000, salary_max=600000)], "in", "USD")
    assert pay["currency"] == "INR" and any("rate" in n for n in pay["notes"])


def test_currency_conversion_with_rate(monkeypatch):
    monkeypatch.setattr(A, "FX_PER_USD", {"USD": 1.0, "INR": 80.0})   # test value only
    pay = A.pay_summary([job(salary_min=800000, salary_max=800000)], "in", "USD")
    assert pay["currency"] == "USD" and pay["annual"]["median"] == 10000


def test_skills_counted_once_per_posting_llm_only():
    ps = [job(skills=["SQL", "Postgres", "PostgreSQL"]), job(skills=["sql", "Excel"]),
          job(labelled_by="rule")]
    s = A.skills_summary(ps)
    assert s["basis_postings"] == 2
    assert s["top"][0] == {"skill": "SQL", "postings": 2, "share": 1.0}
    assert {"skill": "PostgreSQL", "postings": 1, "share": 0.5} in s["top"]


def test_demand_recency_employers_volume():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    ps = [job(company="A", created="2026-12-10T00:00:00Z"),
          job(company="A", created="2026-11-20T00:00:00Z"),
          job(company="Unknown", created="bad")]
    log = [{"what": "Data Analyst", "where": "X", "max_days_old": 30, "total_available": 211}]
    d = A.demand_summary(ps, ps, log, "data analyst", now)
    assert d["recency"]["dated"] == 2 and d["recency"]["last_7_days"] == 1
    assert d["top_employers"] == [{"company": "A", "postings": 2}]
    assert d["distinct_employers"] == 1 and d["market_volume"]["total_available"] == 211