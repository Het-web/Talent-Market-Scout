from src.analysis import canonical_skills, dedupe_postings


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