from src import config, nodes
from src.schemas import PostingFacts

def P(title, i=0):
    return {"title": title, "company": f"Co{i}", "location": "X", "description": "d"}

def st(postings, role="Data Analyst", titles=None):
    return {"request": {"role": role, "location": "X", "seniority": None,
                        "remote": None, "currency": None, "country": "in"},
            "plan": {"titles": titles or [role], "location": "X", "country": "in",
                     "date_range": 30, "target_count": 250},
            "postings": postings}

def fake_batches(calls, skills=None, drop_refs=()):
    def fake(role, batch):
        calls.append(len(batch))
        return {i: PostingFacts(ref=i, relevance="exact", skills=skills or [])
                for i in range(len(batch)) if i not in drop_refs}
    return fake

def test_labels_and_skills_applied(monkeypatch):
    monkeypatch.setattr(nodes, "extract_batch",
                        fake_batches([], skills=["Postgres", "PostgreSQL", "sql ", "SQL"]))
    p = nodes.extract_postings(st([P("Data Analyst")]))["postings"][0]
    assert p["relevance"] == "exact" and p["labelled_by"] == "llm"
    assert p["skills"] == ["PostgreSQL", "SQL"]

def test_batches_of_batch_size(monkeypatch):
    monkeypatch.setattr(config, "BATCH_SIZE", 25)
    calls = []
    monkeypatch.setattr(nodes, "extract_batch", fake_batches(calls))
    nodes.extract_postings(st([P("Data Analyst", i) for i in range(60)]))
    assert calls == [25, 25, 10]

def test_failed_batch_falls_back_to_title_rule(monkeypatch):
    monkeypatch.setattr(nodes, "extract_batch", lambda role, batch: None)
    s = st([P("Senior Data Analyst"), P("BI Analyst", 1), P("Driver", 2)],
           titles=["Data Analyst", "BI Analyst"])
    out = nodes.extract_postings(s)
    assert [p["relevance"] for p in out["postings"]] == ["exact", "adjacent", "unclassified"]
    assert all(p["labelled_by"] == "rule" and p["skills"] == [] for p in out["postings"])
    assert any("title rule" in n for n in out["run_notes"])

def test_only_new_postings_are_sent(monkeypatch):
    calls = []
    monkeypatch.setattr(nodes, "extract_batch", fake_batches(calls))
    done = {**P("Data Analyst"), "relevance": "exact", "skills": [],
            "pay_period": "unknown", "labelled_by": "llm"}
    nodes.extract_postings(st([done, P("Data Analyst", 1)]))
    assert calls == [1]

def test_missing_ref_falls_back_for_that_posting(monkeypatch):
    monkeypatch.setattr(nodes, "extract_batch", fake_batches([], drop_refs={1}))
    out = nodes.extract_postings(st([P("Data Analyst"), P("Data Analyst", 1)]))
    assert [p["labelled_by"] for p in out["postings"]] == ["llm", "rule"]


def test_batch_cap_limits_llm_calls(monkeypatch):
    monkeypatch.setattr(config, "BATCH_SIZE", 23)
    monkeypatch.setattr(config, "MAX_EXTRACT_BATCHES", 2)
    calls = []
    monkeypatch.setattr(nodes, "extract_batch", fake_batches(calls))
    out = nodes.extract_postings(st([P("Data Analyst", i) for i in range(60)]))
    assert calls == [23, 23] and out["llm_batches"] == 2
    assert [p["labelled_by"] for p in out["postings"]].count("rule") == 14
    assert any("Batch cap" in n for n in out["run_notes"])


def test_batch_cap_counts_across_the_run(monkeypatch):
    monkeypatch.setattr(config, "MAX_EXTRACT_BATCHES", 2)
    calls = []
    monkeypatch.setattr(nodes, "extract_batch", fake_batches(calls))
    out = nodes.extract_postings({**st([P("Data Analyst")]), "llm_batches": 2})
    assert calls == [] and out["postings"][0]["labelled_by"] == "rule"