import requests

from src import config, tools


class FakeResp:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload or {}

    def json(self):
        return self._payload


def raw_job(i=0):
    return {"id": i, "title": "<strong>Data</strong> Analyst &amp; BI",
            "company": {"display_name": "Acme"}, "location": {"display_name": "Bangalore"},
            "salary_min": "500000", "salary_max": 800000, "salary_is_predicted": "1",
            "created": "2026-12-01T10:00:00Z", "description": "x" * 500,
            "redirect_url": "https://example.com/job"}


def setup_keys(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "test-id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "test-key")


def fake_get(monkeypatch, responses):
    """Each requests.get call pops the next item; Exceptions are raised."""
    calls = []

    def _get(url, params=None, timeout=None):
        calls.append(url)
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(tools.requests, "get", _get)
    return calls


def test_normalize_cleans_fields():
    p = tools.normalize_posting(raw_job())
    assert p["title"] == "Data Analyst & BI"
    assert p["salary_min"] == 500000.0 and p["salary_max"] == 800000.0
    assert p["salary_is_predicted"] is True
    assert len(p["description"]) == tools.SNIPPET_CHARS
    assert tools.normalize_posting({})["company"] == "Unknown"


def test_retries_on_429_then_succeeds(monkeypatch):
    setup_keys(monkeypatch)
    fake_get(monkeypatch, [FakeResp(429), FakeResp(200, {"count": 1, "results": [raw_job()]})])
    slept = []
    out = tools.search_jobs("data analyst", "Bangalore", "in", sleep=slept.append)
    assert len(out["postings"]) == 1 and out["errors"] == []
    assert out["api_calls"] == 2 and slept == [1]


def test_401_fails_fast_with_clear_error(monkeypatch):
    setup_keys(monkeypatch)
    fake_get(monkeypatch, [FakeResp(401)])
    out = tools.search_jobs("x", "", "in", sleep=lambda s: None)
    assert out["api_calls"] == 1 and "ADZUNA_APP_ID" in out["errors"][0]


def test_timeouts_exhaust_retries_without_crash(monkeypatch):
    setup_keys(monkeypatch)
    fake_get(monkeypatch, [requests.Timeout()] * 3)
    out = tools.search_jobs("x", "", "in", sleep=lambda s: None)
    assert out["postings"] == [] and out["api_calls"] == 3
    assert "gave up" in out["errors"][0]


def test_unsupported_country_makes_no_call(monkeypatch):
    setup_keys(monkeypatch)
    calls = fake_get(monkeypatch, [])
    out = tools.search_jobs("x", "", "xx")
    assert calls == [] and out["api_calls"] == 0 and "not supported" in out["errors"][0]


def test_pages_clamped_and_stops_on_short_page(monkeypatch):
    setup_keys(monkeypatch)
    full = FakeResp(200, {"count": 70, "results": [raw_job(i) for i in range(50)]})
    short = FakeResp(200, {"count": 70, "results": [raw_job(i) for i in range(20)]})
    calls = fake_get(monkeypatch, [full, short])
    out = tools.search_jobs("x", "", "in", pages=99, sleep=lambda s: None)
    assert len(calls) == 2 and len(out["postings"]) == 70


def test_tool_is_bindable():
    assert tools.adzuna_search.name == "adzuna_search"
    assert "country" in tools.adzuna_search.args


def test_pay_status_three_states():
    assert tools.pay_status({"salary_min": None, "salary_max": None,
                             "salary_is_predicted": False}) == "none"
    assert tools.pay_status({"salary_min": 1.0, "salary_max": None,
                             "salary_is_predicted": True}) == "predicted"
    assert tools.pay_status({"salary_min": 1.0, "salary_max": 2.0,
                             "salary_is_predicted": False}) == "disclosed"


def test_placeholder_keys_make_no_call(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "your_app_id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "your_app_key")
    calls = fake_get(monkeypatch, [])
    out = tools.search_jobs("x", "", "in")
    assert calls == [] and out["api_calls"] == 0 and "missing" in out["errors"][0]