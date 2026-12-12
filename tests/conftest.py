import pytest

from helpers import make_fake_search
from src import nodes, tools


@pytest.fixture
def offline_fetch(monkeypatch):
    """No LLM plan, no model tool calls, fake Adzuna (12 postings per query)."""
    monkeypatch.setattr(nodes, "propose_plan", lambda request: None)
    monkeypatch.setattr(nodes, "choose_tool_calls", lambda *a, **k: None)
    monkeypatch.setattr(nodes, "propose_broader", lambda *a, **k: None)
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(12))