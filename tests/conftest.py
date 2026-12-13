import pytest

from helpers import make_fake_search
from src import nodes, tools
from src import llm, config
from src.schemas import PostingFacts


@pytest.fixture(autouse=True)
def no_network_llm(monkeypatch):
    def _blocked():
        raise RuntimeError("real LLM called in a test; patch the node helper")
    monkeypatch.setattr(llm, "get_chain", _blocked)
    monkeypatch.setattr(llm, "ERROR_LOG", None)
    monkeypatch.setattr(llm, "_sleep", lambda s: None)
    llm._cooldown_until.clear()
    llm._broken.clear()
    llm.USAGE.clear()


@pytest.fixture(autouse=True)
def no_batch_cap(monkeypatch):
    monkeypatch.setattr(config, "MAX_EXTRACT_BATCHES", 0)


@pytest.fixture
def offline_fetch(monkeypatch):
    """No LLM plan, no model tool calls, fake Adzuna (12 postings per query)."""
    monkeypatch.setattr(nodes, "propose_plan", lambda request: None)
    monkeypatch.setattr(nodes, "choose_tool_calls", lambda *a, **k: None)
    monkeypatch.setattr(nodes, "propose_broader", lambda *a, **k: None)
    monkeypatch.setattr(nodes, "extract_batch", lambda role, batch: {
        i: PostingFacts(ref=i, relevance="exact") for i in range(len(batch))})
    monkeypatch.setattr(nodes, "write_prose", lambda context: None)
    monkeypatch.setattr(nodes, "parse_message", lambda *a, **k: None)
    monkeypatch.setattr(tools, "search_jobs", make_fake_search(12))