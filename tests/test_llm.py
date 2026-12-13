from src import llm
from src.schemas import ClarityCheck


class APIErr(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status


class Runner:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def invoke(self, msgs):
        self.calls.append(msgs)
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Model:
    def __init__(self, runner):
        self.runner = runner

    def with_structured_output(self, schema, method=None):
        return self.runner

    def bind_tools(self, tool_list):
        return self.runner


def chain(monkeypatch, *runners):
    models = [(f"m{i}", Model(r)) for i, r in enumerate(runners)]
    monkeypatch.setattr(llm, "get_chain", lambda: models)


def test_rate_limit_moves_to_next_model_and_cools_down(monkeypatch):
    a, b = Runner([APIErr(429)]), Runner(["OK"])
    chain(monkeypatch, a, b)
    assert llm.structured_call(ClarityCheck, ["m"]) == "OK"
    assert len(a.calls) == 1 and "m0" in llm._cooldown_until
    assert llm.USAGE["m1"] == 1


def test_cooled_model_is_skipped_next_time(monkeypatch):
    a, b = Runner([APIErr(429)]), Runner(["one", "two"])
    chain(monkeypatch, a, b)
    llm.structured_call(ClarityCheck, ["m"])
    assert llm.structured_call(ClarityCheck, ["m"]) == "two"
    assert len(a.calls) == 1


def test_invalid_output_retried_once_on_same_model(monkeypatch):
    a = Runner([None, "OK"])
    chain(monkeypatch, a)
    assert llm.structured_call(ClarityCheck, ["m"]) == "OK"
    assert len(a.calls) == 2 and len(a.calls[1]) == 2   # error message appended


def test_invalid_twice_then_next_model(monkeypatch):
    a, b = Runner([ValueError("bad"), ValueError("bad")]), Runner(["OK"])
    chain(monkeypatch, a, b)
    assert llm.structured_call(ClarityCheck, ["m"]) == "OK"


def test_bad_key_skips_model(monkeypatch):
    a, b = Runner([APIErr(401)]), Runner(["OK"])
    chain(monkeypatch, a, b)
    assert llm.structured_call(ClarityCheck, ["m"]) == "OK" and len(a.calls) == 1


def test_all_models_fail_returns_none(monkeypatch):
    chain(monkeypatch, Runner([APIErr(500)]), Runner([ValueError("x"), ValueError("y")]))
    assert llm.structured_call(ClarityCheck, ["m"]) is None


def test_critical_ignores_cooldown(monkeypatch):
    chain(monkeypatch, Runner(["OK"]))
    llm._cooldown_until["m0"] = float("inf")
    assert llm.structured_call(ClarityCheck, ["m"], critical=True) == "OK"


def test_critical_waits_and_retries_once(monkeypatch):
    chain(monkeypatch, Runner([APIErr(429), "OK"]))
    waits = []
    monkeypatch.setattr(llm, "_sleep", waits.append)
    assert llm.structured_call(ClarityCheck, ["m"], critical=True) == "OK"
    assert waits == [llm.CRITICAL_WAIT_S]


def test_repair_attempt_switches_to_json_schema(monkeypatch):
    methods = []

    class M(Model):
        def with_structured_output(self, schema, method=None):
            methods.append(method)
            return self.runner

    monkeypatch.setattr(llm, "get_chain",
                        lambda: [("m0", M(Runner([ValueError("bad"), "OK"])))])
    assert llm.structured_call(ClarityCheck, ["m"]) == "OK"
    assert methods == ["function_calling", "json_schema"]