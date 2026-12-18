import pytest
from experiment.run_generation import parse_final_event, select_next_event, generate_suffix, load_checkpoint, save_pickle


class FakeSelector:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def call(self, prompt, max_tokens):
        self.calls.append((prompt, max_tokens))
        return next(self.responses)


@pytest.mark.parametrize("text,expected", [("FINAL_EVENT: B", "B"), ("FINAL_EVENT: <END>", "<END>"), ("FINAL_EVENT: unknown", None), ("", None)])
def test_parse(text, expected):
    assert parse_final_event(text, ["B", "<END>"]) == expected


def test_repair():
    selector = FakeSelector("unrecognized", "FINAL_EVENT: B")
    result = select_next_event(selector, "issue", ["A"], [], [("B", .8), ("<END>", .2)])
    assert result[:2] == ("B", "repair")
    assert len(selector.calls) == 2


def test_fallback():
    result = select_next_event(FakeSelector("unrecognized", "invalid"), "issue", ["A"], [], [("B", .8), ("<END>", .2)])
    assert result[:2] == ("B", "fallback")


def test_no_candidates():
    assert select_next_event(FakeSelector(), "issue", ["A"], ["B"], [("B", .8)]) == ("<END>", "no_candidates", "", [])


def test_termination_and_trace():
    generated, trace = generate_suffix(FakeSelector("FINAL_EVENT: B", "FINAL_EVENT: <END>"), "tpglr", {"given": ["A"], "query": "issue"}, {"A": [("B", .8)], "B": [("<END>", 1.)]}, ["A", "B"], 10, 4)
    assert generated == ["B"]
    assert [step["selected_activity"] for step in trace] == ["B", "<END>"]


def test_step_limit():
    generated, trace = generate_suffix(FakeSelector("FINAL_EVENT: B"), "tpglr", {"given": ["A"], "query": "issue"}, {"A": [("B", .8)]}, ["A", "B"], 10, 1)
    assert generated == ["B"] and len(trace) == 1


def test_checkpoint_mismatch(tmp_path):
    path = tmp_path / "checkpoint.pkl"
    save_pickle(path, {"config": {"model": "a"}, "results": []})
    with pytest.raises(RuntimeError):
        load_checkpoint(path, {"model": "b"}, True)
