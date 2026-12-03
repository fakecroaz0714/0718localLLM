"""Multi-model workflow contracts without downloading or invoking models."""
import pytest

from src.application.model_modes import route_question, run_mode
from src.application.service import AppError


@pytest.mark.parametrize("question,docs,expected", [
    ("Define nonce", ["a"], False),
    ("Compare PoW and PoS", ["a"], True),
    ("Define nonce", ["a", "b"], True),
])
def test_transparent_routing(question, docs, expected):
    assert route_question(question, docs)[0] is expected


@pytest.mark.parametrize("mode", ["single", "auto", "review", "compare"])
def test_same_evidence_sequential_calls_and_review_isolation(mode):
    events = []
    evidence = object()

    def retrieve():
        events.append("retrieve")
        return evidence

    def answer(model, prepared, draft=None):
        assert prepared is evidence
        events.append((model, draft))
        return {"answer": model + " answer", "verification": {"status": "needs_review"}}

    result = run_mode("Define nonce", ["doc"], mode, "4b", "8b", ["4b", "8b"],
                      retrieve, answer, lambda model: events.append("release:" + model))
    assert events.count("retrieve") == 1
    calls = [event for event in events if isinstance(event, tuple)]
    assert calls[0] == ("4b", None)
    if mode in {"review", "compare"}:
        assert calls[1] == ("8b", "4b answer" if mode == "review" else None)
        assert events.index("release:4b") < events.index(calls[1])
        assert result["advanced_error"] is None
        assert result["verification"]["status"] == "needs_review"
    else:
        assert len(calls) == 1


def test_complex_auto_requires_advanced_before_retrieval():
    with pytest.raises(AppError, match="8B"):
        run_mode("Compare consensus", ["doc"], "auto", "4b", None, ["4b"],
                 lambda: pytest.fail("must validate before retrieving"), None, None)


def test_complex_auto_selects_large():
    result = run_mode("Compare consensus", ["doc"], "auto", "4b", "8b", ["4b", "8b"],
                      lambda: [], lambda model, prepared: {"model": model}, lambda model: None)
    assert result["model"] == "8b"
    assert result["model_routing"]["policy"] == "heuristic_v2"


@pytest.mark.parametrize("mode", ["review", "compare"])
def test_advanced_failure_preserves_first_answer(mode):
    def answer(model, prepared, draft=None):
        if model == "8b":
            raise AppError("advanced timed out")
        return {"answer": "retained draft"}

    result = run_mode("Question", ["doc"], mode, "4b", "8b", ["4b", "8b"],
                      lambda: [], answer, lambda model: None)
    assert result["answer"] == "retained draft"
    assert result["advanced_error"] == "advanced timed out"


@pytest.mark.parametrize("mode", ["review", "compare"])
def test_same_model_rejected(mode):
    with pytest.raises(AppError, match="different"):
        run_mode("Question", ["doc"], mode, "4b", "4b", ["4b"], None, None, None)


@pytest.mark.parametrize("verdict", ["not_enough_info", "contradicted", "conflicting_evidence"])
def test_auto_escalation_retains_original_and_same_evidence(verdict):
    evidence = object()
    calls = []

    def answer(model, prepared, draft=None):
        assert prepared is evidence
        calls.append((model, draft))
        return {"answer": model + " answer", "verification": {"verdict_counts": {verdict: 1}}}

    result = run_mode("Define nonce", ["doc"], "auto", "4b", "8b", ["4b", "8b"],
                      lambda: evidence, answer, lambda model: None)
    assert calls == [("4b", None), ("8b", "4b answer")]
    assert result["draft"]["answer"] == "4b answer"
    assert result["reviewed_answer"]["answer"] == "8b answer"
    assert result["escalation"]["performed"] is True
    assert result["model_mode"] == "auto"


@pytest.mark.parametrize("report", [None, {"verdict_counts": {"verification_error": 1}},
                                    {"verdict_counts": {"supported": 1}},
                                    {"status": "no_verifiable_claims", "verdict_counts": {}}])
def test_auto_no_escalation_without_factual_flags(report):
    calls = []

    def answer(model, prepared):
        calls.append(model)
        return {"answer": "answer", "verification": report}

    result = run_mode("Define nonce", ["doc"], "auto", "4b", "8b", ["4b", "8b"],
                      lambda: [], answer, lambda model: None)
    assert calls == ["4b"]
    assert "escalation" not in result


def test_auto_flag_without_advanced_returns_warning_and_original():
    result = run_mode("Define nonce", ["doc"], "auto", "4b", None, ["4b"], lambda: [],
                      lambda *a: {"answer": "original", "verification":
                                  {"verdict_counts": {"not_enough_info": 1}}}, lambda model: None)
    assert result["answer"] == "original"
    assert result["escalation"]["performed"] is False
    assert result["escalation"]["notice"]


def test_auto_review_failure_preserves_original():
    def answer(model, prepared, draft=None):
        if model == "8b":
            raise AppError("timed out")
        return {"answer": "original", "verification": {"verdict_counts": {"not_enough_info": 1}}}

    result = run_mode("Define nonce", ["doc"], "auto", "4b", "8b", ["4b", "8b"],
                      lambda: [], answer, lambda model: None)
    assert result["draft"]["answer"] == "original"
    assert result["reviewed_answer"] is None
    assert result["advanced_error"] == "timed out"


def test_authored_cross_subject_routing_cases():
    import json
    from pathlib import Path

    data = json.loads((Path(__file__).parent / "fixtures/routing_cases.json").read_text())
    for case in data["cases"]:
        routed, reason = route_question(case["question"], list(range(case["document_count"])))
        assert routed == case["advanced"], case["id"]
        assert reason
