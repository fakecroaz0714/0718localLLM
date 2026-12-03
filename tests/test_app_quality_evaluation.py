"""Source integrity, counterbalanced trials, and explicit manual-grade accounting."""
import io
import json
from types import SimpleNamespace

import pytest

from scripts import run_app_quality as evaluation
from src.generation.llm_client import OllamaGenerationResponse, OllamaTimeoutError


def test_suite_quotes_are_present_in_the_referenced_source_chunks():
    suite = evaluation.load_suite(evaluation.ROOT / "evaluation/app_quality_v1.json")
    assert len(suite["cases"]) == 12
    assert {case["subject"] for case in suite["cases"]} == {"blockchain", "english", "grammar"}
    assert "human_review_pending" in suite["review_status"]
    assert any(case.get("partial") for case in suite["cases"])
    assert any(case.get("abstain") for case in suite["cases"])


def test_invalid_gold_quote_is_not_accepted(tmp_path):
    suite = evaluation.load_suite(evaluation.ROOT / "evaluation/app_quality_v1.json")
    suite["cases"][0]["required_facts"][0]["source_quote"] = "This quote is not in the document."
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(suite))
    with pytest.raises(ValueError, match="Rubric quote"):
        evaluation.load_suite(path)


@pytest.fixture
def completed_run(tmp_path, monkeypatch):
    class Client:
        def __init__(self, model_name="4b", **kwargs):
            self.model_name = model_name
            self.max_tokens = 3072

        def list_models(self):
            return [{"name": "4b", "digest": "four"}, {"name": "8b", "digest": "eight"}]

        def unload_model(self, name):
            return True

        def generate(self, prompt, **kwargs):
            if "840000" in prompt:
                raise OllamaTimeoutError("Simulated timeout")
            return OllamaGenerationResponse("A nonce is changed by miners [S1].", self.model_name,
                                            100, 10, 100, 0, 90, True, done_reason="stop")

    monkeypatch.setattr(evaluation, "OllamaClient", Client)
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: io.BytesIO(b"{}"))
    args = SimpleNamespace(models=["4b", "8b"], dataset=evaluation.ROOT / "evaluation/app_quality_v1.json",
                           base_url="http://127.0.0.1:11434", verify=False, output_root=tmp_path)
    return evaluation.run_evaluation(args)


def test_runner_preserves_errors_and_equal_prompts(completed_run):
    rows = [json.loads(line) for line in (completed_run / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 48
    assert sum(row["outcome"] == "error" for row in rows) == 4
    assert len((completed_run / "warmups.jsonl").read_text().splitlines()) == 4
    for case_id in {row["case_id"] for row in rows}:
        selected = [row for row in rows if row["case_id"] == case_id]
        assert [row["model"] for row in selected] == ["4b", "8b", "8b", "4b"]
        assert len({row["prompt_sha256"] for row in selected}) == 1


def test_success_is_not_automatically_graded_as_correct(completed_run):
    summary = evaluation.summarize(completed_run)
    assert all(model["reviewed"] == 0 and model["pending"] == 24 for model in summary["models"].values())
    path = completed_run / "human_review.json"
    reviews = json.loads(path.read_text())
    reviews[0]["reviewer"] = "Test reviewer"
    reviews[0]["criteria"] = {key: "pass" for key in evaluation.CRITERIA}
    reviews[0]["criteria"]["citations_match_claims"] = "fail"
    path.write_text(json.dumps(reviews))
    summary = evaluation.summarize(completed_run)["models"]["4b"]
    assert summary["reviewed"] == 1 and summary["pending"] == 23
    assert summary["criteria"]["citations_match_claims"]["fail"] == 1


def test_review_cannot_be_attached_to_a_different_prompt(completed_run):
    path = completed_run / "human_review.json"
    reviews = json.loads(path.read_text())
    reviews[0]["prompt_sha256"] = "different"
    path.write_text(json.dumps(reviews))
    with pytest.raises(ValueError, match="does not match"):
        evaluation.summarize(completed_run)
