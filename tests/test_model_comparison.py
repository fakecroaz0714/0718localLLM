"""Pilot integrity and explicit model selection."""
import io
import json
import sys

from scripts import compare_local_models as pilot
from src.application.service import Workspace
from src.generation.llm_client import OllamaGenerationResponse


def test_installing_candidate_does_not_switch_existing_default(tmp_path, monkeypatch):
    monkeypatch.delenv("AEG_MODEL", raising=False)
    payload = json.dumps({"models": [{"name": pilot.BASELINE}, {"name": pilot.CANDIDATE}]}).encode()
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(payload))
    workspace = Workspace(tmp_path)
    assert workspace.health()["default_model"] == pilot.BASELINE
    monkeypatch.setenv("AEG_MODEL", pilot.CANDIDATE)
    assert workspace.health()["default_model"] == pilot.CANDIDATE


def test_pilot_counterbalances_and_preserves_failed_requests(tmp_path, monkeypatch):
    class Client:
        def __init__(self, model_name=pilot.BASELINE, **kwargs):
            self.model = model_name

        def list_models(self):
            return [{"name": pilot.BASELINE}, {"name": pilot.CANDIDATE}]

        def unload_model(self, name):
            return True

        def generate(self, prompt, **kwargs):
            if "840000" in prompt:
                raise TimeoutError("test timeout")
            return OllamaGenerationResponse("Answer [S1].", self.model, 100, 10, 1000, 10, 900, True,
                                            done_reason="stop")

    monkeypatch.setattr(pilot, "OllamaClient", Client)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(b'{}'))
    monkeypatch.setattr(sys, "argv", ["pilot", "--output-root", str(tmp_path)])
    pilot.main()
    output = next(tmp_path.iterdir())
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 16
    assert sum(row["outcome"] == "error" for row in rows) == 4
    for case in pilot.build_cases():
        selected = [r for r in rows if r["case_id"] == case["id"]]
        assert len(selected) == 4
        assert {r["prompt_sha256"] for r in selected} == {case["prompt_sha256"]}
        expected = [pilot.BASELINE, pilot.CANDIDATE, pilot.CANDIDATE, pilot.BASELINE]
        assert [r["model"] for r in selected] == expected
    assert (output / "review.md").exists()
