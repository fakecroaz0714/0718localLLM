"""Task routing, versioned files, export integrity and calculation boundaries."""
import json

import pymupdf as fitz
import pytest

from src.application.artifacts import ArtifactError, ArtifactStore
from src.application.calculator import CalculationError, run_calculation
from src.application.prompts import AppPromptBuilder
from src.application.service import Workspace
from src.application.tasks import resolve_task


@pytest.mark.parametrize("prompt_text,task", [
    ("Explain consensus for 16 marks", "exam"),
    ("Summarize Unit 2", "summary"),
    ("Create 10 practice questions and an answer key", "quiz"),
    ("Select important questions from my question bank", "questions"),
    ("Compare the two documents", "compare"),
    ("Write Python code to add two numbers", "code"),
    ("What is a nonce?", "qa"),
])
def test_task_detection(prompt_text, task):
    assert resolve_task(prompt_text) == task
    assert resolve_task(prompt_text, "qa") == "qa"


def test_study_prompt_keeps_source_boundaries():
    evidence = [{"chunk_id": "a", "text": "A nonce is changed by miners.",
                 "metadata": {"filename": "notes.pdf", "page_number": 2}}]
    prompt = AppPromptBuilder(task="exam").build_prompt("Explain nonce", evidence)
    assert prompt.sources[0].filename == "notes.pdf"
    assert "exam-style answer" in prompt.system_prompt
    assert "STRICT GROUNDING" in prompt.system_prompt
    with pytest.raises(ValueError):
        AppPromptBuilder(task="shell").build_prompt("Run command", evidence)


def test_artifacts_are_versioned_and_conflicts_do_not_overwrite(tmp_path):
    store = ArtifactStore(tmp_path / "files.sqlite3")
    first = store.save("Notes", "Original [S1].", {"verification": {"status": "supported"}})
    second = store.save("Updated", "New text", artifact_id=first["id"], expected_revision=1)
    assert store.get(first["id"], 1)["content"] == "Original [S1]."
    assert second["revision"] == 2
    with pytest.raises(ArtifactError, match="changed"):
        store.save("Stale", "Stale text", artifact_id=first["id"], expected_revision=1)
    assert store.get(first["id"])["content"] == "New text"
    assert store.list()[0]["title"] == "Updated"
    with pytest.raises(ArtifactError):
        store.get("../../secrets")
    assert len(store.list()) == 1


def test_pdf_keeps_unicode_sources_warning_and_all_pages(tmp_path):
    store = ArtifactStore(tmp_path / "files.sqlite3")
    item = store.save("Revision notes", "A nonce is changed by miners [S1].\n" * 150 + "Final marker.",
                      {"evidence": [{"source_id": "S1", "filename": "notes.pdf", "page": 2}],
                       "verification": {"status": "needs_review"},
                       "citation_warnings": ["Check this citation."],
                       "citation_audit": {"claims": [{"status": "possible_citation_mismatch"}]}})
    data = store.pdf(item["id"])
    doc = fitz.open(stream=data, filetype="pdf")
    text = "".join(page.get_text() for page in doc)
    assert len(doc) > 1
    assert "Final marker." in text
    assert "notes.pdf, page 2" in text
    assert "needs_review" in text
    assert "Check this citation." in text
    assert "Original citations are unchanged" in text
    assert "Page 1" in text
    assert store.get(item["id"])["content"].endswith("Final marker.")


def test_calculation_has_actual_output():
    result = run_calculation('price = 120\nquantity = 3\nprint("Total:", price * quantity)')
    assert result["output"] == "Total: 360"
    assert run_calculation("print((4 + 2) ** 3)")["output"] == "216"


@pytest.mark.parametrize("source", [
    "import os", '__import__("os").system("echo unsafe")', 'open("file").read()',
    "while True: pass", "for i in range(100): print(i)", "print((1).__class__)",
    "print(2 ** 100000000)", 'print("a" * 10000000)', "print(1 / 0)",
    "print([1, 2, 3])", "print = 2", "print(True)",
])
def test_calculation_rejects_general_execution(source):
    with pytest.raises(CalculationError):
        run_calculation(source)


def test_saved_task_results_keep_review_outputs_separate(tmp_path, monkeypatch):
    workspace = Workspace(tmp_path)
    monkeypatch.setattr(workspace, "ask", lambda *args: {
        "answer": "Draft", "draft": {"answer": "Draft", "model_name": "4b"},
        "reviewed_answer": {"answer": "Reviewed", "model_name": "8b"}, "model_mode": "review"})
    result = workspace.perform_task("Explain nonce", ["doc"], True, "4b", "hybrid", "review", "8b", "qa")
    first, second = result["draft"]["artifact"], result["reviewed_answer"]["artifact"]
    assert first["id"] != second["id"]
    assert workspace.artifacts.get(first["id"])["content"] == "Draft"
    assert workspace.artifacts.get(second["id"])["content"] == "Reviewed"
    assert json.dumps(result)


@pytest.mark.parametrize("prompt_text", ["Run Python code", "Execute shell command", "Open Terminal app"])
def test_unsupported_actions_are_not_hallucinated_as_completed(prompt_text):
    with pytest.raises(ValueError, match="unavailable|not connected"):
        resolve_task(prompt_text)


def test_code_drafting_does_not_execute_generated_code(tmp_path, monkeypatch):
    from src.generation.llm_client import OllamaGenerationResponse

    workspace = Workspace(tmp_path)
    monkeypatch.setattr(workspace, "health", lambda: {"models": ["test"]})
    dangerous = "import os\nos.remove('never-execute')"

    def generate(self, prompt, **kwargs):
        assert "Do not claim you ran code" in kwargs["system_prompt"]
        text = "Here is code:\n" + chr(96) * 3 + "python\n" + dangerous + "\n" + chr(96) * 3
        return OllamaGenerationResponse(text, "test", 100, 20, 100, 0, 90, True, done_reason="stop")

    monkeypatch.setattr("src.generation.llm_client.OllamaClient.generate", generate)
    result = workspace._draft_code("Write Python code", "test")
    assert result["code"] == dangerous
    assert "not been executed" in result["code_status"]
    assert result["verification"] is None
    assert not result["evidence"]


def test_ai_file_revision_preserves_original_and_removes_verified_status(tmp_path, monkeypatch):
    from src.generation.llm_client import OllamaGenerationResponse

    workspace = Workspace(tmp_path)
    item = workspace.artifacts.save("Notes", "Original content.", {
        "verification": {"status": "supported"}, "citation_audit": {"claims": [{"claim_id": "old"}]}})
    monkeypatch.setattr(workspace, "health", lambda: {"models": ["test"]})

    def generate(self, prompt, **kwargs):
        assert "Original content." in prompt
        return OllamaGenerationResponse("Revised content.", "test", 100, 10, 100, 0, 90, True, done_reason="stop")

    monkeypatch.setattr("src.generation.llm_client.OllamaClient.generate", generate)
    result = workspace.perform_task("Improve wording", [], True, "test", "hybrid", "single", None,
                                    "edit", item["id"], 1)
    assert result["artifact"]["revision"] == 2
    assert workspace.artifacts.get(item["id"], 1)["content"] == "Original content."
    current = workspace.artifacts.get(item["id"])
    assert current["content"] == "Revised content."
    assert current["metadata"]["verification"] is None
    assert current["metadata"]["citation_audit"] is None
    assert current["metadata"]["edited_not_reverified"] is True
    with pytest.raises(Exception, match="changed"):
        workspace._edit_output("Change again", "test", item["id"], 1)


def test_incomplete_ai_edit_does_not_save_a_revision(tmp_path, monkeypatch):
    from src.application.service import AppError
    from src.generation.llm_client import OllamaGenerationResponse

    workspace = Workspace(tmp_path)
    item = workspace.artifacts.save("Notes", "Original content.")
    monkeypatch.setattr(workspace, "health", lambda: {"models": ["test"]})
    monkeypatch.setattr("src.generation.llm_client.OllamaClient.generate", lambda *a, **k:
                        OllamaGenerationResponse("Incomplete text", "test", 100, 3072, 100, 0, 90, True,
                                                 done_reason="length"))
    with pytest.raises(AppError, match="No new revision"):
        workspace._edit_output("Improve wording", "test", item["id"], 1)
    assert workspace.artifacts.get(item["id"])["revision"] == 1
