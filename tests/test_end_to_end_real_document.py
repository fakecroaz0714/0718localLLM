"""Offline end-to-end integration coverage for the real-document runner."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf

from src.generation.llm_client import OllamaGenerationResponse
from scripts.validate_real_document import run_validation


class FakeEmbedder:
    model_name = "fixture-embedder"

    @staticmethod
    def _embed(text: str) -> np.ndarray:
        vector = np.zeros(384, dtype=np.float32)
        vector[0] = 1.0
        return vector

    def embed_text(self, text: str) -> np.ndarray:
        return self._embed(text)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        # Stable 384D vectors. This verifies indexing and retrieval wiring without weights.
        return np.stack([self._embed(text) for text in texts])


class FakeVerifier:
    model_name = "fixture-nli"

    def __init__(self, **_: object) -> None:
        pass

    def verify_all(self, pairs: list[tuple[object, object]]) -> list[object]:
        from src.verification.models import ClaimVerificationResult, ClaimVerificationVerdict

        results = []
        for claim, alignment in pairs:
            verdict = (
                ClaimVerificationVerdict.SUPPORTED
                if claim.is_verifiable
                else ClaimVerificationVerdict.UNVERIFIABLE
            )
            results.append(ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                verdict=verdict,
                confidence=0.9 if claim.is_verifiable else 0.0,
                alignment_status=alignment.status,
                alignment_method=alignment.alignment_method,
                reason="offline integration stub",
                source_citations=claim.source_citations,
                is_short_circuited=not claim.is_verifiable,
            ))
        return results


class FakeOllama:
    model_name = "fixture-qwen"
    max_tokens = 128

    def __init__(self, **_: object) -> None:
        self.base_url = "http://local.test"

    def check_health(self) -> bool:
        return True

    def is_model_available(self) -> bool:
        return True

    def generate(self, **_: object) -> OllamaGenerationResponse:
        return OllamaGenerationResponse(
            response_text="The project uses page-isolated chunks [S1].",
            model_name=self.model_name,
            prompt_tokens=10,
            completion_tokens=9,
            total_duration_ms=1.0,
            load_duration_ms=0.0,
            eval_duration_ms=1.0,
            done=True,
        )


def test_runner_wires_real_pdf_ingestion_to_structured_verification_report(tmp_path: Path) -> None:
    pdf_path = tmp_path / "fixture.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((50, 72), "The project uses page-isolated chunks to preserve page citations.")
    document.save(pdf_path)
    document.close()
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(json.dumps(["How does the project preserve page citations?"]), encoding="utf-8")
    output_path = tmp_path / "report.json"

    with patch("scripts.validate_real_document.BGEEmbedder", return_value=FakeEmbedder()), \
         patch("scripts.validate_real_document.OllamaClient", FakeOllama), \
         patch("scripts.validate_real_document.NLIVerifier", FakeVerifier):
        report = run_validation(pdf_path, questions_path, output_path)

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert report == saved
    assert report["run"]["page_count"] == 1
    assert report["run"]["chunk_count"] >= 1
    assert report["queries"][0]["retrieval"]["results"]
    assert report["queries"][0]["verification"]["answer"].endswith("[S1].")
    assert report["queries"][0]["verification"]["claims"][0]["verification"]["verdict"] == "supported"
