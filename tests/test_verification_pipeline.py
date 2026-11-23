"""Integration tests for Phase 7B.4 verification orchestration."""

from __future__ import annotations

from typing import Any

from src.generation.generator import GroundedGenerationResult
from src.generation.prompt_builder import SourceReference
from src.verification.claim_extractor import ClaimExtractor
from src.verification.evidence_aligner import EvidenceAligner
from src.verification.models import (
    ClaimVerificationResult,
    ClaimVerificationVerdict,
)
from src.verification.pipeline import ClaimVerificationPipeline


class MockTokenizer:
    model_max_length = 512

    def __call__(self, premise: str, hypothesis: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        count = len(premise.split()) + len(hypothesis.split()) + (4 if add_special_tokens else 0)
        return {"input_ids": list(range(count))}


class StubVerifier:
    """Exercise pipeline wiring while keeping model inference deterministic and offline."""

    def __init__(self, override_verdict: ClaimVerificationVerdict | None = None) -> None:
        self.override_verdict = override_verdict

    def verify_all(self, pairs: list[tuple[Any, Any]]) -> list[ClaimVerificationResult]:
        results = []
        for claim, alignment in pairs:
            if self.override_verdict is not None:
                verdict = self.override_verdict
            elif not claim.is_verifiable:
                verdict = ClaimVerificationVerdict.UNVERIFIABLE
            elif alignment.candidates:
                verdict = ClaimVerificationVerdict.SUPPORTED
            else:
                verdict = ClaimVerificationVerdict.NOT_ENOUGH_INFO

            results.append(
                ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    verdict=verdict,
                    confidence=0.9 if verdict == ClaimVerificationVerdict.SUPPORTED else 0.0,
                    alignment_status=alignment.status,
                    alignment_method=alignment.alignment_method,
                    reason="stubbed inference result",
                    source_citations=claim.source_citations,
                    is_short_circuited=not bool(alignment.candidates) or not claim.is_verifiable,
                )
            )
        return results


def make_generation(answer: str, sources: list[SourceReference]) -> GroundedGenerationResult:
    return GroundedGenerationResult(
        query="How does FAISS search vectors?",
        answer=answer,
        sources=sources,
        retrieval_strategy="hybrid",
        retrieval_latency_ms=1.0,
        generation_latency_ms=2.0,
        model_load_latency_ms=0.0,
        total_latency_ms=3.0,
        prompt_tokens=10,
        completion_tokens=12,
        model_name="test-model",
    )


def make_pipeline() -> ClaimVerificationPipeline:
    return ClaimVerificationPipeline(
        claim_extractor=ClaimExtractor(),
        evidence_aligner=EvidenceAligner(tokenizer=MockTokenizer()),
        nli_verifier=StubVerifier(),  # type: ignore[arg-type]
    )


def test_pipeline_extracts_aligns_and_preserves_citation_provenance() -> None:
    source = SourceReference(
        source_id="S1",
        chunk_id="chunk-1",
        filename="faiss.pdf",
        page_number=3,
        text_snippet="FAISS IndexFlatIP computes exact vector search.",
        score=0.95,
    )
    generation = make_generation(
        "FAISS IndexFlatIP computes exact vector search [S1].",
        [source],
    )
    evidence = [{
        "chunk_id": "chunk-1",
        "text": "FAISS IndexFlatIP computes exact vector search over dense embeddings.",
        "metadata": {"filename": "faiss.pdf", "page_number": 3},
        "score": 0.95,
    }]

    result = make_pipeline().verify(generation, evidence)

    assert result.status == "supported"
    assert result.generation.answer == generation.answer
    assert len(result.claims) == 1
    claim_result = result.claims[0]
    assert claim_result.claim.source_citations == ["S1"]
    assert claim_result.alignment.primary_candidate.chunk_id == "chunk-1"
    assert claim_result.alignment.primary_candidate.source_id == "S1"
    assert claim_result.alignment.primary_candidate.document_id == "faiss.pdf"
    assert claim_result.verification.verdict == ClaimVerificationVerdict.SUPPORTED

    serialized = result.to_dict()
    candidate = serialized["claims"][0]["alignment"]["candidates"][0]
    assert candidate["source_id"] == "S1"
    assert candidate["document_id"] == "faiss.pdf"
    assert candidate["page_number"] == 3


def test_pipeline_preserves_abstention_for_claim_without_aligned_evidence() -> None:
    generation = make_generation(
        "Quantum entanglement enables quantum teleportation protocols.",
        [],
    )
    unrelated_evidence = [{"chunk_id": "chunk-x", "text": "FAISS indexes dense vector embeddings."}]

    result = make_pipeline().verify(generation, unrelated_evidence)

    assert result.status == "needs_review"
    assert result.claims[0].verification.verdict == ClaimVerificationVerdict.NOT_ENOUGH_INFO
    assert result.claims[0].verification.is_short_circuited is True


def test_pipeline_marks_answer_with_no_verifiable_claims() -> None:
    generation = make_generation("What do you think?", [])

    result = make_pipeline().verify(generation, [])

    assert result.status == "no_verifiable_claims"
    assert result.claims == []
    assert result.to_dict()["claim_count"] == 0


def test_pipeline_invalid_generation_type_raises() -> None:
    pipeline = make_pipeline()
    import pytest
    with pytest.raises(TypeError, match="generation must be a GroundedGenerationResult"):
        pipeline.verify("not_a_grounded_result", [])  # type: ignore[arg-type]


def test_pipeline_mixed_verifiable_and_non_verifiable_claims() -> None:
    source = SourceReference(
        source_id="S1",
        chunk_id="chunk-1",
        filename="faiss.pdf",
        page_number=3,
        text_snippet="FAISS IndexFlatIP computes exact vector search.",
        score=0.95,
    )
    generation = make_generation(
        "FAISS IndexFlatIP computes exact vector search [S1]. What do you think?",
        [source],
    )
    evidence = [{
        "chunk_id": "chunk-1",
        "text": "FAISS IndexFlatIP computes exact vector search over dense embeddings.",
        "metadata": {"filename": "faiss.pdf", "page_number": 3},
        "score": 0.95,
    }]

    result = make_pipeline().verify(generation, evidence)

    # Verifiable claim is SUPPORTED, so overall answer status is "supported"
    assert result.status == "supported"
    assert len(result.claims) == 2
    assert result.claims[0].claim.is_verifiable is True
    assert result.claims[0].verification.verdict == ClaimVerificationVerdict.SUPPORTED
    assert result.claims[1].claim.is_verifiable is False
    assert result.claims[1].verification.verdict == ClaimVerificationVerdict.UNVERIFIABLE

    counts = result.counts
    assert counts["supported"] == 1
    assert counts["unverifiable"] == 1
    assert result.to_dict()["claim_count"] == 2


def test_pipeline_token_budget_exceeded_yields_needs_review() -> None:
    source = SourceReference(
        source_id="S1",
        chunk_id="chunk-1",
        filename="faiss.pdf",
        page_number=1,
        text_snippet="Snippet",
        score=0.9,
    )
    generation = make_generation("FAISS IndexFlatIP computes exact vector search [S1].", [source])
    evidence = [{"chunk_id": "chunk-1", "text": "FAISS IndexFlatIP text."}]

    stub = StubVerifier(override_verdict=ClaimVerificationVerdict.TOKEN_BUDGET_EXCEEDED)
    pipeline = ClaimVerificationPipeline(
        claim_extractor=ClaimExtractor(),
        evidence_aligner=EvidenceAligner(tokenizer=MockTokenizer()),
        nli_verifier=stub,  # type: ignore[arg-type]
    )
    result = pipeline.verify(generation, evidence)

    assert result.status == "needs_review"
    assert result.claims[0].verification.verdict == ClaimVerificationVerdict.TOKEN_BUDGET_EXCEEDED
    assert result.counts["token_budget_exceeded"] == 1


def test_pipeline_contradiction_yields_needs_review() -> None:
    source = SourceReference(
        source_id="S1",
        chunk_id="chunk-1",
        filename="faiss.pdf",
        page_number=1,
        text_snippet="Snippet",
        score=0.9,
    )
    generation = make_generation("FAISS is written in Cobol [S1].", [source])
    evidence = [{"chunk_id": "chunk-1", "text": "FAISS is written in C++."}]

    pipeline = ClaimVerificationPipeline(
        claim_extractor=ClaimExtractor(),
        evidence_aligner=EvidenceAligner(tokenizer=MockTokenizer()),
        nli_verifier=StubVerifier(override_verdict=ClaimVerificationVerdict.CONTRADICTED),  # type: ignore[arg-type]
    )
    result = pipeline.verify(generation, evidence)

    assert result.status == "needs_review"
    assert result.claims[0].verification.verdict == ClaimVerificationVerdict.CONTRADICTED
    assert result.counts["contradicted"] == 1


def test_pipeline_ordering_multiple_claims() -> None:
    sources = [
        SourceReference("S1", "c1", "f1.pdf", 1, "s1", 0.9),
        SourceReference("S2", "c2", "f2.pdf", 2, "s2", 0.9),
        SourceReference("S3", "c3", "f3.pdf", 3, "s3", 0.9),
    ]
    generation = make_generation(
        "FAISS indexes dense vectors [S1]. BM25 performs sparse lexical search [S2]. RRF fuses ranked lists [S3].",
        sources,
    )
    evidence = [
        {"chunk_id": "c1", "text": "FAISS indexes dense vectors."},
        {"chunk_id": "c2", "text": "BM25 performs sparse lexical search."},
        {"chunk_id": "c3", "text": "RRF fuses ranked lists."},
    ]

    result = make_pipeline().verify(generation, evidence)

    assert result.status == "supported"
    assert len(result.claims) == 3
    assert [c.claim.claim_id for c in result.claims] == ["claim_0_0", "claim_1_1", "claim_2_2"]
    assert result.claims[0].alignment.primary_candidate.chunk_id == "c1"
    assert result.claims[1].alignment.primary_candidate.chunk_id == "c2"
    assert result.claims[2].alignment.primary_candidate.chunk_id == "c3"
    assert all(c.verification.verdict == ClaimVerificationVerdict.SUPPORTED for c in result.claims)
