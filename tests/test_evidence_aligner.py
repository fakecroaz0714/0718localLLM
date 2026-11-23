"""Unit tests for Phase 7B.2 Evidence Aligner (src/verification/evidence_aligner.py).

Verifies deterministic evidence alignment, explicit citation mapping, uncited claim lexical search,
bounded multi-chunk bundle construction, token-budget enforcement, deduplication, and provenance tracking.
Uses isolated mock tokenizers to ensure zero weight downloads during unit testing.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.generation.prompt_builder import SourceReference
from src.retrieval.hybrid_retriever import HybridSearchResult
from src.retrieval.reranker import RerankedResult
from src.retrieval.router import (
    QueryFeatures,
    ResourceSnapshot,
    RetrievalStrategy,
    RoutedRetrievalResult,
    RoutingDecision,
)
from src.verification.claim_extractor import AtomicClaim
from src.verification.evidence_aligner import EvidenceAligner
from src.verification.models import (
    EvidenceAlignment,
    EvidenceAlignmentStatus,
    EvidenceCandidate,
)


class MockTokenizer:
    """Mock Hugging Face tokenizer simulating DistilRoBERTa token counts without downloading weights."""

    def __init__(self, model_max_length: int = 512, token_multiplier: float = 1.0) -> None:
        self.model_max_length = model_max_length
        self.token_multiplier = token_multiplier

    def __call__(self, premise: str, hypothesis: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        words = premise.split() + hypothesis.split()
        token_count = int(len(words) * self.token_multiplier) + (4 if add_special_tokens else 0)
        return {"input_ids": list(range(token_count))}

    def encode(self, premise: str, hypothesis: str, add_special_tokens: bool = True) -> list[int]:
        return self(premise, hypothesis, add_special_tokens=add_special_tokens)["input_ids"]


@pytest.fixture
def mock_tokenizer() -> MockTokenizer:
    return MockTokenizer(model_max_length=512)


@pytest.fixture
def aligner(mock_tokenizer: MockTokenizer) -> EvidenceAligner:
    return EvidenceAligner(
        tokenizer=mock_tokenizer,
        max_candidates_per_claim=3,
        min_informative_words=4,
    )


# ---------------------------------------------------------------------------
# 1. Explicit Citation Mapping
# ---------------------------------------------------------------------------


def test_align_single_chunk_explicit_citation(aligner: EvidenceAligner) -> None:
    claim = AtomicClaim(
        claim_id="claim_0",
        text="FAISS IndexFlatIP executes brute-force vector search.",
        source_citations=["S1"],
        sentence_index=0,
        claim_index=0,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS IndexFlatIP executes brute-force vector search [S1].",
    )
    raw_chunks = [
        {
            "chunk_id": "c1",
            "text": "FAISS IndexFlatIP executes exact brute-force search over dense vector embeddings.",
            "metadata": {"filename": "faiss.pdf", "page_number": 3},
            "score": 0.95,
        }
    ]
    source_refs = [
        SourceReference(
            source_id="S1",
            chunk_id="c1",
            filename="faiss.pdf",
            page_number=3,
            text_snippet="FAISS IndexFlatIP executes exact brute-force search",
            score=0.95,
        )
    ]

    alignment = aligner.align_claim(claim, raw_chunks, source_refs)

    assert isinstance(alignment, EvidenceAlignment)
    assert alignment.claim_id == "claim_0"
    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.has_evidence is True
    assert alignment.alignment_method == "explicit_citation"
    assert len(alignment.candidates) == 1

    cand = alignment.candidates[0]
    assert cand.chunk_id == "c1"
    assert cand.source_id == "S1"
    assert cand.document_id == "faiss_paper.pdf" or cand.document_id == "faiss.pdf"
    assert cand.page_number == 3
    assert cand.relevance_score == 0.95
    assert alignment.bundle is None  # Single chunk does not form multi-chunk bundle


def test_align_multiple_chunks_explicit_citations(aligner: EvidenceAligner) -> None:
    claim = AtomicClaim(
        claim_id="claim_1",
        text="FAISS computes inner product and BM25 performs lexical ranking.",
        source_citations=["S1", "S2"],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS computes inner product and BM25 performs lexical ranking [S1, S2].",
    )
    raw_chunks = [
        {"chunk_id": "c1", "text": "FAISS computes inner product for similarity search."},
        {"chunk_id": "c2", "text": "BM25 performs lexical term frequency ranking."},
    ]
    source_refs = [
        SourceReference(source_id="S1", chunk_id="c1", filename="faiss.pdf", page_number=1, text_snippet=""),
        SourceReference(source_id="S2", chunk_id="c2", filename="bm25.pdf", page_number=2, text_snippet=""),
    ]

    alignment = aligner.align_claim(claim, raw_chunks, source_refs)

    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert len(alignment.candidates) == 2
    assert alignment.candidate_chunk_ids == ["c1", "c2"]
    assert alignment.bundle is not None
    assert alignment.bundle.candidate_count == 2
    assert alignment.bundle.chunk_ids == ["c1", "c2"]
    assert "Evidence [S1]:" in alignment.bundle.combined_text
    assert "Evidence [S2]:" in alignment.bundle.combined_text
    assert alignment.bundle.is_truncated is False


# ---------------------------------------------------------------------------
# 2. Uncited Claims Lexical Alignment
# ---------------------------------------------------------------------------


def test_align_uncited_claim_matches_relevant_chunk(aligner: EvidenceAligner) -> None:
    claim = AtomicClaim(
        claim_id="claim_2",
        text="Unified memory allows CPU and GPU to share physical RAM on Apple Silicon.",
        source_citations=[],  # Uncited claim!
        sentence_index=0,
        claim_index=2,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="Unified memory allows CPU and GPU to share physical RAM on Apple Silicon.",
    )
    raw_chunks = [
        {
            "chunk_id": "c_faiss",
            "text": "FAISS provides GPU accelerated k-means clustering.",
            "score": 0.5,
        },
        {
            "chunk_id": "c_apple",
            "text": (
                "Apple Silicon unified memory architecture eliminates PCIe transfers, "
                "sharing physical RAM between CPU and GPU."
            ),
            "score": 0.8,
        },
    ]

    alignment = aligner.align_claim(claim, raw_chunks)

    # Must NOT assume uncited claim has no evidence
    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.alignment_method == "lexical_retrieval"
    assert len(alignment.candidates) == 1
    assert alignment.primary_candidate.chunk_id == "c_apple"


def test_align_uncited_claim_irrelevant_evidence_returns_no_relevant_evidence(
    aligner: EvidenceAligner,
) -> None:
    claim = AtomicClaim(
        claim_id="claim_3",
        text="Quantum entanglement enables quantum teleportation protocols.",
        source_citations=[],
        sentence_index=0,
        claim_index=3,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="Quantum entanglement enables quantum teleportation protocols.",
    )
    raw_chunks = [
        {"chunk_id": "c1", "text": "FAISS IndexFlatIP computes exact inner product."},
        {"chunk_id": "c2", "text": "BM25 uses inverted document frequencies."},
    ]

    alignment = aligner.align_claim(claim, raw_chunks)

    # When no semantic scores are present in pool and lexical search misses, status is UNCERTAIN_ALIGNMENT
    assert alignment.status == EvidenceAlignmentStatus.UNCERTAIN_ALIGNMENT
    assert alignment.has_evidence is False
    assert len(alignment.candidates) == 0
    assert "No lexical overlap found and no semantic retrieval scores available" in alignment.reason


def test_align_empty_evidence_pool_returns_no_relevant_evidence(aligner: EvidenceAligner) -> None:
    claim = AtomicClaim(
        claim_id="claim_4",
        text="FAISS is efficient.",
        source_citations=["S1"],
        sentence_index=0,
        claim_index=4,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS is efficient [S1].",
    )

    alignment = aligner.align_claim(claim, [])

    assert alignment.status == EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE
    assert alignment.has_evidence is False
    assert len(alignment.candidates) == 0
    assert "No evidence chunks were supplied in the local retrieval pool" in alignment.reason
    assert alignment.metadata.get("pool_size") == 0


# ---------------------------------------------------------------------------
# 3. Context Sufficiency & Truncated Evidence
# ---------------------------------------------------------------------------


def test_align_incomplete_context_classified_as_insufficient_context(aligner: EvidenceAligner) -> None:
    claim = AtomicClaim(
        claim_id="claim_5",
        text="FAISS supports dense vectors.",
        source_citations=["S1"],
        sentence_index=0,
        claim_index=5,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS supports dense vectors [S1].",
    )
    # Only 2 words: below min_informative_words (4)
    raw_chunks = [{"chunk_id": "c1", "text": "FAISS vectors."}]
    source_refs = [
        SourceReference(source_id="S1", chunk_id="c1", filename="f.pdf", page_number=1, text_snippet="")
    ]

    alignment = aligner.align_claim(claim, raw_chunks, source_refs)

    assert alignment.status == EvidenceAlignmentStatus.INSUFFICIENT_CONTEXT
    assert "minimum informative threshold" in alignment.reason
    assert alignment.bundle is None


# ---------------------------------------------------------------------------
# 4. Duplicate Chunks & Deduplication
# ---------------------------------------------------------------------------


def test_align_deduplicates_duplicate_chunks_in_pool(aligner: EvidenceAligner) -> None:
    claim = AtomicClaim(
        claim_id="claim_6",
        text="FAISS provides vector search.",
        source_citations=["S1"],
        sentence_index=0,
        claim_index=6,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS provides vector search [S1].",
    )
    # Duplicate chunk_id 'c1' with different scores
    raw_chunks = [
        {"chunk_id": "c1", "text": "FAISS provides vector similarity search.", "score": 0.4},
        {"chunk_id": "c1", "text": "FAISS provides vector similarity search.", "score": 0.9},
    ]
    source_refs = [
        SourceReference(source_id="S1", chunk_id="c1", filename="f.pdf", page_number=1, text_snippet="")
    ]

    alignment = aligner.align_claim(claim, raw_chunks, source_refs)

    assert len(alignment.candidates) == 1
    # Retains higher score
    assert alignment.candidates[0].relevance_score == 0.9


# ---------------------------------------------------------------------------
# 5. Deterministic Ordering & Tie-Breaking
# ---------------------------------------------------------------------------


def test_align_deterministic_tie_breaking_by_chunk_id(aligner: EvidenceAligner) -> None:
    claim = AtomicClaim(
        claim_id="claim_7",
        text="FAISS IndexFlatIP similarity search.",
        source_citations=[],
        sentence_index=0,
        claim_index=7,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS IndexFlatIP similarity search.",
    )
    # Both chunks have identical lexical overlap and scores
    raw_chunks = [
        {"chunk_id": "chunk_z", "text": "FAISS IndexFlatIP similarity search.", "score": 0.8},
        {"chunk_id": "chunk_a", "text": "FAISS IndexFlatIP similarity search.", "score": 0.8},
    ]

    alignment = aligner.align_claim(claim, raw_chunks)

    assert len(alignment.candidates) == 2
    # chunk_a must precede chunk_z alphabetically as tie-breaker
    assert alignment.candidates[0].chunk_id == "chunk_a"
    assert alignment.candidates[1].chunk_id == "chunk_z"


# ---------------------------------------------------------------------------
# 6. Token Budget & Multi-Chunk Bundle Safety
# ---------------------------------------------------------------------------


def test_align_multi_chunk_bundle_token_budget_boundary() -> None:
    # Set tight max sequence budget: 35 tokens
    tight_tokenizer = MockTokenizer(model_max_length=35, token_multiplier=1.0)
    tight_aligner = EvidenceAligner(tokenizer=tight_tokenizer, max_candidates_per_claim=3)

    claim = AtomicClaim(
        claim_id="claim_8",
        text="FAISS computes inner product similarity.",
        source_citations=["S1", "S2", "S3"],
        sentence_index=0,
        claim_index=8,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS computes inner product similarity [S1, S2, S3].",
    )
    # Chunk 1: ~10 words; Chunk 2: ~10 words; Chunk 3: ~15 words
    raw_chunks = [
        {"chunk_id": "c1", "text": "FAISS computes exact inner product on vector sets."},
        {"chunk_id": "c2", "text": "Dense vectors are L2-normalized for cosine similarity."},
        {"chunk_id": "c3", "text": "Additional detailed third paragraph that exceeds sequence token capacity."},
    ]
    source_refs = [
        SourceReference(source_id="S1", chunk_id="c1", filename="f1.pdf", page_number=1, text_snippet=""),
        SourceReference(source_id="S2", chunk_id="c2", filename="f2.pdf", page_number=2, text_snippet=""),
        SourceReference(source_id="S3", chunk_id="c3", filename="f3.pdf", page_number=3, text_snippet=""),
    ]

    alignment = tight_aligner.align_claim(claim, raw_chunks, source_refs)

    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert len(alignment.candidates) == 3
    assert alignment.bundle is not None
    # Bundle bounded to 2 candidates; 3rd candidate excluded due to budget
    assert alignment.bundle.candidate_count == 2
    assert alignment.bundle.chunk_ids == ["c1", "c2"]
    assert alignment.bundle.is_truncated is True
    # 3rd candidate is still accessible in alignment.candidates
    assert alignment.candidates[2].chunk_id == "c3"


def test_align_single_chunk_exceeds_budget_without_truncation() -> None:
    # Extremely small budget where candidate 1 alone cannot fit
    tiny_tokenizer = MockTokenizer(model_max_length=15, token_multiplier=1.0)
    tiny_aligner = EvidenceAligner(tokenizer=tiny_tokenizer)

    claim = AtomicClaim(
        claim_id="claim_9",
        text="FAISS provides dense search.",
        source_citations=["S1"],
        sentence_index=0,
        claim_index=9,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS provides dense search [S1].",
    )
    # 25 words: clearly exceeds 15 tokens
    raw_chunks = [
        {
            "chunk_id": "c1",
            "text": (
                "This is a very long academic passage containing thirty words that cannot "
                "fit into the tiny token limit of fifteen tokens."
            ),
        }
    ]
    source_refs = [
        SourceReference(source_id="S1", chunk_id="c1", filename="f1.pdf", page_number=1, text_snippet="")
    ]

    alignment = tiny_aligner.align_claim(claim, raw_chunks, source_refs)

    # Must NOT silently truncate
    assert alignment.bundle is None
    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert len(alignment.candidates) == 1


# ---------------------------------------------------------------------------
# 7. Fallback Token Estimator & Missing Tokenizer
# ---------------------------------------------------------------------------


def test_align_fallback_token_estimator(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate transformers.AutoTokenizer raising RuntimeError to test offline fallback immediately
    import transformers

    def _mock_from_pretrained(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Simulated offline tokenizer failure")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _mock_from_pretrained)

    fallback_aligner = EvidenceAligner(
        model_name="mock-offline-model",
        tokenizer=None,
    )
    claim = AtomicClaim(
        claim_id="claim_10",
        text="FAISS is fast.",
        source_citations=["S1", "S2"],
        sentence_index=0,
        claim_index=10,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS is fast [S1, S2].",
    )
    raw_chunks = [
        {"chunk_id": "c1", "text": "FAISS provides fast similarity search over embeddings."},
        {"chunk_id": "c2", "text": "BM25 provides lexical term matching over documents."},
    ]
    source_refs = [
        SourceReference(source_id="S1", chunk_id="c1", filename="f1.pdf", page_number=1, text_snippet=""),
        SourceReference(source_id="S2", chunk_id="c2", filename="f2.pdf", page_number=2, text_snippet=""),
    ]

    alignment = fallback_aligner.align_claim(claim, raw_chunks, source_refs)

    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.bundle is not None
    assert alignment.bundle.total_tokens > 0


# ---------------------------------------------------------------------------
# 8. Heterogeneous Retrieval Result Types & Router Integration
# ---------------------------------------------------------------------------


def test_align_with_heterogeneous_retrieval_result_objects(aligner: EvidenceAligner) -> None:
    claim = AtomicClaim(
        claim_id="claim_11",
        text="Cross-encoder reranking achieves high precision.",
        source_citations=["S1"],
        sentence_index=0,
        claim_index=11,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="Cross-encoder reranking achieves high precision [S1].",
    )
    rerank_result = RerankedResult(
        chunk_id="c_rerank",
        rerank_score=3.5,
        rrf_score=0.016,
        text="Cross-encoder reranking performs joint cross-attention for high precision.",
        metadata={"filename": "reranker.pdf", "page_number": 4},
    )
    hybrid_result = HybridSearchResult(
        chunk_id="c_hybrid",
        score=0.015,
        text="Hybrid retrieval combines BM25 and vector search.",
        metadata={"filename": "hybrid.pdf", "page_number": 1},
    )
    source_refs = [
        SourceReference(source_id="S1", chunk_id="c_rerank", filename="reranker.pdf", page_number=4, text_snippet="")
    ]

    alignment = aligner.align_claim(claim, [rerank_result, hybrid_result], source_refs)

    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.primary_candidate.chunk_id == "c_rerank"
    assert alignment.primary_candidate.score_type == "rerank"
    # Sigmoid of 3.5 ~ 0.9707
    assert 0.90 <= (alignment.primary_candidate.relevance_score or 0.0) <= 1.0


def test_align_with_routed_retrieval_result(aligner: EvidenceAligner) -> None:
    claim = AtomicClaim(
        claim_id="claim_12",
        text="BM25 is a lexical search algorithm.",
        source_citations=[],
        sentence_index=0,
        claim_index=12,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="BM25 is a lexical search algorithm.",
    )
    chunk = HybridSearchResult(
        chunk_id="c_bm25",
        score=0.012,
        text="BM25 is a lexical search algorithm based on term frequencies.",
        metadata={"filename": "bm25.pdf", "page_number": 1},
    )
    routed = RoutedRetrievalResult(
        query="What is BM25?",
        strategy=RetrievalStrategy.HYBRID,
        decision=RoutingDecision(
            selected_strategy=RetrievalStrategy.HYBRID,
            initial_strategy=RetrievalStrategy.HYBRID,
            is_fallback=False,
            fallback_reason=None,
            reason="Hybrid search selected",
            query_features=QueryFeatures(
                raw_query="What is BM25?",
                char_length=13,
                token_count=3,
                technical_token_count=1,
                has_code_syntax=False,
                has_version_number=False,
                has_question_pattern=True,
                exact_term_ratio=0.33,
                is_exact_lookup=False,
                is_conceptual=True,
            ),
            resource_snapshot=ResourceSnapshot(process_rss_mb=200.0),
        ),
        results=[chunk],
        retrieval_latency_ms=10.0,
        rerank_latency_ms=0.0,
        total_latency_ms=10.0,
    )

    alignment = aligner.align_claim(claim, routed)

    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.primary_candidate.chunk_id == "c_bm25"


# ---------------------------------------------------------------------------
# 9. Batch align_all Processing & Malformed Inputs
# ---------------------------------------------------------------------------


def test_align_all_batch_processing(aligner: EvidenceAligner) -> None:
    claims = [
        AtomicClaim(
            claim_id="c0",
            text="FAISS supports dense retrieval.",
            source_citations=["S1"],
            sentence_index=0,
            claim_index=0,
            is_verifiable=True,
            extraction_method="atomic_sentence",
            original_sentence="FAISS supports dense retrieval [S1].",
        ),
        AtomicClaim(
            claim_id="c1",
            text="BM25 supports sparse retrieval.",
            source_citations=["S2"],
            sentence_index=1,
            claim_index=1,
            is_verifiable=True,
            extraction_method="atomic_sentence",
            original_sentence="BM25 supports sparse retrieval [S2].",
        ),
    ]
    raw_chunks = [
        {"chunk_id": "c_faiss", "text": "FAISS supports dense similarity search."},
        {"chunk_id": "c_bm25", "text": "BM25 supports sparse keyword search."},
    ]
    source_refs = [
        SourceReference(source_id="S1", chunk_id="c_faiss", filename="f.pdf", page_number=1, text_snippet=""),
        SourceReference(source_id="S2", chunk_id="c_bm25", filename="b.pdf", page_number=1, text_snippet=""),
    ]

    alignments = aligner.align_all(claims, raw_chunks, source_refs)

    assert len(alignments) == 2
    assert alignments[0].claim_id == "c0"
    assert alignments[0].primary_candidate.chunk_id == "c_faiss"
    assert alignments[1].claim_id == "c1"
    assert alignments[1].primary_candidate.chunk_id == "c_bm25"


def test_align_malformed_inputs_raise(aligner: EvidenceAligner) -> None:
    with pytest.raises(TypeError, match="claim must be an AtomicClaim"):
        aligner.align_claim("not_an_atomic_claim", [])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="claims must be a list"):
        aligner.align_all("not_a_list", [])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="evidence_pool must be list or RoutedRetrievalResult"):
        aligner.align_claim(
            AtomicClaim(
                claim_id="c",
                text="Text",
                source_citations=[],
                sentence_index=0,
                claim_index=0,
                is_verifiable=True,
                extraction_method="atomic_sentence",
                original_sentence="Text",
            ),
            12345,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 10. Audit Requirements: Exact 512 Boundary & Over-Limit Token Checking
# ---------------------------------------------------------------------------


def test_align_exact_512_boundary_and_513_over_limit() -> None:
    """Test boundary condition: exactly at limit (512) vs one-token over limit (513)."""

    class BoundaryMockTokenizer:
        def __init__(self) -> None:
            self.model_max_length = 512

        def __call__(self, premise: str, hypothesis: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
            # If premise contains "chunk_two", simulate exactly 512 tokens
            # If premise contains "chunk_three", simulate 513 tokens
            if "chunk_three" in premise:
                return {"input_ids": list(range(513))}
            elif "chunk_two" in premise:
                return {"input_ids": list(range(512))}
            else:
                return {"input_ids": list(range(200))}

        def encode(self, premise: str, hypothesis: str, add_special_tokens: bool = True) -> list[int]:
            return self(premise, hypothesis, add_special_tokens=add_special_tokens)["input_ids"]

    boundary_aligner = EvidenceAligner(
        tokenizer=BoundaryMockTokenizer(),
        max_candidates_per_claim=3,
        min_informative_words=4,
    )

    claim = AtomicClaim(
        claim_id="claim_boundary",
        text="Dense and sparse retrieval fusion.",
        source_citations=["S1", "S2", "S3"],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="Dense and sparse retrieval fusion [S1, S2, S3].",
    )

    raw_chunks = [
        {"chunk_id": "c1", "text": "chunk_one text describing dense search.", "score": 0.9},
        {"chunk_id": "c2", "text": "chunk_two text describing sparse search.", "score": 0.8},
        {"chunk_id": "c3", "text": "chunk_three text describing fusion methods.", "score": 0.7},
    ]
    source_refs = [
        SourceReference(source_id="S1", chunk_id="c1", filename="a.pdf", page_number=1, text_snippet=""),
        SourceReference(source_id="S2", chunk_id="c2", filename="b.pdf", page_number=1, text_snippet=""),
        SourceReference(source_id="S3", chunk_id="c3", filename="c.pdf", page_number=1, text_snippet=""),
    ]

    alignment = boundary_aligner.align_claim(claim, raw_chunks, source_refs)

    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    # All 3 candidates remain accessible in alignment.candidates
    assert len(alignment.candidates) == 3
    assert alignment.bundle is not None
    # Candidate 1 and 2 fitted at exactly 512 tokens
    assert len(alignment.bundle.candidates) == 2
    assert alignment.bundle.chunk_ids == ["c1", "c2"]
    assert alignment.bundle.total_tokens == 512
    assert alignment.bundle.pair_token_count == 512
    # Candidate 3 triggered 513 tokens (1 token over limit), so it was omitted and bundle is marked truncated
    assert alignment.bundle.is_truncated is True
    assert alignment.bundle.is_nli_ready is True
    assert alignment.is_nli_ready is True


# ---------------------------------------------------------------------------
# 11. Audit Requirements: Tokenizer Fallback Safety and Recovery
# ---------------------------------------------------------------------------


def test_align_missing_tokenizer_and_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """If real tokenizer is unavailable, token budget validation is recorded as unavailable

    and bundle is NEVER marked NLI-ready. After recovery, verification succeeds.
    """
    import transformers

    def _failing_from_pretrained(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Network offline: cannot download tokenizer")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _failing_from_pretrained)

    aligner_offline = EvidenceAligner(
        model_name="unloaded-offline-model",
        tokenizer=None,
    )
    assert aligner_offline.is_tokenizer_available() is False

    claim = AtomicClaim(
        claim_id="claim_offline",
        text="FAISS vector search performance.",
        source_citations=["S1", "S2"],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS vector search performance [S1, S2].",
    )
    raw_chunks = [
        {"chunk_id": "c1", "text": "FAISS provides fast similarity search over high-dimensional vectors."},
        {"chunk_id": "c2", "text": "Vector indexes achieve sub-millisecond query latency."},
    ]
    source_refs = [
        SourceReference(source_id="S1", chunk_id="c1", filename="f1.pdf", page_number=1, text_snippet=""),
        SourceReference(source_id="S2", chunk_id="c2", filename="f2.pdf", page_number=1, text_snippet=""),
    ]

    # Offline align call
    alignment_offline = aligner_offline.align_claim(claim, raw_chunks, source_refs)
    assert alignment_offline.status == EvidenceAlignmentStatus.MATCHED
    assert alignment_offline.bundle is not None
    # Crucial safety invariants:
    assert alignment_offline.bundle.is_token_verified is False
    assert alignment_offline.bundle.is_nli_ready is False
    assert alignment_offline.bundle.pair_token_count is None
    assert alignment_offline.bundle.estimated_tokens is not None
    assert alignment_offline.is_nli_ready is False
    assert alignment_offline.metadata["token_verification_status"] == "unavailable"

    # Test recovery: Inject valid tokenizer
    aligner_offline.set_tokenizer(MockTokenizer(model_max_length=512))
    assert aligner_offline.is_tokenizer_available() is True

    # Re-run alignment after recovery
    alignment_recovered = aligner_offline.align_claim(claim, raw_chunks, source_refs)
    assert alignment_recovered.bundle is not None
    assert alignment_recovered.bundle.is_token_verified is True
    assert alignment_recovered.bundle.is_nli_ready is True
    assert alignment_recovered.bundle.pair_token_count is not None
    assert alignment_recovered.bundle.estimated_tokens is None
    assert alignment_recovered.is_nli_ready is True
    assert alignment_recovered.metadata["token_verification_status"] == "verified"


# ---------------------------------------------------------------------------
# 12. Audit Requirements: Retrieval Score Comparability
# ---------------------------------------------------------------------------


def test_align_retrieval_score_comparability_different_magnitudes(aligner: EvidenceAligner) -> None:
    """Never allow large raw score magnitudes (e.g. BM25=50.0) to outrank high-precision stages (rerank=2.5)."""
    claim = AtomicClaim(
        claim_id="claim_score_comp",
        text="Cross-encoder reranking achieves superior accuracy.",
        source_citations=[],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="Cross-encoder reranking achieves superior accuracy.",
    )

    # Chunks with wildly different raw score magnitudes
    # chunk_bm25: raw BM25 score of 55.0
    # chunk_rerank: raw Cross-Encoder logit of 2.5
    raw_chunks = [
        {
            "chunk_id": "chunk_bm25",
            "text": "Cross-encoder reranking achieves superior accuracy with lexical BM25.",
            "score": 55.0,
            "score_type": "bm25",
        },
        {
            "chunk_id": "chunk_rerank",
            "text": "Cross-encoder reranking achieves superior accuracy with cross-attention.",
            "score": 2.5,
            "rerank_score": 2.5,
            "score_type": "rerank",
        },
    ]

    alignment = aligner.align_claim(claim, raw_chunks)

    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    # Cross-encoder candidate must rank FIRST despite having smaller raw score (2.5 < 55.0)
    assert alignment.primary_candidate.chunk_id == "chunk_rerank"
    assert alignment.primary_candidate.score_type == "rerank"

    # Test Deduplication: If the same chunk appears as BM25 (raw=60.0) and Rerank (raw=1.8)
    duplicate_pool = [
        {"chunk_id": "c_same", "text": "Sample text for chunk.", "score": 60.0, "score_type": "bm25"},
        {
            "chunk_id": "c_same",
            "text": "Sample text for chunk.",
            "score": 1.8,
            "rerank_score": 1.8,
            "score_type": "rerank",
        },
    ]
    standardized = aligner._standardize_evidence_pool(duplicate_pool)
    assert len(standardized) == 1
    # Must retain rerank candidate, not BM25 candidate
    assert standardized["c_same"].score_type == "rerank"
    assert standardized["c_same"].raw_score == 1.8


# ---------------------------------------------------------------------------
# 13. Audit Requirements: Lexical Alignment Threshold Scenarios
# ---------------------------------------------------------------------------


def test_lexical_alignment_short_claims(aligner: EvidenceAligner) -> None:
    """Very short claims must match on high-salience terms, not generic words."""
    short_claim = AtomicClaim(
        claim_id="sc1",
        text="FAISS is fast.",
        source_citations=[],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS is fast.",
    )
    pool = [
        {"chunk_id": "c_faiss", "text": "FAISS provides fast vector indexing."},
        {"chunk_id": "c_unrelated", "text": "The fast cheetah runs across the plain."},
    ]
    alignment = aligner.align_claim(short_claim, pool)
    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    # Must align with FAISS, not the generic cheetah chunk
    assert alignment.primary_candidate.chunk_id == "c_faiss"


def test_lexical_alignment_technical_identifiers(aligner: EvidenceAligner) -> None:
    """Technical identifiers like M4, 4096, RRF must trigger high-salience matching."""
    tech_claim = AtomicClaim(
        claim_id="tc1",
        text="The M4 processor uses unified memory architecture.",
        source_citations=[],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="The M4 processor uses unified memory architecture.",
    )
    pool = [
        {"chunk_id": "c_m4", "text": "Apple Silicon M4 shares memory between CPU and GPU."},
        {"chunk_id": "c_other", "text": "General computer architecture and processor design."},
    ]
    alignment = aligner.align_claim(tech_claim, pool)
    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.primary_candidate.chunk_id == "c_m4"


def test_lexical_alignment_numerical_claims(aligner: EvidenceAligner) -> None:
    """Numerical claims must prioritize chunks containing matching numerical values."""
    num_claim = AtomicClaim(
        claim_id="nc1",
        text="The model context window is 4096 tokens.",
        source_citations=[],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="The model context window is 4096 tokens.",
    )
    pool = [
        {"chunk_id": "c_4096", "text": "Inference context window is configured to 4096 tokens."},
        {"chunk_id": "c_pixel", "text": "High resolution display has 4096 pixels horizontal width."},
    ]
    alignment = aligner.align_claim(num_claim, pool)
    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.primary_candidate.chunk_id == "c_4096"


def test_lexical_alignment_negation_candidate_preservation(aligner: EvidenceAligner) -> None:
    """Evidence chunks with opposing polarity must be aligned so NLI can detect contradictions."""
    neg_claim = AtomicClaim(
        claim_id="neg1",
        text="FAISS does not provide GPU acceleration.",
        source_citations=[],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS does not provide GPU acceleration.",
    )
    pool = [
        {"chunk_id": "c_gpu", "text": "FAISS provides full GPU acceleration for dense indexing."},
    ]
    alignment = aligner.align_claim(neg_claim, pool)
    # The chunk talking about FAISS GPU acceleration MUST be aligned so the NLI verifier can test contradiction
    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.primary_candidate.chunk_id == "c_gpu"


def test_lexical_alignment_common_words_unrelated_meanings(aligner: EvidenceAligner) -> None:
    """Claims with common words must not align with unrelated topics sharing generic words."""
    pipe_claim = AtomicClaim(
        claim_id="pipe1",
        text="The software pipeline processes incoming feature tensors.",
        source_citations=[],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="The software pipeline processes incoming feature tensors.",
    )
    unrelated_pool = [
        {"chunk_id": "c_water", "text": "The metal water pipeline was constructed through the valley."},
    ]
    alignment = aligner.align_claim(pipe_claim, unrelated_pool)
    # Only 1 word ("pipeline") matches, which fails the conservative threshold, and no semantic scores exist
    assert alignment.status == EvidenceAlignmentStatus.UNCERTAIN_ALIGNMENT
    assert alignment.has_evidence is False


def test_lexical_alignment_paraphrase_with_semantic_fallback(aligner: EvidenceAligner) -> None:
    """Paraphrased claim with 0 vocabulary overlap falls back to existing semantic retrieval scores."""
    paraphrase_claim = AtomicClaim(
        claim_id="para1",
        text="Cross-encoders evaluate premise and hypothesis jointly.",
        source_citations=[],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="Cross-encoders evaluate premise and hypothesis jointly.",
    )
    # Evidence says the same thing with 0 vocabulary overlap, but has reranker semantic score
    rerank_result = RerankedResult(
        chunk_id="c_para",
        rerank_score=3.8,
        rrf_score=0.016,
        text="Joint cross-attention is computed simultaneously across both input sequences.",
        metadata={"filename": "models.pdf", "page_number": 2},
    )
    alignment = aligner.align_claim(paraphrase_claim, [rerank_result])

    # Must NOT assume claim is unsupported! Falls back to semantic candidate discovery
    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.alignment_method == "semantic_fallback"
    assert alignment.has_evidence is True
    assert alignment.primary_candidate.chunk_id == "c_para"
    assert alignment.primary_candidate.score_type == "rerank"
    assert alignment.primary_candidate.document_id == "models.pdf"
    assert alignment.primary_candidate.page_number == 2


def test_lexical_alignment_paraphrase_without_semantic_scores(aligner: EvidenceAligner) -> None:
    """Paraphrased claim with 0 lexical overlap and no semantic scores returns UNCERTAIN_ALIGNMENT."""
    paraphrase_claim = AtomicClaim(
        claim_id="para2",
        text="Cross-encoders evaluate premise and hypothesis jointly.",
        source_citations=[],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="Cross-encoders evaluate premise and hypothesis jointly.",
    )
    # Pool only has BM25 chunk (no semantic cross-encoder or dense scores)
    bm25_pool = [
        {
            "chunk_id": "c_bm25_only",
            "text": "Joint cross-attention is computed simultaneously across both input sequences.",
            "score": 15.0,
            "score_type": "bm25",
        }
    ]
    alignment = aligner.align_claim(paraphrase_claim, bm25_pool)

    # Must distinguish alignment uncertainty from proof of corpus-wide evidence absence
    assert alignment.status == EvidenceAlignmentStatus.UNCERTAIN_ALIGNMENT
    assert alignment.alignment_method == "none"
    assert alignment.has_evidence is False
    assert "No lexical overlap found and no semantic retrieval scores available" in alignment.reason


def test_align_bm25_rank1_vs_reranker_rank3_precedence(aligner: EvidenceAligner) -> None:
    """A BM25 rank-1 result must NOT outrank a high-precision reranker rank-3 result."""
    bm25_cand = EvidenceCandidate(
        chunk_id="c_bm25",
        text="BM25 keyword search result for query.",
        source_id="S1",
        document_id="bm25.pdf",
        page_number=1,
        retrieval_rank=1,
        raw_score=48.5,
        relevance_score=0.8291,
        score_type="bm25",
    )
    rerank_cand = EvidenceCandidate(
        chunk_id="c_rerank",
        text="Cross-encoder joint attention reranked result.",
        source_id="S2",
        document_id="reranker.pdf",
        page_number=3,
        retrieval_rank=3,
        raw_score=2.1,
        relevance_score=0.8909,
        score_type="rerank",
    )

    ranked = aligner._rank_candidates([bm25_cand, rerank_cand])

    # Reranker rank-3 (priority 1) MUST come before BM25 rank-1 (priority 4)
    assert ranked[0].chunk_id == "c_rerank"
    assert ranked[0].score_type == "rerank"
    assert ranked[0].retrieval_rank == 3
    assert ranked[1].chunk_id == "c_bm25"
    assert ranked[1].score_type == "bm25"
    assert ranked[1].retrieval_rank == 1


def test_align_candidates_from_different_retrieval_sources(aligner: EvidenceAligner) -> None:
    """Ensure ordering strictly matches model stage hierarchy: rerank > rrf > cosine > bm25."""
    c_rerank = EvidenceCandidate(
        chunk_id="c_rerank", text="Reranked text", retrieval_rank=2, relevance_score=0.90, score_type="rerank"
    )
    c_rrf = EvidenceCandidate(
        chunk_id="c_rrf", text="RRF fused text", retrieval_rank=1, relevance_score=0.61, score_type="rrf"
    )
    c_dense = EvidenceCandidate(
        chunk_id="c_dense", text="Dense text", retrieval_rank=1, relevance_score=0.85, score_type="cosine"
    )
    c_bm25 = EvidenceCandidate(
        chunk_id="c_bm25", text="BM25 text", retrieval_rank=1, relevance_score=0.83, score_type="bm25"
    )

    ranked = aligner._rank_candidates([c_bm25, c_dense, c_rrf, c_rerank])

    assert [c.chunk_id for c in ranked] == ["c_rerank", "c_rrf", "c_dense", "c_bm25"]
    assert [c.score_type for c in ranked] == ["rerank", "rrf", "cosine", "bm25"]


# ---------------------------------------------------------------------------
# 11. Unified Ranking, Deduplication Consistency & Semantic Fallback (Audit 3)
# ---------------------------------------------------------------------------


def test_ranking_rank1_reranker_beats_rank3_reranker_with_higher_score(
    aligner: EvidenceAligner,
) -> None:
    """Within the same model stage, retrieval rank strictly precedes relevance score."""
    cand_r1 = EvidenceCandidate(
        chunk_id="c_r1",
        text="Rank 1 cross-encoder result with lower score.",
        retrieval_rank=1,
        relevance_score=0.45,
        score_type="rerank",
    )
    cand_r3 = EvidenceCandidate(
        chunk_id="c_r3",
        text="Rank 3 cross-encoder result with higher score.",
        retrieval_rank=3,
        relevance_score=0.95,
        score_type="rerank",
    )

    ranked = aligner._rank_candidates([cand_r3, cand_r1])

    # Rank 1 must beat Rank 3 despite 0.45 < 0.95
    assert ranked[0].chunk_id == "c_r1"
    assert ranked[0].retrieval_rank == 1
    assert ranked[1].chunk_id == "c_r3"
    assert ranked[1].retrieval_rank == 3


def test_duplicate_selection_and_final_ranking_consistency(
    aligner: EvidenceAligner,
) -> None:
    """Duplicate selection in _standardize_evidence_pool and final ranking select the same winner."""
    cand1 = EvidenceCandidate(
        chunk_id="chunk_dup",
        text="Candidate version 1 with rank 1.",
        retrieval_rank=1,
        relevance_score=0.50,
        score_type="rerank",
    )
    cand2 = EvidenceCandidate(
        chunk_id="chunk_dup",
        text="Candidate version 2 with rank 2 and higher score.",
        retrieval_rank=2,
        relevance_score=0.85,
        score_type="rerank",
    )

    # In duplicate resolution:
    pool = aligner._standardize_evidence_pool([cand2, cand1])
    assert "chunk_dup" in pool
    assert pool["chunk_dup"] == cand1
    assert pool["chunk_dup"].retrieval_rank == 1

    # In final ranking:
    ranked = aligner._rank_candidates([cand2, cand1])
    assert ranked[0] == cand1
    assert ranked[0].retrieval_rank == 1


def test_ranking_and_deduplication_input_order_invariance(
    aligner: EvidenceAligner,
) -> None:
    """Result of deduplication and candidate ranking is strictly invariant to input permutation."""
    cand1 = EvidenceCandidate(
        chunk_id="chunk_dup",
        text="Version 1",
        retrieval_rank=1,
        relevance_score=0.50,
        score_type="rerank",
    )
    cand2 = EvidenceCandidate(
        chunk_id="chunk_dup",
        text="Version 2",
        retrieval_rank=3,
        relevance_score=0.90,
        score_type="rerank",
    )

    # Deduplication invariance
    pool_fwd = aligner._standardize_evidence_pool([cand1, cand2])
    pool_rev = aligner._standardize_evidence_pool([cand2, cand1])
    assert pool_fwd["chunk_dup"] == pool_rev["chunk_dup"] == cand1

    # Ranking invariance
    ranked_fwd = aligner._rank_candidates([cand1, cand2])
    ranked_rev = aligner._rank_candidates([cand2, cand1])
    assert ranked_fwd == ranked_rev == [cand1, cand2]


def test_ranking_negative_cross_encoder_logits(
    aligner: EvidenceAligner,
) -> None:
    """Legitimate negative cross-encoder logits are sorted correctly without sign distortion."""
    c_neg1 = EvidenceCandidate(
        chunk_id="c_neg1",
        text="Negative logit candidate higher (-1.5)",
        retrieval_rank=None,
        raw_score=-1.5,
        relevance_score=None,
        score_type="rerank",
    )
    c_neg2 = EvidenceCandidate(
        chunk_id="c_neg2",
        text="Negative logit candidate lower (-4.0)",
        retrieval_rank=None,
        raw_score=-4.0,
        relevance_score=None,
        score_type="rerank",
    )
    c_missing = EvidenceCandidate(
        chunk_id="c_missing",
        text="Missing score candidate",
        retrieval_rank=None,
        raw_score=None,
        relevance_score=None,
        score_type="rerank",
    )

    ranked = aligner._rank_candidates([c_neg2, c_missing, c_neg1])

    # -1.5 is a higher logit than -4.0; known scores beat missing scores
    assert [c.chunk_id for c in ranked] == ["c_neg1", "c_neg2", "c_missing"]


def test_semantic_fallback_rrf_with_dense_contribution(
    aligner: EvidenceAligner,
) -> None:
    """RRF candidate with proven dense retrieval contribution qualifies for semantic fallback."""
    paraphrase_claim = AtomicClaim(
        claim_id="rrf_p1",
        text="Vector embeddings preserve semantic similarities between documents.",
        source_citations=[],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="Vector embeddings preserve semantic similarities between documents.",
    )
    # RRF candidate where metadata explicitly confirms dense retrieval contribution
    rrf_cand = EvidenceCandidate(
        chunk_id="c_rrf_dense",
        text="High-dimensional representations capture conceptual relationships across text corpus.",
        retrieval_rank=1,
        relevance_score=0.75,
        score_type="rrf",
        metadata={"dense_rank": 2, "dense_score": 0.88},
    )

    alignment = aligner.align_claim(paraphrase_claim, [rrf_cand])

    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.alignment_method == "semantic_fallback"
    assert alignment.has_evidence is True
    assert alignment.primary_candidate.chunk_id == "c_rrf_dense"


def test_semantic_fallback_rrf_without_dense_contribution(
    aligner: EvidenceAligner,
) -> None:
    """RRF candidate without identifiable dense contribution does NOT qualify for semantic fallback."""
    paraphrase_claim = AtomicClaim(
        claim_id="rrf_p2",
        text="Vector embeddings preserve semantic similarities between documents.",
        source_citations=[],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="Vector embeddings preserve semantic similarities between documents.",
    )
    # RRF candidate that came purely from BM25 sparse hit (dense_rank is None)
    rrf_cand = EvidenceCandidate(
        chunk_id="c_rrf_bm25_only",
        text="High-dimensional representations capture conceptual relationships across text corpus.",
        retrieval_rank=1,
        relevance_score=0.35,
        score_type="rrf",
        metadata={"dense_rank": None, "bm25_rank": 1, "bm25_score": 14.2},
    )

    alignment = aligner.align_claim(paraphrase_claim, [rrf_cand])

    # Dense contribution cannot be established; must return UNCERTAIN_ALIGNMENT
    assert alignment.status == EvidenceAlignmentStatus.UNCERTAIN_ALIGNMENT
    assert alignment.alignment_method == "none"
    assert alignment.has_evidence is False
    assert "no semantic retrieval scores available" in alignment.reason


def test_semantic_fallback_reranker_evidence(
    aligner: EvidenceAligner,
) -> None:
    """Reranker evidence candidate always qualifies for semantic fallback."""
    paraphrase_claim = AtomicClaim(
        claim_id="rerank_p",
        text="Deep models encode query intent into dense continuous representations.",
        source_citations=[],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="Deep models encode query intent into dense continuous representations.",
    )
    rerank_cand = EvidenceCandidate(
        chunk_id="c_rerank_sem",
        text="Neural architectures map textual inputs into latent semantic manifolds.",
        retrieval_rank=1,
        relevance_score=0.92,
        score_type="rerank",
    )

    alignment = aligner.align_claim(paraphrase_claim, [rerank_cand])

    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.alignment_method == "semantic_fallback"
    assert alignment.has_evidence is True
    assert alignment.primary_candidate.chunk_id == "c_rerank_sem"


def test_aligner_init_validation_edge_cases() -> None:
    """EvidenceAligner parameter validation raises descriptive ValueError."""
    with pytest.raises(ValueError, match="model_name must be a non-empty string"):
        EvidenceAligner(model_name="")

    with pytest.raises(ValueError, match="max_candidates_per_claim must be >= 1"):
        EvidenceAligner(max_candidates_per_claim=0)

    with pytest.raises(ValueError, match="max_sequence_length must be an integer >= 16"):
        EvidenceAligner(max_sequence_length=10)

    with pytest.raises(ValueError, match="min_informative_words must be >= 1"):
        EvidenceAligner(min_informative_words=0)


def test_align_explicit_citations_all_missing_fallback(aligner: EvidenceAligner) -> None:
    """Claim with citations absent from pool falls back to lexical alignment."""
    claim = AtomicClaim(
        claim_id="missing_cits",
        text="FAISS IndexFlatIP computes exact inner product.",
        source_citations=["S99"],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS IndexFlatIP computes exact inner product [S99].",
    )
    raw_chunks = [
        {"chunk_id": "c1", "text": "FAISS IndexFlatIP computes exact inner product.", "score": 0.9}
    ]

    alignment = aligner.align_claim(claim, raw_chunks)

    assert alignment.alignment_method == "lexical_fallback"
    assert "S99" in alignment.metadata.get("missing_citations", [])
    assert alignment.status == EvidenceAlignmentStatus.MATCHED


def test_align_malformed_page_number_fallback(aligner: EvidenceAligner) -> None:
    """Invalid or malformed page numbers safely fallback to page 1."""
    claim = AtomicClaim(
        claim_id="page_fall",
        text="FAISS search runs quickly.",
        source_citations=["S1"],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS search runs quickly [S1].",
    )
    raw_chunks = [
        {
            "chunk_id": "c1",
            "text": "FAISS search runs quickly on dense vectors.",
            "metadata": {"page_number": "invalid_page_num"},
        }
    ]
    source_refs = [
        SourceReference(source_id="S1", chunk_id="c1", filename="doc.pdf", page_number=None, text_snippet="")
    ]

    alignment = aligner.align_claim(claim, raw_chunks, source_refs)

    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert alignment.primary_candidate.page_number == 1
