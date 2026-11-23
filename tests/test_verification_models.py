"""Unit tests for Phase 7B verification models (src/verification/models.py).

Tests EvidenceCandidate, EvidenceBundle, EvidenceAlignmentStatus, and EvidenceAlignment
including immutability, strict field validation, token verification flags, NLI readiness,
duplicate chunk prevention, and serialization.
"""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
from typing import Any
import pytest

from src.verification.models import (
    EvidenceAlignment,
    EvidenceAlignmentStatus,
    EvidenceBundle,
    EvidenceCandidate,
)


# ---------------------------------------------------------------------------
# 1. EvidenceCandidate Tests
# ---------------------------------------------------------------------------


def test_evidence_candidate_valid() -> None:
    cand = EvidenceCandidate(
        chunk_id="chunk_01",
        text="FAISS provides dense vector similarity search.",
        source_id="S1",
        document_id="faiss_paper.pdf",
        page_number=3,
        retrieval_rank=1,
        relevance_score=0.92,
        raw_score=4.5,
        score_type="rerank",
        token_count=12,
        is_token_verified=True,
        metadata={"section": "architecture"},
    )
    assert cand.chunk_id == "chunk_01"
    assert cand.text == "FAISS provides dense vector similarity search."
    assert cand.source_id == "S1"
    assert cand.document_id == "faiss_paper.pdf"
    assert cand.page_number == 3
    assert cand.retrieval_rank == 1
    assert cand.relevance_score == 0.92
    assert cand.raw_score == 4.5
    assert cand.score_type == "rerank"
    assert cand.token_count == 12
    assert cand.is_token_verified is True
    assert cand.metadata == {"section": "architecture"}


def test_evidence_candidate_immutability() -> None:
    cand = EvidenceCandidate(
        chunk_id="c1",
        text="Sample text",
    )
    with pytest.raises(FrozenInstanceError):
        cand.chunk_id = "c2"  # type: ignore[misc]


def test_evidence_candidate_empty_id_raises() -> None:
    with pytest.raises(ValueError, match="chunk_id must be a non-empty string"):
        EvidenceCandidate(chunk_id="", text="Sample text")

    with pytest.raises(ValueError, match="chunk_id must be a non-empty string"):
        EvidenceCandidate(chunk_id="   ", text="Sample text")


def test_evidence_candidate_empty_text_raises() -> None:
    with pytest.raises(ValueError, match="text must be a non-empty string"):
        EvidenceCandidate(chunk_id="c1", text="")

    with pytest.raises(ValueError, match="text must be a non-empty string"):
        EvidenceCandidate(chunk_id="c1", text="   ")


def test_evidence_candidate_invalid_page_raises() -> None:
    with pytest.raises(ValueError, match="page_number must be an integer >= 1"):
        EvidenceCandidate(chunk_id="c1", text="Sample text", page_number=0)

    with pytest.raises(ValueError, match="page_number must be an integer >= 1"):
        EvidenceCandidate(chunk_id="c1", text="Sample text", page_number=-2)


def test_evidence_candidate_invalid_scores_raise() -> None:
    with pytest.raises(ValueError, match="relevance_score must be a finite float"):
        EvidenceCandidate(chunk_id="c1", text="Sample text", relevance_score=float("nan"))

    with pytest.raises(ValueError, match="relevance_score must be a finite float"):
        EvidenceCandidate(chunk_id="c1", text="Sample text", relevance_score=float("inf"))

    with pytest.raises(ValueError, match="raw_score must be a finite float"):
        EvidenceCandidate(chunk_id="c1", text="Sample text", raw_score=float("nan"))

    with pytest.raises(ValueError, match="retrieval_rank must be an integer >= 1"):
        EvidenceCandidate(chunk_id="c1", text="Sample text", retrieval_rank=0)

    with pytest.raises(ValueError, match="token_count must be an integer >= 0"):
        EvidenceCandidate(chunk_id="c1", text="Sample text", token_count=-1)

    with pytest.raises(TypeError, match="is_token_verified must be a bool"):
        EvidenceCandidate(chunk_id="c1", text="Sample text", is_token_verified="yes")  # type: ignore[arg-type]


def test_evidence_candidate_to_dict() -> None:
    cand = EvidenceCandidate(
        chunk_id="c1",
        text="Sample text",
        source_id="S1",
        retrieval_rank=2,
        relevance_score=0.87654,
        raw_score=14.321,
        score_type="bm25",
        token_count=10,
        is_token_verified=True,
    )
    d = cand.to_dict()
    assert d["chunk_id"] == "c1"
    assert d["text"] == "Sample text"
    assert d["source_id"] == "S1"
    assert d["retrieval_rank"] == 2
    assert d["relevance_score"] == 0.8765
    assert d["raw_score"] == 14.321
    assert d["score_type"] == "bm25"
    assert d["token_count"] == 10
    assert d["is_token_verified"] is True


# ---------------------------------------------------------------------------
# 2. EvidenceBundle Tests
# ---------------------------------------------------------------------------


def test_evidence_bundle_valid() -> None:
    c1 = EvidenceCandidate(chunk_id="c1", text="First chunk text.")
    c2 = EvidenceCandidate(chunk_id="c2", text="Second chunk text.")
    bundle = EvidenceBundle(
        bundle_id="bundle_01",
        candidates=[c1, c2],
        combined_text="First chunk text.\n\nSecond chunk text.",
        total_tokens=15,
        pair_token_count=15,
        is_token_verified=True,
        is_nli_ready=True,
        is_truncated=False,
    )
    assert bundle.bundle_id == "bundle_01"
    assert bundle.chunk_ids == ["c1", "c2"]
    assert bundle.candidate_count == 2
    assert bundle.total_tokens == 15
    assert bundle.pair_token_count == 15
    assert bundle.estimated_tokens is None
    assert bundle.is_token_verified is True
    assert bundle.is_nli_ready is True
    assert bundle.is_truncated is False


def test_evidence_bundle_empty_candidates_raises() -> None:
    with pytest.raises(ValueError, match="candidates must be a non-empty list"):
        EvidenceBundle(
            bundle_id="b1",
            candidates=[],
            combined_text="Text",
            total_tokens=10,
        )


def test_evidence_bundle_invalid_tokens_raises() -> None:
    c1 = EvidenceCandidate(chunk_id="c1", text="First chunk text.")
    with pytest.raises(ValueError, match="total_tokens must be an integer >= 0"):
        EvidenceBundle(
            bundle_id="b1",
            candidates=[c1],
            combined_text="Text",
            total_tokens=-1,
        )

    with pytest.raises(ValueError, match="pair_token_count must be an integer >= 0"):
        EvidenceBundle(
            bundle_id="b1",
            candidates=[c1],
            combined_text="Text",
            total_tokens=10,
            pair_token_count=-2,
        )


def test_evidence_bundle_token_verification_and_invariant() -> None:
    c1 = EvidenceCandidate(chunk_id="c1", text="First chunk text.")
    c2 = EvidenceCandidate(chunk_id="c2", text="Second chunk text.")

    # Valid verified and NLI-ready bundle
    bundle_verified = EvidenceBundle(
        bundle_id="b_ver",
        candidates=[c1, c2],
        combined_text="Text 1\n\nText 2",
        total_tokens=25,
        pair_token_count=25,
        is_token_verified=True,
        is_nli_ready=True,
    )
    assert bundle_verified.is_token_verified is True
    assert bundle_verified.is_nli_ready is True

    # Valid estimated bundle (not NLI ready)
    bundle_estimated = EvidenceBundle(
        bundle_id="b_est",
        candidates=[c1, c2],
        combined_text="Text 1\n\nText 2",
        total_tokens=20,
        estimated_tokens=20,
        is_token_verified=False,
        is_nli_ready=False,
    )
    assert bundle_estimated.is_token_verified is False
    assert bundle_estimated.is_nli_ready is False

    # Invariant: Estimated bundle labeled as is_nli_ready=True must raise ValueError
    with pytest.raises(ValueError, match="An estimated bundle cannot be labeled as is_nli_ready=True"):
        EvidenceBundle(
            bundle_id="b_invalid",
            candidates=[c1, c2],
            combined_text="Text 1\n\nText 2",
            total_tokens=20,
            estimated_tokens=20,
            is_token_verified=False,
            is_nli_ready=True,  # Forbidden!
        )


def test_evidence_bundle_to_dict() -> None:
    c1 = EvidenceCandidate(chunk_id="c1", text="Text 1")
    bundle = EvidenceBundle(
        bundle_id="b1",
        candidates=[c1],
        combined_text="Text 1",
        total_tokens=5,
        pair_token_count=5,
        is_token_verified=True,
        is_nli_ready=True,
    )
    d = bundle.to_dict()
    assert d["bundle_id"] == "b1"
    assert d["chunk_ids"] == ["c1"]
    assert d["candidate_count"] == 1
    assert d["total_tokens"] == 5
    assert d["pair_token_count"] == 5
    assert d["is_token_verified"] is True
    assert d["is_nli_ready"] is True
    assert len(d["candidates"]) == 1


# ---------------------------------------------------------------------------
# 3. EvidenceAlignmentStatus & EvidenceAlignment Tests
# ---------------------------------------------------------------------------


def test_evidence_alignment_status_values() -> None:
    assert EvidenceAlignmentStatus.MATCHED.value == "matched"
    assert EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE.value == "no_relevant_evidence"
    assert EvidenceAlignmentStatus.INSUFFICIENT_CONTEXT.value == "insufficient_context"


def test_evidence_alignment_valid_matched() -> None:
    c1 = EvidenceCandidate(chunk_id="c1", text="Evidence for claim.")
    align = EvidenceAlignment(
        claim_id="claim_0_0",
        claim_text="FAISS supports dense retrieval.",
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[c1],
        source_citations=["S1"],
        alignment_method="explicit_citation",
        reason="Mapped via citation [S1]",
        is_nli_ready=True,
        metadata={"token_verification_status": "verified"},
    )
    assert align.claim_id == "claim_0_0"
    assert align.has_evidence is True
    assert align.is_nli_ready is True
    assert align.primary_candidate == c1
    assert align.candidate_chunk_ids == ["c1"]
    assert align.alignment_method == "explicit_citation"
    assert align.metadata["token_verification_status"] == "verified"


def test_evidence_alignment_no_relevant_evidence() -> None:
    align = EvidenceAlignment(
        claim_id="claim_0_0",
        claim_text="Unrelated claim.",
        status=EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE,
        candidates=[],
        reason="No matching text found",
        is_nli_ready=False,
    )
    assert align.has_evidence is False
    assert align.is_nli_ready is False
    assert align.primary_candidate is None
    assert align.candidate_chunk_ids == []


def test_evidence_alignment_duplicate_chunks_raises() -> None:
    c1 = EvidenceCandidate(chunk_id="c1", text="Evidence text 1")
    c1_dup = EvidenceCandidate(chunk_id="c1", text="Evidence text 1 copy")
    with pytest.raises(ValueError, match="Duplicate chunk_id 'c1' found"):
        EvidenceAlignment(
            claim_id="claim_0_0",
            claim_text="Claim text",
            status=EvidenceAlignmentStatus.MATCHED,
            candidates=[c1, c1_dup],
        )


def test_evidence_alignment_empty_claim_id_raises() -> None:
    with pytest.raises(ValueError, match="claim_id must be a non-empty string"):
        EvidenceAlignment(
            claim_id="",
            claim_text="Valid claim",
            status=EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE,
        )


def test_evidence_alignment_empty_claim_text_raises() -> None:
    with pytest.raises(ValueError, match="claim_text must be a non-empty string"):
        EvidenceAlignment(
            claim_id="claim_0_0",
            claim_text="   ",
            status=EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE,
        )


def test_evidence_alignment_to_dict() -> None:
    c1 = EvidenceCandidate(chunk_id="c1", text="Text")
    align = EvidenceAlignment(
        claim_id="claim_0",
        claim_text="FAISS is fast.",
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[c1],
        source_citations=["S1"],
        alignment_method="explicit_citation",
        reason="Found S1",
        is_nli_ready=True,
        metadata={"verified": True},
    )
    d = align.to_dict()
    assert d["claim_id"] == "claim_0"
    assert d["status"] == "matched"
    assert d["has_evidence"] is True
    assert d["is_nli_ready"] is True
    assert d["candidate_chunk_ids"] == ["c1"]
    assert d["metadata"] == {"verified": True}
    assert len(d["candidates"]) == 1


def test_evidence_alignment_status_uncertain_alignment() -> None:
    assert EvidenceAlignmentStatus.UNCERTAIN_ALIGNMENT.value == "uncertain_alignment"
    align = EvidenceAlignment(
        claim_id="claim_unc",
        claim_text="Paraphrased claim with no vocabulary match.",
        status=EvidenceAlignmentStatus.UNCERTAIN_ALIGNMENT,
        candidates=[],
        alignment_method="none",
        reason="No lexical overlap and no semantic scores in pool.",
    )
    assert align.status == EvidenceAlignmentStatus.UNCERTAIN_ALIGNMENT
    assert align.has_evidence is False
    assert align.is_nli_ready is False


def test_metadata_deep_immutability() -> None:
    import copy
    import json
    from types import MappingProxyType

    # Verify no private global dispatch in copy was modified
    assert MappingProxyType not in copy._deepcopy_dispatch

    cand = EvidenceCandidate(
        chunk_id="c1",
        text="Sample text",
        metadata={"section": "architecture", "nested": {"level": 2, "tags": ["a", "b"]}},
    )
    # Attempting to mutate candidate metadata directly must raise TypeError
    with pytest.raises(TypeError):
        cand.metadata["section"] = "modified"  # type: ignore[index]

    with pytest.raises(TypeError):
        cand.metadata["nested"]["level"] = 3  # type: ignore[index]

    # Nested list is converted to tuple; attempting item mutation must raise TypeError
    with pytest.raises(TypeError):
        cand.metadata["nested"]["tags"][0] = "c"  # type: ignore[index]

    # Deepcopy must succeed via explicit local implementation
    cand_copied = copy.deepcopy(cand)
    assert cand_copied.chunk_id == cand.chunk_id
    assert cand_copied.metadata == cand.metadata
    with pytest.raises(TypeError):
        cand_copied.metadata["section"] = "modified"  # type: ignore[index]

    # Serialization must produce normal mutable dicts/lists without throwing TypeError
    d = cand.to_dict()
    assert isinstance(d["metadata"], dict)
    assert d["metadata"]["section"] == "architecture"
    assert d["metadata"]["nested"]["level"] == 2
    assert d["metadata"]["nested"]["tags"] == ["a", "b"]
    assert json.dumps(d) is not None

    # Test alignment metadata immutability and deepcopy
    align = EvidenceAlignment(
        claim_id="claim_imm",
        claim_text="Test claim",
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[cand],
        metadata={"diagnostics": {"score": 0.95}},
    )
    with pytest.raises(TypeError):
        align.metadata["diagnostics"]["score"] = 0.50  # type: ignore[index]

    align_copied = copy.deepcopy(align)
    assert align_copied.claim_id == align.claim_id
    assert align_copied.metadata == align.metadata
    with pytest.raises(TypeError):
        align_copied.metadata["diagnostics"]["score"] = 0.50  # type: ignore[index]

    d_align = align.to_dict()
    assert d_align["metadata"]["diagnostics"]["score"] == 0.95
    assert json.dumps(d_align) is not None

    # Unsupported arbitrary custom mutable object should raise TypeError
    class CustomMutableObject:
        pass

    with pytest.raises(TypeError, match="Unsupported metadata value type"):
        EvidenceCandidate(
            chunk_id="c_custom",
            text="Text",
            metadata={"bad_obj": CustomMutableObject()},
        )


def test_bundle_deepcopy_and_set_metadata() -> None:
    """EvidenceBundle local deepcopy and set-to-frozenset conversion work properly."""
    cand = EvidenceCandidate(
        chunk_id="c1",
        text="Sample text",
        metadata={"tags": {"retrieval", "rerank"}},
    )
    # Sets in metadata must be recursively converted to frozensets
    assert isinstance(cand.metadata["tags"], frozenset)

    # Serializing frozensets to dict converts to JSON-serializable list
    d = cand.to_dict()
    assert isinstance(d["metadata"]["tags"], list)
    assert set(d["metadata"]["tags"]) == {"retrieval", "rerank"}

    bundle = EvidenceBundle(
        bundle_id="b_deep",
        candidates=[cand],
        combined_text="Sample text",
        total_tokens=15,
        pair_token_count=15,
        is_token_verified=True,
        is_nli_ready=True,
    )

    bundle_copied = copy.deepcopy(bundle)
    assert bundle_copied.bundle_id == bundle.bundle_id
    assert bundle_copied.total_tokens == bundle.total_tokens
    assert len(bundle_copied.candidates) == 1
    assert bundle_copied.candidates[0].chunk_id == "c1"

    # Memo reuse in deepcopy
    memo: dict[int, Any] = {}
    b1 = copy.deepcopy(bundle, memo)
    b2 = copy.deepcopy(bundle, memo)
    assert b1 is b2


def test_models_validation_edge_cases() -> None:
    """Test validation errors for empty IDs and type mismatches across models."""
    c1 = EvidenceCandidate(chunk_id="c1", text="Text")

    # EvidenceBundle empty bundle_id
    with pytest.raises(ValueError, match="bundle_id must be a non-empty string"):
        EvidenceBundle(bundle_id="", candidates=[c1], combined_text="Text", total_tokens=5)

    # EvidenceBundle empty combined_text
    with pytest.raises(ValueError, match="combined_text must be a non-empty string"):
        EvidenceBundle(bundle_id="b1", candidates=[c1], combined_text="", total_tokens=5)

    # EvidenceBundle non-list candidates
    with pytest.raises(ValueError, match="candidates must be a non-empty list of EvidenceCandidate"):
        EvidenceBundle(
            bundle_id="b1", candidates="invalid", combined_text="Text", total_tokens=5  # type: ignore[arg-type]
        )

    # EvidenceBundle non-EvidenceCandidate in candidates list
    with pytest.raises(TypeError, match="All items in candidates must be EvidenceCandidate"):
        EvidenceBundle(
            bundle_id="b1", candidates=["invalid"], combined_text="Text", total_tokens=5  # type: ignore[list-item]
        )

    # EvidenceCandidate invalid retrieval_rank type
    with pytest.raises(ValueError, match="retrieval_rank must be an integer >= 1"):
        EvidenceCandidate(chunk_id="c1", text="Text", retrieval_rank="first")  # type: ignore[arg-type]
