"""Data structures for AEG-RAG evidence alignment and verification.

Defines immutable, typed containers for candidate evidence chunks, bounded multi-chunk
bundles, and claim-to-evidence alignment records with strict input validation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
import math
from types import MappingProxyType
from typing import Any, Optional


def _make_immutable_mapping(data: Any) -> Any:
    """Recursively wrap mappings in MappingProxyType and sequences in tuples for deep immutability.

    Supported types:
        - Mappings: dict, MappingProxyType -> recursively wrapped in MappingProxyType
        - Sequences: list, tuple -> recursively converted to tuple
        - Sets: set, frozenset -> converted to frozenset
        - Primitives: str, int, float, bool, bytes, None -> preserved as-is

    Raises:
        TypeError: If an arbitrary unsupported mutable object type is provided.
    """
    if isinstance(data, (dict, MappingProxyType)):
        return MappingProxyType({k: _make_immutable_mapping(v) for k, v in data.items()})
    elif isinstance(data, (list, tuple)):
        return tuple(_make_immutable_mapping(v) for v in data)
    elif isinstance(data, (set, frozenset)):
        return frozenset(data)
    elif isinstance(data, (str, int, float, bool, bytes)) or data is None:
        return data
    raise TypeError(
        f"Unsupported metadata value type '{type(data).__name__}'. "
        f"Supported metadata types are primitives, dicts, lists, tuples, and sets."
    )


def _to_json_serializable(data: Any) -> Any:
    """Recursively convert MappingProxyType back to dict and tuples back to lists for JSON serialization."""
    if isinstance(data, (MappingProxyType, dict)):
        return {str(k): _to_json_serializable(v) for k, v in data.items()}
    elif isinstance(data, (tuple, list, set, frozenset)):
        return [_to_json_serializable(v) for v in data]
    return data


class EvidenceAlignmentStatus(str, Enum):
    """Categorical alignment status between an atomic claim and retrieved evidence.

    Attributes:
        MATCHED: Successfully aligned to candidate evidence via citation, lexical, or semantic fallback.
        NO_RELEVANT_EVIDENCE: No matching or relevant evidence chunks exist within the
            supplied local retrieval pool (e.g. empty pool or unresolvable citations).
            This status describes strictly the supplied pool and must NEVER be interpreted as
            a corpus-wide absence claim.
        INSUFFICIENT_CONTEXT: Evidence chunks exist but lack informative words / sufficient content.
        UNCERTAIN_ALIGNMENT: Uncited claim with no lexical overlap and no semantic retrieval scores
            available in the supplied pool; indicates alignment uncertainty without claiming corpus-wide absence.
    """

    MATCHED = "matched"
    NO_RELEVANT_EVIDENCE = "no_relevant_evidence"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    UNCERTAIN_ALIGNMENT = "uncertain_alignment"


@dataclass(frozen=True)
class EvidenceCandidate:
    """Represents a standardized, single retrieved evidence chunk for claim verification.

    Attributes:
        chunk_id: Unique identifier of the document chunk.
        text: Full textual passage of the evidence chunk.
        source_id: Optional bracketed source identifier (e.g. 'S1', 'S2') if mapped to prompt.
        document_id: Source document filename or identifier.
        page_number: 1-based page number within the source document.
        retrieval_rank: 1-based position in the upstream retrieved candidate list, if known.
        relevance_score: Normalized relevance score in [0.0, 1.0], if available.
        raw_score: Original upstream retrieval/reranking score, if available.
        score_type: Origin of raw score ('cross_encoder', 'rerank', 'rrf', 'cosine', 'bm25', 'lexical_overlap').
        token_count: Exact token count for this chunk (if verified by tokenizer).
        is_token_verified: True if token_count was verified with an actual tokenizer.
        metadata: Additional document or retrieval metadata.
    """

    chunk_id: str
    text: str
    source_id: Optional[str] = None
    document_id: Optional[str] = None
    page_number: Optional[int] = None
    retrieval_rank: Optional[int] = None
    relevance_score: Optional[float] = None
    raw_score: Optional[float] = None
    score_type: Optional[str] = None
    token_count: Optional[int] = None
    is_token_verified: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate evidence candidate attributes."""
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValueError("chunk_id must be a non-empty string.")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("text must be a non-empty string.")

        if self.page_number is not None:
            if not isinstance(self.page_number, int) or self.page_number < 1:
                raise ValueError(f"page_number must be an integer >= 1, got {self.page_number}")

        if self.retrieval_rank is not None:
            if not isinstance(self.retrieval_rank, int) or self.retrieval_rank < 1:
                raise ValueError(f"retrieval_rank must be an integer >= 1, got {self.retrieval_rank}")

        if self.relevance_score is not None:
            if (
                not isinstance(self.relevance_score, (int, float))
                or math.isnan(self.relevance_score)
                or math.isinf(self.relevance_score)
            ):
                raise ValueError(f"relevance_score must be a finite float, got {self.relevance_score}")

        if self.raw_score is not None:
            if (
                not isinstance(self.raw_score, (int, float))
                or math.isnan(self.raw_score)
                or math.isinf(self.raw_score)
            ):
                raise ValueError(f"raw_score must be a finite float, got {self.raw_score}")

        if self.token_count is not None:
            if not isinstance(self.token_count, int) or self.token_count < 0:
                raise ValueError(f"token_count must be an integer >= 0, got {self.token_count}")

        if not isinstance(self.is_token_verified, bool):
            raise TypeError(f"is_token_verified must be a bool, got {type(self.is_token_verified).__name__}")

        # Deep immutability for metadata dictionary
        object.__setattr__(self, "metadata", _make_immutable_mapping(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Serialize evidence candidate to a dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source_id": self.source_id,
            "document_id": self.document_id,
            "page_number": self.page_number,
            "retrieval_rank": self.retrieval_rank,
            "relevance_score": round(self.relevance_score, 4) if self.relevance_score is not None else None,
            "raw_score": round(self.raw_score, 4) if self.raw_score is not None else None,
            "score_type": self.score_type,
            "token_count": self.token_count,
            "is_token_verified": self.is_token_verified,
            "metadata": _to_json_serializable(self.metadata),
        }

    def __deepcopy__(self, memo: Optional[dict[int, Any]] = None) -> EvidenceCandidate:
        """Explicit local deepcopy implementation preserving deep metadata immutability."""
        if memo is None:
            memo = {}
        if id(self) in memo:
            return memo[id(self)]

        copied_meta = _make_immutable_mapping(copy.deepcopy(_to_json_serializable(self.metadata), memo))
        clone = EvidenceCandidate(
            chunk_id=self.chunk_id,
            text=self.text,
            source_id=self.source_id,
            document_id=self.document_id,
            page_number=self.page_number,
            retrieval_rank=self.retrieval_rank,
            relevance_score=self.relevance_score,
            raw_score=self.raw_score,
            score_type=self.score_type,
            token_count=self.token_count,
            is_token_verified=self.is_token_verified,
            metadata=copied_meta,
        )
        memo[id(self)] = clone
        return clone


@dataclass(frozen=True)
class EvidenceBundle:
    """Bounded combination of multiple evidence candidates for joint entailment evaluation.

    Attributes:
        bundle_id: Unique deterministic bundle identifier.
        candidates: Ordered list of EvidenceCandidate objects in the bundle.
        combined_text: Formatted combination of candidate texts.
        total_tokens: Representative token count of the combined premise and hypothesis pair.
        pair_token_count: Exact verified token count of the (premise, hypothesis) pair, if available.
        estimated_tokens: Estimated token count if tokenizer was unavailable.
        is_token_verified: True ONLY if token count was verified with an actual tokenizer.
        is_nli_ready: True ONLY if verified by an actual tokenizer and within sequence budget.
        is_truncated: True if candidate additions were halted due to sequence limit.
    """

    bundle_id: str
    candidates: list[EvidenceCandidate]
    combined_text: str
    total_tokens: int
    pair_token_count: Optional[int] = None
    estimated_tokens: Optional[int] = None
    is_token_verified: bool = False
    is_nli_ready: bool = False
    is_truncated: bool = False

    def __post_init__(self) -> None:
        """Validate evidence bundle attributes."""
        if not isinstance(self.bundle_id, str) or not self.bundle_id.strip():
            raise ValueError("bundle_id must be a non-empty string.")
        if not isinstance(self.candidates, list) or len(self.candidates) == 0:
            raise ValueError("candidates must be a non-empty list of EvidenceCandidate.")
        for c in self.candidates:
            if not isinstance(c, EvidenceCandidate):
                raise TypeError(f"All items in candidates must be EvidenceCandidate, got {type(c).__name__}")
        if not isinstance(self.combined_text, str) or not self.combined_text.strip():
            raise ValueError("combined_text must be a non-empty string.")
        if not isinstance(self.total_tokens, int) or self.total_tokens < 0:
            raise ValueError(f"total_tokens must be an integer >= 0, got {self.total_tokens}")

        if self.pair_token_count is not None:
            if not isinstance(self.pair_token_count, int) or self.pair_token_count < 0:
                raise ValueError(f"pair_token_count must be an integer >= 0, got {self.pair_token_count}")

        if self.estimated_tokens is not None:
            if not isinstance(self.estimated_tokens, int) or self.estimated_tokens < 0:
                raise ValueError(f"estimated_tokens must be an integer >= 0, got {self.estimated_tokens}")

        if not isinstance(self.is_token_verified, bool):
            raise TypeError(f"is_token_verified must be a bool, got {type(self.is_token_verified).__name__}")
        if not isinstance(self.is_nli_ready, bool):
            raise TypeError(f"is_nli_ready must be a bool, got {type(self.is_nli_ready).__name__}")

        # Invariant: An estimated bundle must NEVER be labeled as NLI ready!
        if not self.is_token_verified and self.is_nli_ready:
            raise ValueError(
                "An estimated bundle cannot be labeled as is_nli_ready=True without tokenizer verification."
            )

    @property
    def chunk_ids(self) -> list[str]:
        """Return list of chunk IDs in this bundle."""
        return [c.chunk_id for c in self.candidates]

    @property
    def candidate_count(self) -> int:
        """Return count of candidates in this bundle."""
        return len(self.candidates)

    def to_dict(self) -> dict[str, Any]:
        """Serialize evidence bundle to a dictionary."""
        return {
            "bundle_id": self.bundle_id,
            "chunk_ids": self.chunk_ids,
            "candidate_count": self.candidate_count,
            "candidates": [c.to_dict() for c in self.candidates],
            "combined_text": self.combined_text,
            "total_tokens": self.total_tokens,
            "pair_token_count": self.pair_token_count,
            "estimated_tokens": self.estimated_tokens,
            "is_token_verified": self.is_token_verified,
            "is_nli_ready": self.is_nli_ready,
            "is_truncated": self.is_truncated,
        }

    def __deepcopy__(self, memo: Optional[dict[int, Any]] = None) -> EvidenceBundle:
        """Explicit local deepcopy implementation for EvidenceBundle."""
        if memo is None:
            memo = {}
        if id(self) in memo:
            return memo[id(self)]

        copied_candidates = [copy.deepcopy(c, memo) for c in self.candidates]
        clone = EvidenceBundle(
            bundle_id=self.bundle_id,
            candidates=copied_candidates,
            combined_text=self.combined_text,
            total_tokens=self.total_tokens,
            pair_token_count=self.pair_token_count,
            estimated_tokens=self.estimated_tokens,
            is_token_verified=self.is_token_verified,
            is_nli_ready=self.is_nli_ready,
            is_truncated=self.is_truncated,
        )
        memo[id(self)] = clone
        return clone


@dataclass(frozen=True)
class EvidenceAlignment:
    """Encapsulates the alignment between an atomic claim and candidate evidence.

    Attributes:
        claim_id: Deterministic claim identifier from Phase 7A.
        claim_text: Normalized text of the factual claim.
        status: EvidenceAlignmentStatus enum indicating the alignment outcome.
        candidates: Ordered list of distinct EvidenceCandidate objects (highest priority first).
        bundle: Optional EvidenceBundle combining multiple candidates within sequence budget.
        source_citations: Citation references extracted from the claim (e.g. ['S1', 'S2']).
        alignment_method: Technique used ('explicit_citation', 'lexical_retrieval', etc.).
        reason: Human-readable rationale for the alignment outcome.
    """

    claim_id: str
    claim_text: str
    status: EvidenceAlignmentStatus
    candidates: list[EvidenceCandidate] = field(default_factory=list)
    bundle: Optional[EvidenceBundle] = None
    source_citations: list[str] = field(default_factory=list)
    alignment_method: str = "unaligned"
    reason: str = ""
    is_nli_ready: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate evidence alignment attributes and prevent duplicate chunks."""
        if not isinstance(self.claim_id, str) or not self.claim_id.strip():
            raise ValueError("claim_id must be a non-empty string.")
        if not isinstance(self.claim_text, str) or not self.claim_text.strip():
            raise ValueError("claim_text must be a non-empty string.")
        if not isinstance(self.status, EvidenceAlignmentStatus):
            raise TypeError(f"status must be an EvidenceAlignmentStatus, got {type(self.status).__name__}")
        if not isinstance(self.is_nli_ready, bool):
            raise TypeError(f"is_nli_ready must be a bool, got {type(self.is_nli_ready).__name__}")

        seen_chunks: set[str] = set()
        for c in self.candidates:
            if not isinstance(c, EvidenceCandidate):
                raise TypeError(f"Candidates must contain EvidenceCandidate, got {type(c).__name__}")
            if c.chunk_id in seen_chunks:
                raise ValueError(f"Duplicate chunk_id '{c.chunk_id}' found in alignment candidates.")
            seen_chunks.add(c.chunk_id)

        # Deep immutability for metadata dictionary
        object.__setattr__(self, "metadata", _make_immutable_mapping(self.metadata))

    @property
    def primary_candidate(self) -> Optional[EvidenceCandidate]:
        """Return highest-ranked candidate chunk, if any candidates exist."""
        return self.candidates[0] if self.candidates else None

    @property
    def candidate_chunk_ids(self) -> list[str]:
        """Return list of candidate chunk IDs."""
        return [c.chunk_id for c in self.candidates]

    @property
    def has_evidence(self) -> bool:
        """Return True if at least one candidate chunk was aligned."""
        return len(self.candidates) > 0 and self.status == EvidenceAlignmentStatus.MATCHED

    def to_dict(self) -> dict[str, Any]:
        """Serialize evidence alignment to a dictionary."""
        return {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "status": self.status.value,
            "has_evidence": self.has_evidence,
            "is_nli_ready": self.is_nli_ready,
            "alignment_method": self.alignment_method,
            "candidate_chunk_ids": self.candidate_chunk_ids,
            "candidates": [c.to_dict() for c in self.candidates],
            "bundle": self.bundle.to_dict() if self.bundle else None,
            "source_citations": self.source_citations,
            "reason": self.reason,
            "metadata": _to_json_serializable(self.metadata),
        }

    def __deepcopy__(self, memo: Optional[dict[int, Any]] = None) -> EvidenceAlignment:
        """Explicit local deepcopy implementation preserving deep metadata immutability."""
        if memo is None:
            memo = {}
        if id(self) in memo:
            return memo[id(self)]

        copied_candidates = [copy.deepcopy(c, memo) for c in self.candidates]
        copied_bundle = copy.deepcopy(self.bundle, memo) if self.bundle is not None else None
        copied_meta = _make_immutable_mapping(copy.deepcopy(_to_json_serializable(self.metadata), memo))
        clone = EvidenceAlignment(
            claim_id=self.claim_id,
            claim_text=self.claim_text,
            status=self.status,
            candidates=copied_candidates,
            bundle=copied_bundle,
            source_citations=list(self.source_citations),
            alignment_method=self.alignment_method,
            reason=self.reason,
            is_nli_ready=self.is_nli_ready,
            metadata=copied_meta,
        )
        memo[id(self)] = clone
        return clone


# =============================================================================
# Phase 7B.3: Claim-Level NLI Verification Models
# =============================================================================


class ClaimVerificationVerdict(str, Enum):
    """Categorical verification verdict for an atomic claim against evidence.

    Attributes:
        SUPPORTED: Claim is entailed by aligned evidence chunks (P(entailment) >= threshold).
        CONTRADICTED: Claim is refuted by aligned evidence chunks (P(contradiction) >= threshold).
        NOT_ENOUGH_INFO: Aligned evidence is insufficient or neutral (neither threshold met).
        CONFLICTING_EVIDENCE: Multiple evidence chunks directly contradict each other regarding the claim
            (one chunk entails while another refutes).
        UNVERIFIABLE: Claim is non-verifiable by nature (conversational, question, refusal).
        TOKEN_BUDGET_EXCEEDED: Candidate evidence pair exceeded model sequence token budget and was
            rejected from inference without silent truncation.
        VERIFICATION_ERROR: Verification failed due to model load failure, inference exception, or runtime error.
        NLI_DISABLED: Verification pipeline executed extraction and evidence alignment but NLI neural inference
            was disabled by configuration.
    """

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_INFO = "not_enough_info"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    UNVERIFIABLE = "unverifiable"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    VERIFICATION_ERROR = "verification_error"
    NLI_DISABLED = "nli_disabled"


@dataclass(frozen=True)
class NLIProbabilities:
    """Normalized probability distribution across Natural Language Inference labels.

    Attributes:
        entailment: Probability that premise entails hypothesis in [0.0, 1.0].
        neutral: Probability that premise is neutral with respect to hypothesis in [0.0, 1.0].
        contradiction: Probability that premise contradicts hypothesis in [0.0, 1.0].
    """

    entailment: float
    neutral: float
    contradiction: float

    def __post_init__(self) -> None:
        """Validate that probabilities are non-negative, finite, and sum to approximately 1.0."""
        for name, val in [
            ("entailment", self.entailment),
            ("neutral", self.neutral),
            ("contradiction", self.contradiction),
        ]:
            if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
                raise ValueError(f"{name} must be a finite float, got {val}")
            if val < -1e-5 or val > 1.0 + 1e-5:
                raise ValueError(f"{name} must be in [0.0, 1.0], got {val}")

        total = self.entailment + self.neutral + self.contradiction
        if abs(total - 1.0) > 0.05:
            raise ValueError(f"NLI probabilities must sum to approximately 1.0, got {total}")

    @property
    def predicted_label(self) -> str:
        """Return the label with highest probability."""
        probs = {
            "entailment": self.entailment,
            "neutral": self.neutral,
            "contradiction": self.contradiction,
        }
        return max(probs.keys(), key=lambda k: probs[k])

    def to_dict(self) -> dict[str, Any]:
        """Convert probabilities to dictionary."""
        return {
            "entailment": round(self.entailment, 4),
            "neutral": round(self.neutral, 4),
            "contradiction": round(self.contradiction, 4),
            "predicted_label": self.predicted_label,
        }


@dataclass(frozen=True)
class CandidateVerificationResult:
    """NLI evaluation result for a single candidate evidence chunk against an atomic claim.

    Attributes:
        candidate: The evaluated EvidenceCandidate.
        probabilities: Normalized NLI probabilities (None if short-circuited or overlength).
        pair_token_count: Verified total token count of (premise, hypothesis) pair.
        is_overlength: True if pair exceeded sequence budget (512 tokens).
        error_message: Optional error message if evaluation failed on this candidate.
        metadata: Diagnostic metadata dictionary.
    """

    candidate: EvidenceCandidate
    probabilities: Optional[NLIProbabilities] = None
    pair_token_count: Optional[int] = None
    is_overlength: bool = False
    error_message: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate candidate verification result attributes."""
        if not isinstance(self.candidate, EvidenceCandidate):
            raise TypeError(f"candidate must be an EvidenceCandidate, got {type(self.candidate).__name__}")
        if self.probabilities is not None and not isinstance(self.probabilities, NLIProbabilities):
            raise TypeError(f"probabilities must be NLIProbabilities, got {type(self.probabilities).__name__}")
        if self.pair_token_count is not None and (
            not isinstance(self.pair_token_count, int) or self.pair_token_count < 0
        ):
            raise ValueError(f"pair_token_count must be an integer >= 0, got {self.pair_token_count}")
        object.__setattr__(self, "metadata", _make_immutable_mapping(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Convert candidate verification result to dictionary representation."""
        return {
            "chunk_id": self.candidate.chunk_id,
            "candidate": self.candidate.to_dict(),
            "probabilities": self.probabilities.to_dict() if self.probabilities else None,
            "pair_token_count": self.pair_token_count,
            "is_overlength": self.is_overlength,
            "error_message": self.error_message,
            "metadata": _to_json_serializable(self.metadata),
        }

    def __deepcopy__(self, memo: Optional[dict[int, Any]] = None) -> CandidateVerificationResult:
        """Local deepcopy implementation."""
        if memo is None:
            memo = {}
        if id(self) in memo:
            return memo[id(self)]

        copied_cand = copy.deepcopy(self.candidate, memo)
        copied_probs = copy.deepcopy(self.probabilities, memo) if self.probabilities is not None else None
        copied_meta = _make_immutable_mapping(copy.deepcopy(_to_json_serializable(self.metadata), memo))
        clone = CandidateVerificationResult(
            candidate=copied_cand,
            probabilities=copied_probs,
            pair_token_count=self.pair_token_count,
            is_overlength=self.is_overlength,
            error_message=self.error_message,
            metadata=copied_meta,
        )
        memo[id(self)] = clone
        return clone


@dataclass(frozen=True)
class ClaimVerificationResult:
    """Comprehensive claim-level verification result encapsulating verdicts and provenance.

    Attributes:
        claim_id: Deterministic claim identifier from Phase 7A.
        claim_text: Normalized text of the factual claim.
        verdict: ClaimVerificationVerdict outcome.
        confidence: Normalized confidence metric for the verdict.
        alignment_status: EvidenceAlignmentStatus from Phase 7B.2.
        alignment_method: Technique used to associate evidence ('explicit_citation', 'semantic_fallback', etc.).
        evaluated_candidates: List of CandidateVerificationResult records for all evaluated chunks.
        primary_candidate: Winning or most relevant candidate chunk (if any).
        probabilities: Primary or aggregated probability distribution.
        reason: Explanatory rationale for the verdict synthesis.
        source_citations: Bracketed citation tags extracted from the claim.
        inference_latency_ms: Time spent in model inference in milliseconds.
        is_short_circuited: True if verdict was determined without invoking the neural model.
        metadata: Detailed verification diagnostics.
    """

    claim_id: str
    claim_text: str
    verdict: ClaimVerificationVerdict
    confidence: float
    alignment_status: EvidenceAlignmentStatus
    alignment_method: str = "unaligned"
    evaluated_candidates: list[CandidateVerificationResult] = field(default_factory=list)
    primary_candidate: Optional[CandidateVerificationResult] = None
    probabilities: Optional[NLIProbabilities] = None
    reason: str = ""
    source_citations: list[str] = field(default_factory=list)
    inference_latency_ms: float = 0.0
    is_short_circuited: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate claim verification result attributes."""
        if not isinstance(self.claim_id, str) or not self.claim_id.strip():
            raise ValueError("claim_id must be a non-empty string.")
        if not isinstance(self.claim_text, str) or not self.claim_text.strip():
            raise ValueError("claim_text must be a non-empty string.")
        if not isinstance(self.verdict, ClaimVerificationVerdict):
            raise TypeError(f"verdict must be a ClaimVerificationVerdict, got {type(self.verdict).__name__}")
        if not isinstance(self.alignment_status, EvidenceAlignmentStatus):
            raise TypeError(
                f"alignment_status must be an EvidenceAlignmentStatus, got {type(self.alignment_status).__name__}"
            )
        if not isinstance(self.confidence, (int, float)) or math.isnan(self.confidence):
            raise ValueError(f"confidence must be a finite float, got {self.confidence}")

        for ec in self.evaluated_candidates:
            if not isinstance(ec, CandidateVerificationResult):
                raise TypeError(
                    f"evaluated_candidates must contain CandidateVerificationResult, got {type(ec).__name__}"
                )

        object.__setattr__(self, "source_citations", tuple(self.source_citations))
        object.__setattr__(self, "metadata", _make_immutable_mapping(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Convert claim verification result to dictionary representation."""
        return {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "verdict": self.verdict.value,
            "confidence": round(self.confidence, 4),
            "alignment_status": self.alignment_status.value,
            "alignment_method": self.alignment_method,
            "evaluated_candidates": [ec.to_dict() for ec in self.evaluated_candidates],
            "primary_candidate": self.primary_candidate.to_dict() if self.primary_candidate else None,
            "probabilities": self.probabilities.to_dict() if self.probabilities else None,
            "reason": self.reason,
            "source_citations": list(self.source_citations),
            "inference_latency_ms": round(self.inference_latency_ms, 2),
            "is_short_circuited": self.is_short_circuited,
            "metadata": _to_json_serializable(self.metadata),
        }

    def __deepcopy__(self, memo: Optional[dict[int, Any]] = None) -> ClaimVerificationResult:
        """Local deepcopy implementation."""
        if memo is None:
            memo = {}
        if id(self) in memo:
            return memo[id(self)]

        copied_eval_cands = [copy.deepcopy(ec, memo) for ec in self.evaluated_candidates]
        copied_primary = copy.deepcopy(self.primary_candidate, memo) if self.primary_candidate is not None else None
        copied_probs = copy.deepcopy(self.probabilities, memo) if self.probabilities is not None else None
        copied_meta = _make_immutable_mapping(copy.deepcopy(_to_json_serializable(self.metadata), memo))

        clone = ClaimVerificationResult(
            claim_id=self.claim_id,
            claim_text=self.claim_text,
            verdict=self.verdict,
            confidence=self.confidence,
            alignment_status=self.alignment_status,
            alignment_method=self.alignment_method,
            evaluated_candidates=copied_eval_cands,
            primary_candidate=copied_primary,
            probabilities=copied_probs,
            reason=self.reason,
            source_citations=list(self.source_citations),
            inference_latency_ms=self.inference_latency_ms,
            is_short_circuited=self.is_short_circuited,
            metadata=copied_meta,
        )
        memo[id(self)] = clone
        return clone
