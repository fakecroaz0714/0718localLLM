"""End-to-end backend orchestration for claim-level evidence verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any

from src.generation.generator import GroundedGenerationResult
from src.retrieval.router import RoutedRetrievalResult
from src.verification.claim_extractor import AtomicClaim, ClaimExtractor
from src.verification.evidence_aligner import EvidenceAligner
from src.verification.models import (
    ClaimVerificationResult,
    ClaimVerificationVerdict,
    EvidenceAlignment,
    EvidenceAlignmentStatus,
)
from src.verification.nli_verifier import NLIVerifier


@dataclass(frozen=True)
class ExcludedClaimDiagnostic:
    """Record describing an extracted candidate claim excluded as non-verifiable."""

    claim_id: str
    claim_text: str
    extraction_method: str
    reason: str
    source_citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClaimPipelineResult:
    """A claim paired with its alignment and verification outcome."""

    claim: AtomicClaim
    alignment: EvidenceAlignment
    verification: ClaimVerificationResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim.to_dict(),
            "alignment": self.alignment.to_dict(),
            "verification": self.verification.to_dict(),
        }


@dataclass(frozen=True)
class AnswerVerificationResult:
    """Structured verification report that retains the original generated answer."""

    generation: GroundedGenerationResult
    claims: list[ClaimPipelineResult]
    status: str
    extraction_latency_ms: float = 0.0
    alignment_latency_ms: float = 0.0
    nli_latency_ms: float = 0.0
    total_verification_latency_ms: float = 0.0
    extracted_claims: list[AtomicClaim] = field(default_factory=list)
    verifiable_claims: list[AtomicClaim] = field(default_factory=list)
    excluded_claims: list[ExcludedClaimDiagnostic] = field(default_factory=list)

    @property
    def extracted_claim_count(self) -> int:
        """Total candidate claims emitted by ClaimExtractor prior to eligibility filtering."""
        return len(self.extracted_claims) if self.extracted_claims else len(self.claims)

    @property
    def verifiable_claim_count(self) -> int:
        """Count of eligible verifiable claims entering alignment and NLI/NLI_DISABLED handling."""
        if self.verifiable_claims or self.extracted_claims or self.excluded_claims:
            return len(self.verifiable_claims)
        return sum(1 for item in self.claims if item.claim.is_verifiable)

    @property
    def excluded_claim_count(self) -> int:
        """Count of non-verifiable candidates (abstention, question, fragment) excluded from NLI."""
        if self.excluded_claims or self.extracted_claims:
            return len(self.excluded_claims)
        return sum(1 for item in self.claims if not item.claim.is_verifiable)

    @property
    def counts(self) -> dict[str, int]:
        """Return counts by claim verification verdict."""
        result = {verdict.value: 0 for verdict in ClaimVerificationVerdict}
        for item in self.claims:
            result[item.verification.verdict.value] += 1
        return result

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report, including all candidate provenance and diagnostics."""
        return {
            "generation": self.generation.to_dict(),
            "answer": self.generation.answer,
            "status": self.status,
            "claim_count": len(self.claims),
            "extracted_claim_count": self.extracted_claim_count,
            "verifiable_claim_count": self.verifiable_claim_count,
            "excluded_claim_count": self.excluded_claim_count,
            "verdict_counts": self.counts,
            "claims": [claim.to_dict() for claim in self.claims],
            "excluded_claims": [item.to_dict() for item in self.excluded_claims],
            "extraction_latency_ms": round(self.extraction_latency_ms, 2),
            "alignment_latency_ms": round(self.alignment_latency_ms, 2),
            "nli_latency_ms": round(self.nli_latency_ms, 2),
            "total_verification_latency_ms": round(self.total_verification_latency_ms, 2),
        }


class ClaimVerificationPipeline:
    """Coordinate claim extraction, evidence alignment, and NLI verification.

    Components are injectable so orchestration can be tested without loading model
    weights. The original generated answer is preserved; this class does not rewrite it.
    """

    def __init__(
        self,
        claim_extractor: ClaimExtractor | None = None,
        evidence_aligner: EvidenceAligner | None = None,
        nli_verifier: NLIVerifier | None = None,
        enable_nli: bool = True,
    ) -> None:
        self.claim_extractor = claim_extractor or ClaimExtractor()
        self.evidence_aligner = evidence_aligner or EvidenceAligner()
        self.enable_nli = enable_nli
        if self.enable_nli:
            self.nli_verifier = nli_verifier or NLIVerifier()
        else:
            self.nli_verifier = nli_verifier

    def _exclusion_reason(self, claim: AtomicClaim) -> str:
        """Resolve an exclusion reason for a non-verifiable candidate claim."""
        classifier = getattr(self.claim_extractor, "classify_exclusion_reason", None)
        if callable(classifier):
            reason = classifier(claim)
            if isinstance(reason, str) and reason:
                return reason
        return f"non_verifiable_{claim.extraction_method}"

    def _build_non_verifiable_record(self, claim: AtomicClaim, exclusion_reason: str) -> ClaimPipelineResult:
        """Create a uniform UNVERIFIABLE record without invoking aligner or NLI."""
        alignment = EvidenceAlignment(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            status=EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE,
            candidates=[],
            bundle=None,
            source_citations=list(claim.source_citations),
            alignment_method="skipped_non_verifiable",
            reason=f"Skipped alignment for non-verifiable candidate ({exclusion_reason}).",
            is_nli_ready=False,
        )
        verification = ClaimVerificationResult(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            verdict=ClaimVerificationVerdict.UNVERIFIABLE,
            confidence=0.0,
            alignment_status=alignment.status,
            alignment_method=alignment.alignment_method,
            reason=(
                f"Candidate excluded from verification ({exclusion_reason}; "
                f"method='{claim.extraction_method}')."
            ),
            source_citations=list(claim.source_citations),
            inference_latency_ms=0.0,
            is_short_circuited=True,
            metadata={"exclusion_reason": exclusion_reason, "extraction_method": claim.extraction_method},
        )
        return ClaimPipelineResult(claim, alignment, verification)

    def _extract_and_filter_claims(
        self,
        generation: GroundedGenerationResult,
    ) -> tuple[list[AtomicClaim], list[AtomicClaim], list[ExcludedClaimDiagnostic], dict[str, str]]:
        """Shared extraction and eligibility filtering executed identically regardless of enable_nli."""
        extracted_claims = self.claim_extractor.extract_claims(generation)
        verifiable_claims: list[AtomicClaim] = []
        excluded_claims: list[ExcludedClaimDiagnostic] = []
        exclusion_reasons_by_id: dict[str, str] = {}

        for claim in extracted_claims:
            if claim.is_verifiable:
                verifiable_claims.append(claim)
            else:
                reason = self._exclusion_reason(claim)
                exclusion_reasons_by_id[claim.claim_id] = reason
                excluded_claims.append(
                    ExcludedClaimDiagnostic(
                        claim_id=claim.claim_id,
                        claim_text=claim.text,
                        extraction_method=claim.extraction_method,
                        reason=reason,
                        source_citations=list(claim.source_citations),
                    )
                )

        return extracted_claims, verifiable_claims, excluded_claims, exclusion_reasons_by_id

    def verify(
        self,
        generation: GroundedGenerationResult,
        evidence_pool: list[Any] | RoutedRetrievalResult,
    ) -> AnswerVerificationResult:
        """Verify claims in a generated answer against its corresponding retrieval pool."""
        if not isinstance(generation, GroundedGenerationResult):
            raise TypeError("generation must be a GroundedGenerationResult")

        t_v0 = time.perf_counter()
        t_ext_0 = time.perf_counter()
        extracted_claims, verifiable_claims, excluded_claims, exclusion_reasons = (
            self._extract_and_filter_claims(generation)
        )
        ext_ms = (time.perf_counter() - t_ext_0) * 1000.0

        # Shared early exit: canonical abstentions, fragments-only, or ineligible generation
        # outcomes produce zero verifiable claims identically in NLI-enabled and NLI-disabled modes.
        if not verifiable_claims:
            tot_v_ms = (time.perf_counter() - t_v0) * 1000.0
            return AnswerVerificationResult(
                generation=generation,
                claims=[],
                status="no_verifiable_claims",
                extraction_latency_ms=ext_ms,
                alignment_latency_ms=0.0,
                nli_latency_ms=0.0,
                total_verification_latency_ms=tot_v_ms,
                extracted_claims=extracted_claims,
                verifiable_claims=[],
                excluded_claims=excluded_claims,
            )

        t_align_0 = time.perf_counter()
        verifiable_alignments = self.evidence_aligner.align_all(
            verifiable_claims,
            evidence_pool,
            source_references=generation.sources,
        )
        align_ms = (time.perf_counter() - t_align_0) * 1000.0
        if len(verifiable_alignments) != len(verifiable_claims):
            raise RuntimeError("EvidenceAligner returned a different number of alignments than claims")

        verifiable_by_id: dict[str, ClaimPipelineResult] = {}

        if not self.enable_nli:
            for claim, alignment in zip(verifiable_claims, verifiable_alignments):
                verification = ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    verdict=ClaimVerificationVerdict.NLI_DISABLED,
                    confidence=0.0,
                    alignment_status=alignment.status,
                    alignment_method=alignment.alignment_method,
                    reason=(
                        "NLI inference disabled by configuration "
                        "(claim extraction and evidence alignment completed)."
                    ),
                    source_citations=claim.source_citations,
                    inference_latency_ms=0.0,
                    is_short_circuited=True,
                )
                verifiable_by_id[claim.claim_id] = ClaimPipelineResult(claim, alignment, verification)
            nli_ms = 0.0
            status = "nli_disabled"
        else:
            if self.nli_verifier is None:
                raise RuntimeError("NLIVerifier is required when enable_nli is True")

            t_nli_0 = time.perf_counter()
            pairs = list(zip(verifiable_claims, verifiable_alignments))
            verifications = self.nli_verifier.verify_all(pairs)
            nli_ms = (time.perf_counter() - t_nli_0) * 1000.0
            if len(verifications) != len(verifiable_claims):
                raise RuntimeError("NLIVerifier returned a different number of results than claims")

            for claim, alignment, verification in zip(verifiable_claims, verifiable_alignments, verifications):
                if verification.claim_id != claim.claim_id or verification.claim_id != alignment.claim_id:
                    raise RuntimeError(f"Verification result ID mismatch for claim {claim.claim_id!r}")
                verifiable_by_id[claim.claim_id] = ClaimPipelineResult(claim, alignment, verification)

            if all(
                verifiable_by_id[c.claim_id].verification.verdict == ClaimVerificationVerdict.SUPPORTED
                for c in verifiable_claims
            ):
                status = "supported"
            else:
                status = "needs_review"

        # Merge verified/NLI_DISABLED claims and short-circuited non-verifiable claims in extraction order
        records: list[ClaimPipelineResult] = []
        for claim in extracted_claims:
            if claim.is_verifiable:
                records.append(verifiable_by_id[claim.claim_id])
            else:
                records.append(self._build_non_verifiable_record(claim, exclusion_reasons[claim.claim_id]))

        tot_v_ms = (time.perf_counter() - t_v0) * 1000.0
        return AnswerVerificationResult(
            generation=generation,
            claims=records,
            status=status,
            extraction_latency_ms=ext_ms,
            alignment_latency_ms=align_ms,
            nli_latency_ms=nli_ms,
            total_verification_latency_ms=tot_v_ms,
            extracted_claims=extracted_claims,
            verifiable_claims=verifiable_claims,
            excluded_claims=excluded_claims,
        )
