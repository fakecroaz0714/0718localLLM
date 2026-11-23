"""End-to-end backend orchestration for claim-level evidence verification."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

from src.generation.generator import GroundedGenerationResult
from src.retrieval.router import RoutedRetrievalResult
from src.verification.claim_extractor import AtomicClaim, ClaimExtractor
from src.verification.evidence_aligner import EvidenceAligner
from src.verification.models import ClaimVerificationResult, ClaimVerificationVerdict, EvidenceAlignment
from src.verification.nli_verifier import NLIVerifier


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
            "verdict_counts": self.counts,
            "claims": [claim.to_dict() for claim in self.claims],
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
        claims = self.claim_extractor.extract_claims(generation)
        ext_ms = (time.perf_counter() - t_ext_0) * 1000.0

        t_align_0 = time.perf_counter()
        alignments = self.evidence_aligner.align_all(
            claims,
            evidence_pool,
            source_references=generation.sources,
        )
        align_ms = (time.perf_counter() - t_align_0) * 1000.0
        if len(alignments) != len(claims):
            raise RuntimeError("EvidenceAligner returned a different number of alignments than claims")

        if not self.enable_nli:
            records: list[ClaimPipelineResult] = []
            for claim, alignment in zip(claims, alignments):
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
                records.append(ClaimPipelineResult(claim, alignment, verification))
            tot_v_ms = (time.perf_counter() - t_v0) * 1000.0
            return AnswerVerificationResult(
                generation=generation,
                claims=records,
                status="nli_disabled",
                extraction_latency_ms=ext_ms,
                alignment_latency_ms=align_ms,
                nli_latency_ms=0.0,
                total_verification_latency_ms=tot_v_ms,
            )

        if self.nli_verifier is None:
            raise RuntimeError("NLIVerifier is required when enable_nli is True")

        t_nli_0 = time.perf_counter()
        pairs = list(zip(claims, alignments))
        verifications = self.nli_verifier.verify_all(pairs)
        nli_ms = (time.perf_counter() - t_nli_0) * 1000.0
        if len(verifications) != len(claims):
            raise RuntimeError("NLIVerifier returned a different number of results than claims")

        records: list[ClaimPipelineResult] = []
        for claim, alignment, verification in zip(claims, alignments, verifications):
            if verification.claim_id != claim.claim_id or verification.claim_id != alignment.claim_id:
                raise RuntimeError(f"Verification result ID mismatch for claim {claim.claim_id!r}")
            records.append(ClaimPipelineResult(claim, alignment, verification))

        verifiable = [record for record in records if record.claim.is_verifiable]
        if not verifiable:
            status = "no_verifiable_claims"
            claims_to_return: list[ClaimPipelineResult] = []
        elif all(record.verification.verdict == ClaimVerificationVerdict.SUPPORTED for record in verifiable):
            status = "supported"
            claims_to_return = records
        else:
            status = "needs_review"
            claims_to_return = records

        tot_v_ms = (time.perf_counter() - t_v0) * 1000.0
        return AnswerVerificationResult(
            generation=generation,
            claims=claims_to_return,
            status=status,
            extraction_latency_ms=ext_ms,
            alignment_latency_ms=align_ms,
            nli_latency_ms=nli_ms,
            total_verification_latency_ms=tot_v_ms,
        )
