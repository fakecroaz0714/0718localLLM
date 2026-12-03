"""Evidence verification modules for AEG-RAG.

Includes atomic claim extraction, evidence alignment, NLI verifier,
multi-chunk context bundling, and self-correction/abstention mechanisms.
"""

from src.verification.claim_extractor import (
    AtomicClaim,
    ClaimExtractor,
)
from src.verification.evidence_aligner import EvidenceAligner
from src.verification.models import (
    CandidateVerificationResult,
    ClaimVerificationResult,
    ClaimVerificationVerdict,
    EvidenceAlignment,
    EvidenceAlignmentStatus,
    EvidenceBundle,
    EvidenceCandidate,
    NLIProbabilities,
)
from src.verification.nli_verifier import (
    InferenceError,
    ModelLoadError,
    NLIVerifier,
    TokenBudgetExceededError,
    VerificationError,
)
from src.verification.pipeline import (
    AnswerVerificationResult,
    ClaimPipelineResult,
    ClaimVerificationPipeline,
    ExcludedClaimDiagnostic,
)

__all__ = [
    "AtomicClaim",
    "AnswerVerificationResult",
    "CandidateVerificationResult",
    "ClaimExtractor",
    "ClaimVerificationResult",
    "ClaimPipelineResult",
    "ClaimVerificationPipeline",
    "ExcludedClaimDiagnostic",
    "ClaimVerificationVerdict",
    "EvidenceAligner",
    "EvidenceAlignment",
    "EvidenceAlignmentStatus",
    "EvidenceBundle",
    "EvidenceCandidate",
    "InferenceError",
    "ModelLoadError",
    "NLIProbabilities",
    "NLIVerifier",
    "TokenBudgetExceededError",
    "VerificationError",
]
