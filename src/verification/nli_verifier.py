"""Claim-Level Natural Language Inference (NLI) Verification Engine for AEG-RAG.

Executes claim-level premise-hypothesis textual entailment evaluation on Apple Silicon
using cross-encoder/nli-distilroberta-base with strict sequence budget enforcement,
dynamic label resolution, multi-chunk conflict detection, and alignment short-circuiting.
"""

from __future__ import annotations

import gc
import logging
import math
import time
from typing import Any, Optional

import psutil
import torch

from src.verification.claim_extractor import AtomicClaim
from src.verification.models import (
    CandidateVerificationResult,
    ClaimVerificationResult,
    ClaimVerificationVerdict,
    EvidenceAlignment,
    EvidenceAlignmentStatus,
    EvidenceCandidate,
    NLIProbabilities,
)

logger = logging.getLogger(__name__)

# Verified usable maximum sequence length for cross-encoder/nli-distilroberta-base
DEFAULT_MAX_SEQUENCE_LENGTH: int = 512

# Default provisional classification thresholds
# NOTE: These values are strictly provisional and must be evaluated on labelled RAG benchmark datasets.
DEFAULT_ENTAILMENT_THRESHOLD: float = 0.70
DEFAULT_CONTRADICTION_THRESHOLD: float = 0.70
DEFAULT_NEUTRAL_THRESHOLD: float = 0.50
DEFAULT_CONFLICT_ENTAILMENT_THRESHOLD: float = 0.65
DEFAULT_CONFLICT_CONTRADICTION_THRESHOLD: float = 0.65


class VerificationError(Exception):
    """Base exception for claim verification failures."""
    pass


class ModelLoadError(VerificationError):
    """Raised when the NLI model or tokenizer fails to initialize."""
    pass


class TokenBudgetExceededError(VerificationError):
    """Raised when premise-hypothesis sequence exceeds maximum token budget without truncation."""
    pass


class InferenceError(VerificationError):
    """Raised when neural inference fails on compute device."""
    pass


class NLIVerifier:
    """Production claim-level NLI verification engine for AEG-RAG on Apple Silicon.

    Attributes:
        model_name: Name or path of the Hugging Face cross-encoder model.
        device: Resolved compute device ('mps' or 'cpu').
        batch_size: Batch size for parallel cross-encoder inference.
        max_sequence_length: Maximum allowable tokens for (premise, hypothesis) pairs (512).
        entailment_threshold: Provisional probability cutoff to classify claim as SUPPORTED.
        contradiction_threshold: Provisional probability cutoff to classify claim as CONTRADICTED.
        neutral_threshold: Probability threshold for neutral classification.
        conflict_entailment_threshold: Sensitivity threshold for detecting entailing chunks in
            multi-chunk bundles.
        conflict_contradiction_threshold: Sensitivity threshold for detecting contradicting chunks
            in multi-chunk bundles.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-distilroberta-base",
        device: Optional[str] = None,
        batch_size: int = 4,
        max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
        entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
        contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
        neutral_threshold: float = DEFAULT_NEUTRAL_THRESHOLD,
        conflict_entailment_threshold: float = DEFAULT_CONFLICT_ENTAILMENT_THRESHOLD,
        conflict_contradiction_threshold: float = DEFAULT_CONFLICT_CONTRADICTION_THRESHOLD,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        id2label: Optional[dict[int, str]] = None,
        label2id: Optional[dict[str, int]] = None,
        raise_on_error: bool = False,
    ) -> None:
        """Initialize NLIVerifier with configuration and optional dependency injection.

        Args:
            model_name: HuggingFace model identifier.
            device: Explicit device override ('cpu', 'mps'). Defaults to auto-detecting MPS.
            batch_size: Inference batch size.
            max_sequence_length: Maximum tokens for pair input (512).
            entailment_threshold: Provisional cutoff for SUPPORTED verdict.
            contradiction_threshold: Provisional cutoff for CONTRADICTED verdict.
            neutral_threshold: Provisional cutoff for NOT_ENOUGH_INFO.
            conflict_entailment_threshold: Sensitivity threshold for multi-chunk conflict detection.
            conflict_contradiction_threshold: Sensitivity threshold for multi-chunk conflict detection.
            model: Optional pre-loaded PyTorch model for testing/mocking.
            tokenizer: Optional pre-loaded tokenizer for testing/mocking.
            id2label: Optional label mapping dict for testing.
            label2id: Optional reverse label mapping dict for testing.
            raise_on_error: If True, raise typed VerificationError on model/inference failures;
                if False, return ClaimVerificationResult with VERIFICATION_ERROR verdict.

        Raises:
            ValueError: If configuration parameters are invalid.
        """
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be an integer >= 1, got {batch_size}")
        if not isinstance(max_sequence_length, int) or max_sequence_length < 16:
            raise ValueError(f"max_sequence_length must be an integer >= 16, got {max_sequence_length}")

        for name, val in [
            ("entailment_threshold", entailment_threshold),
            ("contradiction_threshold", contradiction_threshold),
            ("neutral_threshold", neutral_threshold),
            ("conflict_entailment_threshold", conflict_entailment_threshold),
            ("conflict_contradiction_threshold", conflict_contradiction_threshold),
        ]:
            if not isinstance(val, (int, float)) or math.isnan(val) or val <= 0.0 or val >= 1.0:
                raise ValueError(f"{name} must be a float in (0.0, 1.0), got {val}")

        self.model_name = model_name.strip()
        self.batch_size = batch_size
        self.max_sequence_length = max_sequence_length
        self.entailment_threshold = float(entailment_threshold)
        self.contradiction_threshold = float(contradiction_threshold)
        self.neutral_threshold = float(neutral_threshold)
        self.conflict_entailment_threshold = float(conflict_entailment_threshold)
        self.conflict_contradiction_threshold = float(conflict_contradiction_threshold)
        self.raise_on_error = raise_on_error

        # Resolve compute device
        if device is not None:
            dev_str = str(device).strip().lower()
            if dev_str not in ("cpu", "mps"):
                raise ValueError(f"Unsupported device: {device}. Must be 'cpu' or 'mps'.")
            self.device_name = dev_str
        else:
            self.device_name = "mps" if torch.backends.mps.is_available() else "cpu"

        # Lazy model storage
        self._model: Optional[Any] = model
        self._tokenizer: Optional[Any] = tokenizer
        self._id2label: Optional[dict[int, str]] = None
        self._label2id: Optional[dict[str, int]] = None

        if id2label is not None:
            self._id2label = {int(k): str(v).lower() for k, v in id2label.items()}
            self._label2id = {str(v).lower(): int(k) for k, v in id2label.items()}
        elif label2id is not None:
            self._label2id = {str(k).lower(): int(v) for k, v in label2id.items()}
            self._id2label = {int(v): str(k).lower() for k, v in label2id.items()}

        self._is_injected: bool = model is not None and tokenizer is not None

        # Telemetry & Diagnostics
        self.model_load_latency_ms: float = 0.0
        self.total_inference_latency_ms: float = 0.0
        self.last_memory_snapshot: dict[str, float] = {}

        if self._is_injected:
            self._validate_and_register_labels()

    # -------------------------------------------------------------------------
    # Properties & Status
    # -------------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        """Return True if model and tokenizer are currently loaded and ready."""
        return self._model is not None and self._tokenizer is not None

    @property
    def label_mapping(self) -> dict[str, int]:
        """Return active label mapping dictionary (e.g. {'entailment': 1, ...})."""
        return dict(self._label2id or {})

    # -------------------------------------------------------------------------
    # Model Lifecycle Management
    # -------------------------------------------------------------------------

    def ensure_loaded(self) -> None:
        """Explicitly load the NLI model and tokenizer into memory if not already active."""
        if self.is_loaded:
            return

        mem_before = self._get_memory_snapshot()
        t_load_start = time.perf_counter()

        try:
            from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

            logger.info(f"Loading NLI model '{self.model_name}' on device '{self.device_name}'...")

            # 1. Load tokenizer and model config (preferring cached local files)
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                config = AutoConfig.from_pretrained(self.model_name, local_files_only=True)
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, local_files_only=True
                )
            except Exception:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                config = AutoConfig.from_pretrained(self.model_name)
                self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(dtype=torch.float32)

            target_device = torch.device(self.device_name)
            self._model.to(target_device)
            self._model.eval()

            if self.device_name == "mps":
                torch.mps.synchronize()

            # 3. Dynamic label resolution
            if hasattr(config, "id2label") and config.id2label:
                self._id2label = {int(k): str(v).lower() for k, v in config.id2label.items()}
                self._label2id = {str(v).lower(): int(k) for k, v in config.id2label.items()}
            elif hasattr(self._model.config, "id2label") and self._model.config.id2label:
                self._id2label = {int(k): str(v).lower() for k, v in self._model.config.id2label.items()}
                self._label2id = {str(v).lower(): int(k) for k, v in self._model.config.id2label.items()}
            else:
                raise ValueError("Model configuration is missing 'id2label' mapping.")

            self._validate_and_register_labels()

            self.model_load_latency_ms = (time.perf_counter() - t_load_start) * 1000.0
            mem_after = self._get_memory_snapshot()
            self.last_memory_snapshot = {
                "load_rss_before_mb": mem_before["process_rss_mb"],
                "load_rss_after_mb": mem_after["process_rss_mb"],
                "load_rss_delta_mb": round(mem_after["process_rss_mb"] - mem_before["process_rss_mb"], 2),
            }
            logger.info(
                f"NLI model loaded in {self.model_load_latency_ms:.1f}ms. "
                f"RSS: {mem_after['process_rss_mb']} MB (Delta: +{self.last_memory_snapshot['load_rss_delta_mb']} MB)."
            )

        except Exception as exc:
            self.unload_model()
            err_msg = f"Failed to load NLI model '{self.model_name}' on '{self.device_name}': {exc}"
            logger.error(err_msg, exc_info=True)
            raise ModelLoadError(err_msg) from exc

    def unload_model(self) -> None:
        """Clear model/tokenizer references, reset load telemetry, and release allocator cache.

        Note: Calling ``torch.mps.empty_cache()`` only releases cached allocator memory
        after Python references are cleared; it never unloads live Python model objects.
        """
        if self._is_injected:
            # Injected mock objects for unit testing are not wiped
            return

        self._model = None
        self._tokenizer = None
        self._id2label = None
        self._label2id = None
        self.model_load_latency_ms = 0.0
        self.total_inference_latency_ms = 0.0
        self.last_memory_snapshot = {}

        gc.collect()
        if self.device_name == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            try:
                torch.mps.empty_cache()
            except Exception as e:
                logger.debug(f"MPS cache release error: {e}")

        logger.info("NLI model unloaded and resources released.")

    def _validate_and_register_labels(self) -> None:
        """Validate that all three essential NLI labels exist in the model mapping."""
        if not self._label2id:
            raise ModelLoadError("Model label mapping is empty or uninitialized.")

        required_labels = ("contradiction", "entailment", "neutral")
        missing = [lbl for lbl in required_labels if lbl not in self._label2id]
        if missing:
            raise ModelLoadError(
                f"NLI model missing required labels {missing}. Discovered labels: {list(self._label2id.keys())}"
            )

    # -------------------------------------------------------------------------
    # Public Verification API
    # -------------------------------------------------------------------------

    def verify_claim(
        self,
        claim: AtomicClaim,
        alignment: EvidenceAlignment,
    ) -> ClaimVerificationResult:
        """Verify an individual atomic claim against its aligned evidence candidate chunks.

        Short-circuits immediately without neural computation when:
        1. Claim is classified as non-verifiable (meta-discourse, question, refusal).
        2. Alignment status indicates no relevant evidence in the local retrieval pool.
        3. Alignment status indicates uncertain alignment without semantic contribution.
        4. Alignment context is insufficient or candidate pool is empty.

        Args:
            claim: Target AtomicClaim object from Phase 7A.
            alignment: EvidenceAlignment result from Phase 7B.2.

        Returns:
            ClaimVerificationResult encapsulating verdict, confidence, distributions, and provenance.
        """
        if not isinstance(claim, AtomicClaim):
            raise TypeError(f"claim must be an AtomicClaim, got {type(claim).__name__}")
        if not isinstance(alignment, EvidenceAlignment):
            raise TypeError(f"alignment must be an EvidenceAlignment, got {type(alignment).__name__}")

        # ---------------------------------------------------------------------
        # 1. Short-circuit: Non-verifiable claims (conversational, question, refusal)
        # ---------------------------------------------------------------------
        if not claim.is_verifiable:
            reason = (
                f"Claim is classified as non-verifiable (method='{claim.extraction_method}'); "
                f"NLI verification short-circuited."
            )
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                verdict=ClaimVerificationVerdict.UNVERIFIABLE,
                confidence=1.0,
                alignment_status=alignment.status,
                alignment_method=alignment.alignment_method,
                evaluated_candidates=[],
                primary_candidate=None,
                probabilities=None,
                reason=reason,
                source_citations=list(claim.source_citations),
                inference_latency_ms=0.0,
                is_short_circuited=True,
                metadata={
                    "short_circuit_reason": "non_verifiable_claim",
                    "extraction_method": claim.extraction_method,
                },
            )

        # ---------------------------------------------------------------------
        # 2. Short-circuit: Alignment states where evidence is absent or insufficient
        # ---------------------------------------------------------------------
        if alignment.status == EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                verdict=ClaimVerificationVerdict.NOT_ENOUGH_INFO,
                confidence=0.0,
                alignment_status=alignment.status,
                alignment_method=alignment.alignment_method,
                evaluated_candidates=[],
                primary_candidate=None,
                probabilities=None,
                reason=alignment.reason,
                source_citations=list(claim.source_citations),
                inference_latency_ms=0.0,
                is_short_circuited=True,
                metadata={
                    "short_circuit_reason": "no_relevant_evidence",
                    "pool_scope": "local_retrieval_pool_only",
                },
            )

        if alignment.status == EvidenceAlignmentStatus.UNCERTAIN_ALIGNMENT:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                verdict=ClaimVerificationVerdict.NOT_ENOUGH_INFO,
                confidence=0.0,
                alignment_status=alignment.status,
                alignment_method=alignment.alignment_method,
                evaluated_candidates=[],
                primary_candidate=None,
                probabilities=None,
                reason=alignment.reason,
                source_citations=list(claim.source_citations),
                inference_latency_ms=0.0,
                is_short_circuited=True,
                metadata={
                    "short_circuit_reason": "uncertain_alignment",
                    "uncertainty_type": "no_lexical_match_and_no_semantic_scores",
                },
            )

        if alignment.status == EvidenceAlignmentStatus.INSUFFICIENT_CONTEXT:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                verdict=ClaimVerificationVerdict.NOT_ENOUGH_INFO,
                confidence=0.0,
                alignment_status=alignment.status,
                alignment_method=alignment.alignment_method,
                evaluated_candidates=[],
                primary_candidate=None,
                probabilities=None,
                reason=alignment.reason,
                source_citations=list(claim.source_citations),
                inference_latency_ms=0.0,
                is_short_circuited=True,
                metadata={
                    "short_circuit_reason": "insufficient_context",
                },
            )

        if not alignment.candidates:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                verdict=ClaimVerificationVerdict.NOT_ENOUGH_INFO,
                confidence=0.0,
                alignment_status=alignment.status,
                alignment_method=alignment.alignment_method,
                evaluated_candidates=[],
                primary_candidate=None,
                probabilities=None,
                reason="No candidate evidence chunks available for NLI verification.",
                source_citations=list(claim.source_citations),
                inference_latency_ms=0.0,
                is_short_circuited=True,
                metadata={"short_circuit_reason": "empty_candidates_list"},
            )

        # ---------------------------------------------------------------------
        # 3. Model Inference on Aligned Evidence Candidates
        # ---------------------------------------------------------------------
        try:
            self.ensure_loaded()
        except Exception as exc:
            if self.raise_on_error:
                raise
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                verdict=ClaimVerificationVerdict.VERIFICATION_ERROR,
                confidence=0.0,
                alignment_status=alignment.status,
                alignment_method=alignment.alignment_method,
                evaluated_candidates=[],
                primary_candidate=None,
                probabilities=None,
                reason=f"Verification failed due to model load error: {exc}",
                source_citations=list(claim.source_citations),
                inference_latency_ms=0.0,
                is_short_circuited=False,
                metadata={"error": str(exc), "error_type": "ModelLoadError"},
            )

        return self._evaluate_and_synthesize(claim, alignment)

    def verify_all(
        self,
        claim_alignment_pairs: list[tuple[AtomicClaim, EvidenceAlignment]],
    ) -> list[ClaimVerificationResult]:
        """Verify a collection of claims against their corresponding evidence alignments.

        Batches inference across multiple eligible claims while strictly preserving
        candidate-to-claim mappings, diagnostic provenance, and determinism.

        Args:
            claim_alignment_pairs: List of (AtomicClaim, EvidenceAlignment) tuples.

        Returns:
            List of ClaimVerificationResult objects corresponding to input order.
        """
        if not isinstance(claim_alignment_pairs, list):
            raise TypeError(f"claim_alignment_pairs must be a list, got {type(claim_alignment_pairs).__name__}")

        results: list[ClaimVerificationResult] = []
        for claim, alignment in claim_alignment_pairs:
            res = self.verify_claim(claim, alignment)
            results.append(res)
        return results

    # -------------------------------------------------------------------------
    # Internal Evaluation & Multi-Chunk Conflict Synthesis
    # -------------------------------------------------------------------------

    def _evaluate_and_synthesize(
        self,
        claim: AtomicClaim,
        alignment: EvidenceAlignment,
    ) -> ClaimVerificationResult:
        """Evaluate all eligible candidates for a claim and synthesize verdict with conflict detection."""
        # 1. Deduplicate identical chunks to prevent spurious independent corroboration
        seen_cids: set[str] = set()
        unique_candidates: list[EvidenceCandidate] = []
        for cand in alignment.candidates:
            if cand.chunk_id not in seen_cids:
                seen_cids.add(cand.chunk_id)
                unique_candidates.append(cand)

        # If multi-chunk evidence bundle is present and NLI ready, include it for joint entailment evaluation
        if alignment.bundle is not None and alignment.bundle.is_nli_ready and alignment.bundle.candidate_count >= 2:
            bundle = alignment.bundle
            first_c = bundle.candidates[0]
            bundle_cand = EvidenceCandidate(
                chunk_id=bundle.bundle_id,
                text=bundle.combined_text,
                source_id="bundle",
                document_id=first_c.document_id,
                page_number=first_c.page_number,
                retrieval_rank=1,
                relevance_score=1.0,
                score_type="bundle",
                token_count=bundle.pair_token_count,
                is_token_verified=bundle.is_token_verified,
                metadata={
                    "is_bundle": True,
                    "bundled_chunk_ids": bundle.chunk_ids,
                    "candidate_count": bundle.candidate_count,
                },
            )
            if bundle_cand.chunk_id not in seen_cids:
                seen_cids.add(bundle_cand.chunk_id)
                unique_candidates.append(bundle_cand)

        # 2. Tokenize and evaluate each candidate chunk individually
        t0 = time.perf_counter()
        evaluated_candidates: list[CandidateVerificationResult] = []
        pairs_to_infer: list[tuple[int, str, str]] = []  # (index, premise, hypothesis)

        for idx, cand in enumerate(unique_candidates):
            premise = cand.text
            hypothesis = claim.text

            # Check pair token budget including special tokens
            is_valid, token_count = self._verify_pair_tokens(premise, hypothesis)

            if not is_valid:
                # Sequence budget exceeded: record distinct overlength record
                # Sliding-window or chunk truncation is deliberately deferred
                err_msg = (
                    f"Token budget exceeded: pair length {token_count} > {self.max_sequence_length}. "
                    f"Truncation deferred to prevent partial-context hallucination."
                )
                evaluated_candidates.append(
                    CandidateVerificationResult(
                        candidate=cand,
                        probabilities=None,
                        pair_token_count=token_count,
                        is_overlength=True,
                        error_message=err_msg,
                        metadata={
                            "max_sequence_length": self.max_sequence_length,
                            "pair_token_count": token_count,
                            "excess_tokens": token_count - self.max_sequence_length,
                        },
                    )
                )
            else:
                evaluated_candidates.append(
                    CandidateVerificationResult(
                        candidate=cand,
                        probabilities=None,
                        pair_token_count=token_count,
                        is_overlength=False,
                    )
                )
                pairs_to_infer.append((idx, premise, hypothesis))

        # 3. Execute batched neural NLI inference on within-budget pairs
        if pairs_to_infer:
            premises = [p[1] for p in pairs_to_infer]
            hypotheses = [p[2] for p in pairs_to_infer]

            try:
                prob_distributions = self._infer_pairs_batch(premises, hypotheses)
                for (cand_idx, _, _), probs in zip(pairs_to_infer, prob_distributions):
                    prev = evaluated_candidates[cand_idx]
                    evaluated_candidates[cand_idx] = CandidateVerificationResult(
                        candidate=prev.candidate,
                        probabilities=probs,
                        pair_token_count=prev.pair_token_count,
                        is_overlength=False,
                        metadata={"predicted_label": probs.predicted_label},
                    )
            except Exception as exc:
                if self.raise_on_error:
                    raise InferenceError(f"Neural inference failed on device '{self.device_name}': {exc}") from exc
                logger.error(f"Inference error: {exc}", exc_info=True)
                return ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    verdict=ClaimVerificationVerdict.VERIFICATION_ERROR,
                    confidence=0.0,
                    alignment_status=alignment.status,
                    alignment_method=alignment.alignment_method,
                    evaluated_candidates=evaluated_candidates,
                    primary_candidate=None,
                    probabilities=None,
                    reason=f"Neural inference error: {exc}",
                    source_citations=list(claim.source_citations),
                    inference_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    is_short_circuited=False,
                    metadata={"error": str(exc), "error_type": "InferenceError"},
                )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.total_inference_latency_ms += latency_ms

        # 4. Synthesize claim verdict from individual candidate evaluations
        return self._synthesize_claim_verdict(
            claim=claim,
            alignment=alignment,
            evaluated_candidates=evaluated_candidates,
            latency_ms=latency_ms,
        )

    def _synthesize_claim_verdict(
        self,
        claim: AtomicClaim,
        alignment: EvidenceAlignment,
        evaluated_candidates: list[CandidateVerificationResult],
        latency_ms: float,
    ) -> ClaimVerificationResult:
        """Synthesize overall claim verdict enforcing conflict detection and probability thresholds."""
        valid_evals = [c for c in evaluated_candidates if c.probabilities is not None]

        # Explicit relevance gating: separate unlocalized fallback chunks with no sentence overlap
        gated_evals = [
            c for c in evaluated_candidates
            if (
                c.candidate.metadata.get("is_localized") is False
                and c.candidate.metadata.get("localization_fallback_reason") == "no_sentence_overlap_threshold_met"
            ) or c.candidate.metadata.get("is_relevance_gated") is True
        ]
        eligible_evals = [c for c in valid_evals if c not in gated_evals]

        # Case A: No eligible candidates (all candidates gated, exceeded budget, or failed evaluation)
        if not eligible_evals:
            overlength_cands = [c for c in evaluated_candidates if c.is_overlength]
            if overlength_cands:
                primary = overlength_cands[0]
                return ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    verdict=ClaimVerificationVerdict.TOKEN_BUDGET_EXCEEDED,
                    confidence=0.0,
                    alignment_status=alignment.status,
                    alignment_method=alignment.alignment_method,
                    evaluated_candidates=evaluated_candidates,
                    primary_candidate=primary,
                    probabilities=None,
                    reason=(
                        f"All {len(overlength_cands)} aligned evidence candidate(s) exceeded the "
                        f"maximum token budget ({self.max_sequence_length} tokens). Sliding-window chunking "
                        f"deferred without silent truncation."
                    ),
                    source_citations=list(claim.source_citations),
                    inference_latency_ms=latency_ms,
                    is_short_circuited=False,
                    metadata={
                        "token_budget_exceeded": True,
                        "overlength_count": len(overlength_cands),
                        "max_sequence_length": self.max_sequence_length,
                        "pair_token_count": primary.pair_token_count,
                        "excess_tokens": (
                            (primary.pair_token_count - self.max_sequence_length)
                            if primary.pair_token_count is not None
                            else None
                        ),
                    },
                )

            # When all candidates are relevance-gated: return NOT_ENOUGH_INFO
            # Absence of relevant evidence is NEVER interpreted as contradiction!
            best_cand = evaluated_candidates[0] if evaluated_candidates else None
            gated_meta: dict[str, Any] = {
                "relevance_gated_count": len(gated_evals),
                "relevance_gated_candidates": [
                    {
                        "chunk_id": c.candidate.chunk_id,
                        "page_number": c.candidate.page_number,
                        "exclusion_reason": c.candidate.metadata.get(
                            "localization_fallback_reason", "no_sentence_overlap_threshold_met"
                        ),
                    }
                    for c in gated_evals
                ],
                "gating_policy": "absence_of_relevant_evidence_is_not_contradiction",
            }
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                verdict=ClaimVerificationVerdict.NOT_ENOUGH_INFO,
                confidence=0.0,
                alignment_status=alignment.status,
                alignment_method=alignment.alignment_method,
                evaluated_candidates=evaluated_candidates,
                primary_candidate=best_cand,
                probabilities=best_cand.probabilities if best_cand else None,
                reason=(
                    f"No relevant evidence candidates passed sentence-level overlap in supplied chunk(s) "
                    f"{[c.candidate.chunk_id for c in evaluated_candidates]}. "
                    f"Absence of relevant evidence is classified as NOT_ENOUGH_INFO, not contradiction."
                ),
                source_citations=list(claim.source_citations),
                inference_latency_ms=latency_ms,
                is_short_circuited=False,
                metadata=gated_meta,
            )

        # Candidate subsets meeting conflict thresholds - evaluated ONLY on eligible candidates!
        entailing_cands = [
            c for c in eligible_evals
            if c.probabilities.entailment >= self.conflict_entailment_threshold
        ]
        contradicting_cands = [
            c for c in eligible_evals
            if c.probabilities.contradiction >= self.conflict_contradiction_threshold
        ]

        # ---------------------------------------------------------------------
        # Case B: Multi-Chunk Conflict Resolution
        # If at least one chunk strongly entails and another strongly contradicts,
        # return CONFLICTING_EVIDENCE! Maximum entailment MUST NOT override contradiction!
        # Conflict requires genuinely distinct chunks (chunk_id_1 != chunk_id_2);
        # duplicate records of one chunk cannot establish conflict with itself.
        # ---------------------------------------------------------------------
        has_distinct_conflict = any(
            e.candidate.chunk_id != c.candidate.chunk_id
            for e in entailing_cands
            for c in contradicting_cands
        )
        if has_distinct_conflict:
            # Select the pair of distinct chunks with highest combined confidence
            best_pair = None
            best_pair_score = -1.0
            for e in entailing_cands:
                for c in contradicting_cands:
                    if e.candidate.chunk_id != c.candidate.chunk_id:
                        score = e.probabilities.entailment + c.probabilities.contradiction
                        if score > best_pair_score:
                            best_pair_score = score
                            best_pair = (e, c)

            assert best_pair is not None
            top_entail, top_contra = best_pair

            # Pick primary candidate based on higher relative probability
            primary = (
                top_contra
                if top_contra.probabilities.contradiction >= top_entail.probabilities.entailment
                else top_entail
            )

            conflict_reason = (
                f"Conflicting evidence detected across retrieved chunks: chunk '{top_entail.candidate.chunk_id}' "
                f"entails claim (P={top_entail.probabilities.entailment:.4f}), whereas chunk "
                f"'{top_contra.candidate.chunk_id}' directly refutes it "
                f"(P={top_contra.probabilities.contradiction:.4f}). "
                f"Entailment does NOT override contradiction under AEG-RAG verification policy."
            )

            conflict_meta = {
                "conflict_detected": True,
                "entailing_chunks": list(dict.fromkeys(c.candidate.chunk_id for c in entailing_cands)),
                "contradicting_chunks": list(dict.fromkeys(c.candidate.chunk_id for c in contradicting_cands)),
                "entailment_threshold": self.conflict_entailment_threshold,
                "contradiction_threshold": self.conflict_contradiction_threshold,
            }
            if overlength_cands := [c for c in evaluated_candidates if c.is_overlength]:
                conflict_meta["overlength_candidates_omitted"] = len(overlength_cands)
            if gated_evals:
                conflict_meta["relevance_gated_candidates"] = [
                    {
                        "chunk_id": c.candidate.chunk_id,
                        "page_number": c.candidate.page_number,
                        "exclusion_reason": c.candidate.metadata.get(
                            "localization_fallback_reason", "no_sentence_overlap_threshold_met"
                        ),
                    }
                    for c in gated_evals
                ]
                conflict_meta["relevance_gated_count"] = len(gated_evals)

            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                verdict=ClaimVerificationVerdict.CONFLICTING_EVIDENCE,
                confidence=round(
                    max(top_entail.probabilities.entailment, top_contra.probabilities.contradiction), 4
                ),
                alignment_status=alignment.status,
                alignment_method=alignment.alignment_method,
                evaluated_candidates=evaluated_candidates,
                primary_candidate=primary,
                probabilities=primary.probabilities,
                reason=conflict_reason,
                source_citations=list(claim.source_citations),
                inference_latency_ms=latency_ms,
                is_short_circuited=False,
                metadata=conflict_meta,
            )

        # ---------------------------------------------------------------------
        # Case C: Entailment (SUPPORTED)
        # ---------------------------------------------------------------------
        strong_entailing = [
            c for c in eligible_evals
            if c.probabilities.entailment >= self.entailment_threshold
        ]
        if strong_entailing:
            best_entail = max(strong_entailing, key=lambda c: c.probabilities.entailment)
            conf = best_entail.probabilities.entailment

            reason = (
                f"Claim is entailed by evidence chunk '{best_entail.candidate.chunk_id}' "
                f"(P(entailment) = {conf:.4f} >= threshold {self.entailment_threshold})."
            )

            support_meta = {
                "support_status": "entailed",
                "winning_chunk_id": best_entail.candidate.chunk_id,
                "entailment_threshold": self.entailment_threshold,
            }
            if overlength_cands := [c for c in evaluated_candidates if c.is_overlength]:
                support_meta["overlength_candidates_omitted"] = len(overlength_cands)
            if gated_evals:
                support_meta["relevance_gated_candidates"] = [
                    {
                        "chunk_id": c.candidate.chunk_id,
                        "page_number": c.candidate.page_number,
                        "exclusion_reason": c.candidate.metadata.get(
                            "localization_fallback_reason", "no_sentence_overlap_threshold_met"
                        ),
                    }
                    for c in gated_evals
                ]
                support_meta["relevance_gated_count"] = len(gated_evals)

            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                verdict=ClaimVerificationVerdict.SUPPORTED,
                confidence=round(conf, 4),
                alignment_status=alignment.status,
                alignment_method=alignment.alignment_method,
                evaluated_candidates=evaluated_candidates,
                primary_candidate=best_entail,
                probabilities=best_entail.probabilities,
                reason=reason,
                source_citations=list(claim.source_citations),
                inference_latency_ms=latency_ms,
                is_short_circuited=False,
                metadata=support_meta,
            )

        # ---------------------------------------------------------------------
        # Case D: Contradiction (CONTRADICTED)
        # ---------------------------------------------------------------------
        strong_contradicting = [
            c for c in eligible_evals
            if c.probabilities.contradiction >= self.contradiction_threshold
        ]
        if strong_contradicting:
            best_contra = max(strong_contradicting, key=lambda c: c.probabilities.contradiction)
            conf = best_contra.probabilities.contradiction

            reason = (
                f"Claim is refuted by evidence chunk '{best_contra.candidate.chunk_id}' "
                f"(P(contradiction) = {conf:.4f} >= threshold {self.contradiction_threshold})."
            )

            refute_meta = {
                "refutation_status": "contradicted",
                "winning_chunk_id": best_contra.candidate.chunk_id,
                "contradiction_threshold": self.contradiction_threshold,
            }
            if overlength_cands := [c for c in evaluated_candidates if c.is_overlength]:
                refute_meta["overlength_candidates_omitted"] = len(overlength_cands)
            if gated_evals:
                refute_meta["relevance_gated_candidates"] = [
                    {
                        "chunk_id": c.candidate.chunk_id,
                        "page_number": c.candidate.page_number,
                        "exclusion_reason": c.candidate.metadata.get(
                            "localization_fallback_reason", "no_sentence_overlap_threshold_met"
                        ),
                    }
                    for c in gated_evals
                ]
                refute_meta["relevance_gated_count"] = len(gated_evals)

            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                verdict=ClaimVerificationVerdict.CONTRADICTED,
                confidence=round(conf, 4),
                alignment_status=alignment.status,
                alignment_method=alignment.alignment_method,
                evaluated_candidates=evaluated_candidates,
                primary_candidate=best_contra,
                probabilities=best_contra.probabilities,
                reason=reason,
                source_citations=list(claim.source_citations),
                inference_latency_ms=latency_ms,
                is_short_circuited=False,
                metadata=refute_meta,
            )

        # ---------------------------------------------------------------------
        # Case E: Neutral / Insufficient Evidence (NOT_ENOUGH_INFO)
        # Neither entailment nor contradiction reaches threshold.
        # ---------------------------------------------------------------------
        # Pick candidate with highest neutral probability as representative
        best_neutral = max(eligible_evals, key=lambda c: c.probabilities.neutral)
        max_entail = max(c.probabilities.entailment for c in eligible_evals)
        max_contra = max(c.probabilities.contradiction for c in eligible_evals)

        reason = (
            f"Evidence in chunk(s) {[c.candidate.chunk_id for c in eligible_evals]} is neutral or insufficient "
            f"to establish claim truth or falsity (Max P(entailment) = {max_entail:.4f} < {self.entailment_threshold}, "
            f"Max P(contradiction) = {max_contra:.4f} < {self.contradiction_threshold})."
        )

        neutral_meta = {
            "neutral_status": "insufficient_evidence",
            "max_entailment": round(max_entail, 4),
            "max_contradiction": round(max_contra, 4),
        }
        if overlength_cands := [c for c in evaluated_candidates if c.is_overlength]:
            neutral_meta["overlength_candidates_omitted"] = len(overlength_cands)
        if gated_evals:
            neutral_meta["relevance_gated_candidates"] = [
                {
                    "chunk_id": c.candidate.chunk_id,
                    "page_number": c.candidate.page_number,
                    "exclusion_reason": c.candidate.metadata.get(
                        "localization_fallback_reason", "no_sentence_overlap_threshold_met"
                    ),
                }
                for c in gated_evals
            ]
            neutral_meta["relevance_gated_count"] = len(gated_evals)

        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            verdict=ClaimVerificationVerdict.NOT_ENOUGH_INFO,
            confidence=round(best_neutral.probabilities.neutral, 4),
            alignment_status=alignment.status,
            alignment_method=alignment.alignment_method,
            evaluated_candidates=evaluated_candidates,
            primary_candidate=best_neutral,
            probabilities=best_neutral.probabilities,
            reason=reason,
            source_citations=list(claim.source_citations),
            inference_latency_ms=latency_ms,
            is_short_circuited=False,
            metadata=neutral_meta,
        )

    # -------------------------------------------------------------------------
    # Pair Token Verification & Neural Batch Inference
    # -------------------------------------------------------------------------

    def _verify_pair_tokens(self, premise: str, hypothesis: str) -> tuple[bool, int]:
        """Verify the exact sequence length of (premise, hypothesis) including special tokens.

        Returns:
            Tuple of (is_within_budget: bool, exact_token_count: int).
        """
        tok = self._tokenizer
        if tok is None:
            # Fallback character estimation if tokenizer is uninitialized
            est = int((len(premise) + len(hypothesis)) / 3.8) + 4
            return est <= self.max_sequence_length, est

        # Tokenize pair using exact model configuration without silent truncation
        if hasattr(tok, "encode"):
            ids = tok.encode(premise, hypothesis, add_special_tokens=True)
            token_count = len(ids)
        elif callable(tok):
            res = tok(premise, hypothesis, add_special_tokens=True)
            token_count = len(res.get("input_ids", []))
        else:
            token_count = len(premise.split()) + len(hypothesis.split()) + 4

        return token_count <= self.max_sequence_length, token_count

    def _infer_pairs_batch(
        self,
        premises: list[str],
        hypotheses: list[str],
    ) -> list[NLIProbabilities]:
        """Execute batched forward pass and return normalized softmax probability distributions."""
        if not premises:
            return []

        all_probs: list[NLIProbabilities] = []
        batch_size = self.batch_size

        for i in range(0, len(premises), batch_size):
            batch_prem = premises[i:i + batch_size]
            batch_hypo = hypotheses[i:i + batch_size]

            # Tokenize batch
            if hasattr(self._tokenizer, "batch_encode_plus"):
                inputs = self._tokenizer.batch_encode_plus(
                    list(zip(batch_prem, batch_hypo)),
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                )
            elif callable(self._tokenizer):
                # Callable mock tokenizer fallback
                inputs = self._tokenizer(
                    batch_prem,
                    batch_hypo,
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                )
            else:
                raise InferenceError("Active tokenizer does not support batch encoding.")

            # Move inputs to target device
            target_device = torch.device(self.device_name)
            inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}

            # Neural forward pass
            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = getattr(outputs, "logits", outputs)

                # Softmax normalization
                probs_tensor = torch.softmax(logits, dim=-1)

                if self.device_name == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
                    torch.mps.synchronize()

            # Dynamic label mapping resolution
            contra_idx = self._label2id["contradiction"]
            entail_idx = self._label2id["entailment"]
            neutral_idx = self._label2id["neutral"]

            probs_np = probs_tensor.cpu().numpy()
            for row in probs_np:
                p_contra = float(row[contra_idx])
                p_entail = float(row[entail_idx])
                p_neutral = float(row[neutral_idx])

                all_probs.append(
                    NLIProbabilities(
                        entailment=p_entail,
                        neutral=p_neutral,
                        contradiction=p_contra,
                    )
                )

        return all_probs

    @staticmethod
    def _get_memory_snapshot() -> dict[str, float]:
        """Capture process Resident Set Size (RSS) in megabytes."""
        proc = psutil.Process()
        return {
            "process_rss_mb": round(proc.memory_info().rss / (1024.0 * 1024.0), 2),
        }
