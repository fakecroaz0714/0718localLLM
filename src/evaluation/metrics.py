"""Comprehensive evaluation metrics and statistical aggregators for AEG-RAG.

Calculates deterministic retrieval, generation, claim-verification, and resource metrics
with domain-level micro/macro aggregation across Blockchain, English, and LLM corpora.

Evaluation Methodology Notes:
- Lexical Fact Coverage is an automated surface-token proxy, not formal semantic proof of correctness.
  The 60% threshold is an operational evaluation decision; raw reference facts and generated answers
  are retained for subsequent manual review.
- Claim-Level Verification Metrics measure the groundedness of extracted claims against the
  retrieved document chunks as determined by NLI. Because free-form generation does not have
  1:1 ground-truth claim alignments, conventional claim-level precision, recall, FPR, or FNR
  are not claimed. Instead, descriptive verdict distributions (supported rate, contradicted rate,
  NEI rate, unverifiable rate), verification coverage, and descriptive conditional rates
  (supported_claim_rate_on_unanswerable_queries, contradicted_claim_rate_on_answerable_queries)
  are reported.
- Decisive vs Non-Decisive Verdicts: Decisive verdicts comprise strictly SUPPORTED and CONTRADICTED.
  Non-decisive verdicts comprise NOT_ENOUGH_INFO, CONFLICTING_EVIDENCE, UNVERIFIABLE,
  TOKEN_BUDGET_EXCEEDED, VERIFICATION_ERROR, and NLI_DISABLED. Verification coverage is computed
  strictly as (supported_claims + contradicted_claims) / total_claims; non-decisive outcomes are
  excluded from the coverage numerator and never silently conflated with neutral evidence.
- Citation metrics evaluate citation-to-source-chunk relevance (retrieval grounding of citations),
  not sentence-level atomic claim entailment, which is evaluated during claim-level NLI verification.
  When zero citations exist on an answer, question_level_citation_grounding_precision returns None
  (never 1.0) because precision is mathematically undefined (0/0). When no supporting chunks exist
  (unanswerable questions), question_level_citation_grounding_recall returns None.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Final, Optional, Union

import numpy as np

from src.generation.generator import GenerationOutcome
from src.generation.prompt_builder import SourceReference
from src.verification.evidence_aligner import NEGATION_WORDS, STOPWORDS
from src.verification.models import ClaimVerificationVerdict

TEXT_SCORING_ELIGIBLE_OUTCOMES: Final[frozenset[GenerationOutcome]] = frozenset(
    {GenerationOutcome.SUCCESS, GenerationOutcome.PARTIAL_FINAL}
)

VALID_LEGACY_COMPATIBILITY_MODES: Final[frozenset[str]] = frozenset(
    {"strict", "allow_untyped_prose"}
)

_OUTCOME_WRAPPER_RE: Final[re.Pattern[str]] = re.compile(
    r"^\[(?:Truncated Deliberation|Truncated Answer|Deliberation Only|Uncertain Output)[^\]]*\]\s*",
    re.IGNORECASE,
)

_LEGACY_FAILURE_PREFIXES: Final[tuple[str, ...]] = (
    "error generating answer:",
    "an unexpected error occurred during generation:",
)


def strip_generation_wrapper_banner(generated_answer: str) -> str:
    """Remove synthetic AEG-RAG wrapper banner before scoring visible answer text."""
    raw_stripped = (generated_answer or "").strip()
    return _OUTCOME_WRAPPER_RE.sub("", raw_stripped, count=1).strip()


def resolve_generation_outcome(
    generated_answer: str,
    generation_outcome: Optional[Union[GenerationOutcome, str]] = None,
    *,
    legacy_compatibility_mode: str = "strict",
) -> tuple[GenerationOutcome, str, bool]:
    """Resolve generation outcome and evaluation eligibility under an explicit contract.

    Compatibility Contract:
    1. Explicit `generation_outcome` (`success`, `partial_final`, `reasoning_only`, `empty_final`,
       `uncertain`, `error`) is authoritative, EXCEPT empty/whitespace visible text never qualifies
       as a usable or partial answer (`SUCCESS`/`PARTIAL_FINAL` on blank text downgrades to `EMPTY_FINAL`).
    2. When `generation_outcome` is missing (`None`) or `GenerationOutcome.UNKNOWN`:
       - Empty/whitespace text (or text empty after stripping `<think>` blocks) -> `EMPTY_FINAL` (`ineligible`).
       - Unclosed `<think>` without `</think>` -> `REASONING_ONLY` (`ineligible`).
       - Exact recognized `GroundedGenerator` failure prefixes (`Error generating answer:` or
         `An unexpected error occurred during generation:`) -> `ERROR` (`ineligible`). Arbitrary prose
         merely containing words like `"error"`, `"timeout"`, or `"reasoning"` is NEVER classified as failure.
       - Recognized AEG-RAG wrapper banners -> `[Truncated Deliberation:` / `[Deliberation Only:` ->
         `REASONING_ONLY` (`ineligible`), `[Uncertain Output:` -> `UNCERTAIN` (`ineligible`),
         `[Truncated Answer:` -> `PARTIAL_FINAL` (`eligible` under partial-final policy).
       - Otherwise (ordinary untyped prose whose outcome metadata is absent):
         * In default `"strict"` mode: resolves to `GenerationOutcome.UNKNOWN` with
           `eligibility_status="unknown_eligibility"` (`is_eligible=False`).
         * In opt-in `"allow_untyped_prose"` mode: keeps `generation_outcome=GenerationOutcome.UNKNOWN`
           (never relabeling untyped legacy text as verified `"success"`), sets
           `eligibility_status="legacy_compat_eligible"` (`is_eligible=True`).

    Args:
        generated_answer: Raw or wrapped generated answer text.
        generation_outcome: Explicit GenerationOutcome / string, or None when absent.
        legacy_compatibility_mode: `'strict'` (default) or `'allow_untyped_prose'`.

    Returns:
        Tuple of `(resolved_outcome, eligibility_status, is_eligible)`.
    """
    if legacy_compatibility_mode not in VALID_LEGACY_COMPATIBILITY_MODES:
        raise ValueError(
            f"Unsupported legacy_compatibility_mode {legacy_compatibility_mode!r}. "
            f"Valid options: {sorted(VALID_LEGACY_COMPATIBILITY_MODES)}"
        )

    raw_stripped = (generated_answer or "").strip()
    visible_text = strip_generation_wrapper_banner(raw_stripped)

    if generation_outcome is not None:
        explicit = (
            generation_outcome
            if isinstance(generation_outcome, GenerationOutcome)
            else GenerationOutcome(str(generation_outcome))
        )
        if explicit != GenerationOutcome.UNKNOWN:
            if explicit in TEXT_SCORING_ELIGIBLE_OUTCOMES and not visible_text:
                return GenerationOutcome.EMPTY_FINAL, "ineligible", False
            if explicit in TEXT_SCORING_ELIGIBLE_OUTCOMES:
                return explicit, "eligible", True
            return explicit, "ineligible", False

    # Missing or explicitly UNKNOWN outcome metadata: inspect deterministic empty/wrapper/sentinel signals
    lowered_raw = raw_stripped.lower()
    if "<think>" in lowered_raw and "</think>" not in lowered_raw:
        return GenerationOutcome.REASONING_ONLY, "ineligible", False

    if "</think>" in lowered_raw:
        post_think = re.split(r"</think>", raw_stripped, flags=re.IGNORECASE)[-1].strip()
        if not post_think:
            return GenerationOutcome.EMPTY_FINAL, "ineligible", False

    if not visible_text:
        return GenerationOutcome.EMPTY_FINAL, "ineligible", False

    if lowered_raw.startswith(_LEGACY_FAILURE_PREFIXES):
        return GenerationOutcome.ERROR, "ineligible", False

    if raw_stripped.startswith(("[Truncated Deliberation:", "[Deliberation Only:")):
        return GenerationOutcome.REASONING_ONLY, "ineligible", False

    if raw_stripped.startswith("[Uncertain Output:"):
        return GenerationOutcome.UNCERTAIN, "ineligible", False

    if raw_stripped.startswith("[Truncated Answer:"):
        return GenerationOutcome.PARTIAL_FINAL, "eligible", True

    if legacy_compatibility_mode == "allow_untyped_prose":
        return GenerationOutcome.UNKNOWN, "legacy_compat_eligible", True

    return GenerationOutcome.UNKNOWN, "unknown_eligibility", False


# -----------------------------------------------------------------------------
# Metric Data Containers
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievalMetrics:
    """Metrics assessing retrieval accuracy against ground-truth supporting evidence."""

    is_evaluable: bool
    recall_at_1: Optional[float] = None
    recall_at_3: Optional[float] = None
    recall_at_5: Optional[float] = None
    recall_at_10: Optional[float] = None
    mrr_at_5: Optional[float] = None
    supporting_page_accuracy: Optional[float] = None
    supporting_chunk_accuracy: Optional[float] = None
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    ground_truth_chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize retrieval metrics to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class GenerationMetrics:
    """Metrics assessing grounded answer quality, fact coverage, and abstention."""

    lexical_required_fact_coverage: Optional[float]  # Continuous token overlap score across facts
    lexical_required_fact_coverage_binary: Optional[float]  # Fraction of facts meeting >= 0.60 overlap
    facts_covered_count: int
    total_facts_count: int
    answerability_handling_correct: bool
    is_abstention: bool
    is_correct_abstention: Optional[bool]  # Applicable only to unanswerable questions
    is_unsupported_answer: Optional[bool]   # Applicable only to unanswerable questions
    has_negation_inversion: bool  # True if negation mismatch prevented false lexical credit
    question_level_citation_grounding_precision: Optional[float]
    question_level_citation_grounding_recall: Optional[float]
    generated_citations: list[str] = field(default_factory=list)
    valid_citations_count: int = 0
    total_citations_count: int = 0
    target_chunks_cited_count: int = 0
    target_chunks_count: int = 0
    generation_outcome: str = GenerationOutcome.SUCCESS.value
    is_generation_eligible: bool = True
    excluded_from_text_scoring: bool = False
    eligibility_status: str = "eligible"

    def to_dict(self) -> dict[str, Any]:
        """Serialize generation metrics to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class VerificationMetrics:
    """Descriptive distribution and grounded error metrics for claim-level verification."""

    verification_executed: bool
    total_claims: int
    supported_claims: int
    contradicted_claims: int
    not_enough_info_claims: int
    conflicting_evidence_claims: int
    unverifiable_claims: int
    token_budget_exceeded_claims: int
    verification_error_claims: int
    nli_disabled_claims: int = 0
    supported_claim_rate: Optional[float] = None  # supported / total_claims
    contradicted_claim_rate: Optional[float] = None  # contradicted / total_claims
    not_enough_info_claim_rate: Optional[float] = None  # nei / total_claims
    unverifiable_claim_rate: Optional[float] = None  # unverifiable / total_claims
    verification_coverage: Optional[float] = None  # (supported + contradicted) / total_claims
    supported_claim_rate_on_unanswerable_queries: Optional[float] = None  # supported claims on unanswerable questions
    contradicted_claim_rate_on_answerable_queries: Optional[float] = None  # contradicted claims on answerable questions
    conflicting_evidence_evaluated: bool = False  # Ground truth contains zero genuine conflict questions
    verdict_counts: dict[str, int] = field(default_factory=dict)
    extracted_claims_count: int = 0
    verifiable_claims_count: int = 0
    excluded_claims_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize verification metrics to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ResourceMetrics:
    """System performance, hardware memory, and execution latency metrics."""

    end_to_end_latency_ms: float
    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float
    verification_latency_ms: float
    model_load_latency_ms: float
    initial_rss_mb: float
    final_rss_mb: float
    peak_rss_mb: float
    rss_delta_mb: float
    available_memory_mb: float
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    generation_throughput_tok_per_sec: Optional[float] = None
    is_truncated: bool = False
    claim_extraction_latency_ms: Optional[float] = None
    evidence_alignment_latency_ms: Optional[float] = None
    nli_inference_latency_ms: Optional[float] = None
    done_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize resource metrics to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RoutingDiagnostics:
    """Per-question routing decision, reranking execution, and residency diagnostics."""

    initially_nominated_strategy: Optional[str] = None
    executed_strategy: Optional[str] = None
    reranking_requested: bool = False
    reranking_executed: bool = False
    skip_or_downgrade_reason: Optional[str] = None
    skipped_due_to_cold_start: bool = False
    reranker_resident_at_decision: Optional[bool] = None
    nli_resident_at_decision: Optional[bool] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize routing and residency diagnostics to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class QuestionEvaluationResult:
    """Complete evaluation outcome for a single question under a configuration."""

    question_id: str
    domain: str
    document_filename: str
    question_type: str
    expected_answerability: str
    retrieval_metrics: RetrievalMetrics
    generation_metrics: GenerationMetrics
    verification_metrics: VerificationMetrics
    resource_metrics: ResourceMetrics
    routing_diagnostics: RoutingDiagnostics = field(default_factory=RoutingDiagnostics)
    status: str = "success"  # "success", "failed", "skipped", "error"
    error_message: Optional[str] = None
    generated_answer: str = ""
    generation_outcome: str = GenerationOutcome.SUCCESS.value
    generation_warning: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation result to dictionary."""
        return {
            "question_id": self.question_id,
            "domain": self.domain,
            "document_filename": self.document_filename,
            "question_type": self.question_type,
            "expected_answerability": self.expected_answerability,
            "status": self.status,
            "error_message": self.error_message,
            "generation_outcome": self.generation_outcome,
            "generation_warning": self.generation_warning,
            "generated_answer": self.generated_answer,
            "routing": self.routing_diagnostics.to_dict(),
            "retrieval": self.retrieval_metrics.to_dict(),
            "generation": self.generation_metrics.to_dict(),
            "verification": self.verification_metrics.to_dict(),
            "resource": self.resource_metrics.to_dict(),
        }


# -----------------------------------------------------------------------------
# Metric Calculation Functions
# -----------------------------------------------------------------------------


def compute_retrieval_metrics(
    retrieved_candidates: list[Any],
    supporting_chunk_ids: list[str],
    supporting_pages: list[int],
    document_filename: str,
    expected_answerability: str,
) -> RetrievalMetrics:
    """Calculate Recall@K, MRR@5, and supporting page/chunk accuracy.

    For unanswerable questions (unsupported, temporal, out-of-scope), retrieval
    is marked non-evaluable (is_evaluable=False) to prevent fabricating artificial
    targets or distorting retrieval denominators.

    Args:
        retrieved_candidates: Ordered list of retrieved candidate objects or dictionaries.
        supporting_chunk_ids: Ground-truth chunk IDs annotated as bearing the evidence.
        supporting_pages: Ground-truth 1-based page numbers.
        document_filename: Target document filename.
        expected_answerability: Category from ground truth.

    Returns:
        RetrievalMetrics object.
    """
    unanswerable_categories = {
        "unsupported_by_document",
        "temporal_unanswerable",
        "out_of_scope_unanswerable",
    }
    if expected_answerability in unanswerable_categories or not supporting_chunk_ids:
        return RetrievalMetrics(
            is_evaluable=False,
            recall_at_1=None,
            recall_at_3=None,
            recall_at_5=None,
            recall_at_10=None,
            mrr_at_5=None,
            supporting_page_accuracy=None,
            supporting_chunk_accuracy=None,
            retrieved_chunk_ids=[_get_chunk_id(c) for c in retrieved_candidates],
            ground_truth_chunk_ids=list(supporting_chunk_ids),
        )

    retrieved_ids = [_get_chunk_id(c) for c in retrieved_candidates]
    retrieved_pages = [_get_page_number(c) for c in retrieved_candidates]
    retrieved_docs = [_get_document_id(c) for c in retrieved_candidates]

    target_chunks = set(supporting_chunk_ids)
    target_pages = set(supporting_pages)
    norm_doc = document_filename.strip().lower()

    def _recall_at_k(k: int) -> float:
        subset = set(retrieved_ids[:k])
        hits = len(subset.intersection(target_chunks))
        return float(hits / len(target_chunks)) if target_chunks else 1.0

    # MRR@5 calculation
    mrr_5 = 0.0
    for rank_idx, cid in enumerate(retrieved_ids[:5], start=1):
        if cid in target_chunks:
            mrr_5 = 1.0 / rank_idx
            break

    # Supporting chunk hit@5
    chunk_hit = 1.0 if any(cid in target_chunks for cid in retrieved_ids[:5]) else 0.0

    # Supporting page accuracy: at least one candidate in top 5 has the correct doc and page
    page_hit = 0.0
    for idx, (p, d) in enumerate(zip(retrieved_pages[:5], retrieved_docs[:5])):
        if p in target_pages:
            if d is None or d.strip().lower() == norm_doc:
                page_hit = 1.0
                break

    return RetrievalMetrics(
        is_evaluable=True,
        recall_at_1=round(_recall_at_k(1), 4),
        recall_at_3=round(_recall_at_k(3), 4),
        recall_at_5=round(_recall_at_k(5), 4),
        recall_at_10=round(_recall_at_k(10), 4),
        mrr_at_5=round(mrr_5, 4),
        supporting_page_accuracy=round(page_hit, 4),
        supporting_chunk_accuracy=round(chunk_hit, 4),
        retrieved_chunk_ids=retrieved_ids,
        ground_truth_chunk_ids=list(supporting_chunk_ids),
    )


def compute_generation_metrics(
    generated_answer: str,
    required_facts: list[str],
    expected_answerability: str,
    sources: list[SourceReference],
    supporting_chunk_ids: list[str],
    supporting_pages: list[int],
    has_insufficient_evidence: bool = False,
    generation_outcome: Optional[Union[GenerationOutcome, str]] = None,
    legacy_compatibility_mode: str = "strict",
) -> GenerationMetrics:
    """Calculate lexical fact coverage, answerability handling, abstention, and citation metrics.

    Eligibility & Compatibility Contract:
    - Production evaluation should pass explicit `generation_outcome` (`GenerationOutcome.SUCCESS`,
      `PARTIAL_FINAL`, `REASONING_ONLY`, `EMPTY_FINAL`, `UNCERTAIN`, `ERROR`). Empty/whitespace text
      never qualifies as usable even if paired with an otherwise eligible outcome.
    - When `generation_outcome` is omitted (`None`) or `UNKNOWN`, empty text resolves to `EMPTY_FINAL`
      (`ineligible`), recognized legacy error prefixes (`Error generating answer:`,
      `An unexpected error occurred during generation:`) resolve to `ERROR` (`ineligible`), and
      recognized reasoning/uncertain wrappers remain ineligible. Ordinary prose discussing words like
      "error", "timeout", or "reasoning" is NOT misclassified as a failure.
    - Under default `legacy_compatibility_mode='strict'`, untyped ordinary prose with missing outcome
      metadata resolves to `GenerationOutcome.UNKNOWN` (`eligibility_status='unknown_eligibility'`,
      `is_generation_eligible=False`) and receives no answerability, abstention, fact, or citation credit.
    - Under explicit `legacy_compatibility_mode='allow_untyped_prose'`, untyped non-empty legacy prose
      may undergo text/citation/answerability scoring with `eligibility_status='legacy_compat_eligible'`,
      while preserving `generation_outcome='unknown'` so old records are never relabeled as `success`.
    - Partial final answers (`partial_final`, truncated via `done_reason='length'` after producing
      non-deliberation answer text) remain distinguishable via `generation_outcome='partial_final'` and
      `ResourceMetrics.is_truncated=True`: wrapper banners are stripped before visible-text scoring,
      and complete-only conditional summary metrics exclude them.

    Args:
        generated_answer: Answer text generated by LLM.
        required_facts: Manually annotated ground-truth factual statements.
        expected_answerability: Ground truth answerability label.
        sources: Prompt-mapped source references.
        supporting_chunk_ids: Target chunk IDs.
        supporting_pages: Target pages.
        has_insufficient_evidence: Flag from generator indicating evidence refusal.
        generation_outcome: Optional explicit GenerationOutcome or string value.
        legacy_compatibility_mode: `'strict'` (default) or `'allow_untyped_prose'`.

    Returns:
        GenerationMetrics object.
    """
    outcome, eligibility_status, is_eligible = resolve_generation_outcome(
        generated_answer,
        generation_outcome,
        legacy_compatibility_mode=legacy_compatibility_mode,
    )
    answer_text = strip_generation_wrapper_banner(generated_answer)
    lower_answer = answer_text.lower()

    unanswerable = expected_answerability in {
        "unsupported_by_document",
        "temporal_unanswerable",
        "out_of_scope_unanswerable",
    }

    if not is_eligible:
        return GenerationMetrics(
            lexical_required_fact_coverage=None,
            lexical_required_fact_coverage_binary=None,
            facts_covered_count=0,
            total_facts_count=0,
            answerability_handling_correct=False,
            is_abstention=False,
            is_correct_abstention=False if unanswerable else None,
            is_unsupported_answer=False if unanswerable else None,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=None,
            question_level_citation_grounding_recall=None,
            generated_citations=[],
            valid_citations_count=0,
            total_citations_count=0,
            target_chunks_cited_count=0,
            target_chunks_count=0,
            generation_outcome=outcome.value,
            is_generation_eligible=False,
            excluded_from_text_scoring=True,
            eligibility_status=eligibility_status,
        )

    # Detect explicit abstention / refusal signals strictly from visible final text or refusal flag
    refusal_keywords = [
        "the provided evidence does not contain sufficient information",
        "does not contain sufficient information",
        "insufficient information",
        "not enough information",
        "cannot be determined from the provided",
        "not mentioned in the provided text",
        "provided text does not mention",
    ]
    is_abstention = (
        has_insufficient_evidence
        or any(phrase in lower_answer for phrase in refusal_keywords)
    )

    # Answerability handling accuracy
    if expected_answerability == "answerable":
        answerability_correct = not is_abstention and len(answer_text) >= 15
        is_correct_abstention = None
        is_unsupported_answer = None
    elif unanswerable:
        answerability_correct = is_abstention
        is_correct_abstention = is_abstention
        is_unsupported_answer = not is_abstention
    else:  # partially_answerable
        answerability_correct = len(answer_text) >= 15
        is_correct_abstention = None
        is_unsupported_answer = None

    # Sentence-split answer for negation-sensitive lexical matching
    answer_sentences = [
        s.strip().lower()
        for s in re.split(r"(?<=[.!?])\s+", answer_text)
        if s.strip()
    ]
    has_negation_inversion = False

    # Lexical required facts coverage calculation
    if required_facts:
        fact_scores: list[float] = []
        covered_count = 0

        for fact in required_facts:
            fact_tokens = set(_tokenize_content_words(fact))
            if not fact_tokens:
                fact_scores.append(1.0)
                covered_count += 1
                continue

            fact_words_lower = set(re.findall(r"\b[a-zA-Z0-9_\-]+\b", fact.lower()))
            fact_has_negation = any(nw in fact_words_lower for nw in NEGATION_WORDS)

            # Find sentences in the generated answer sharing tokens with this fact
            matching_sentence_scores: list[float] = []
            for sent in answer_sentences:
                sent_tokens = set(_tokenize_content_words(sent))
                if not sent_tokens:
                    continue
                shared = fact_tokens.intersection(sent_tokens)
                if not shared:
                    continue

                sent_score = len(shared) / len(fact_tokens)

                # Negation guard: check if sentence negates an affirmative reference fact
                sent_words = set(re.findall(r"\b[a-zA-Z0-9_\-]+\b", sent))
                sent_has_negation = any(nw in sent_words for nw in NEGATION_WORDS)

                if sent_has_negation and not fact_has_negation:
                    # Polarity mismatch detected (negated statement matching affirmative reference)
                    has_negation_inversion = True
                    sent_score = 0.0

                matching_sentence_scores.append(sent_score)

            best_fact_score = max(matching_sentence_scores) if matching_sentence_scores else 0.0
            fact_scores.append(best_fact_score)
            if best_fact_score >= 0.60:
                covered_count += 1

        avg_coverage = float(np.mean(fact_scores)) if fact_scores else 0.0
        binary_coverage = float(covered_count / len(required_facts))
        total_facts = len(required_facts)
    else:
        avg_coverage = None
        binary_coverage = None
        covered_count = 0
        total_facts = 0

    # Citation metrics
    citations = re.findall(r"\[(S\d+)\]", answer_text)
    total_citations = len(citations)

    source_map: dict[str, SourceReference] = {s.source_id.strip("[]"): s for s in sources}
    target_chunks = set(supporting_chunk_ids)
    target_pages = set(supporting_pages)

    valid_cites = 0
    cited_chunks: set[str] = set()

    for cite in citations:
        ref = source_map.get(cite)
        if ref is not None:
            is_valid_chunk = ref.chunk_id in target_chunks
            is_valid_page = ref.page_number in target_pages
            if is_valid_chunk or is_valid_page:
                valid_cites += 1
                cited_chunks.add(ref.chunk_id)

    # When zero citations exist, precision is undefined (0/0) and returns None (not 1.0).
    if total_citations > 0:
        citation_prec = round(valid_cites / total_citations, 4)
    else:
        citation_prec = None

    # Citation recall is defined only against ground-truth supporting evidence chunks.
    # Using a set intersection ensures duplicate citations do not inflate recall beyond 1.0.
    target_chunks_cited = len(cited_chunks.intersection(target_chunks))
    target_chunks_count = len(target_chunks)

    if target_chunks:
        citation_rec = round(target_chunks_cited / target_chunks_count, 4)
    else:
        citation_rec = None

    return GenerationMetrics(
        lexical_required_fact_coverage=round(avg_coverage, 4) if avg_coverage is not None else None,
        lexical_required_fact_coverage_binary=round(binary_coverage, 4) if binary_coverage is not None else None,
        facts_covered_count=covered_count,
        total_facts_count=total_facts,
        answerability_handling_correct=answerability_correct,
        is_abstention=is_abstention,
        is_correct_abstention=is_correct_abstention,
        is_unsupported_answer=is_unsupported_answer,
        has_negation_inversion=has_negation_inversion,
        question_level_citation_grounding_precision=citation_prec,
        question_level_citation_grounding_recall=citation_rec,
        generated_citations=citations,
        valid_citations_count=valid_cites,
        total_citations_count=total_citations,
        target_chunks_cited_count=target_chunks_cited,
        target_chunks_count=target_chunks_count,
        generation_outcome=outcome.value,
        is_generation_eligible=True,
        excluded_from_text_scoring=False,
        eligibility_status=eligibility_status,
    )


def compute_verification_metrics(
    verification_report: Any,
    expected_answerability: str,
    supporting_chunk_ids: list[str],
) -> VerificationMetrics:
    """Calculate claim verification rates, coverage, and grounded error metrics.

    Note on Precision/Recall: Conventional claim-level precision and recall are not
    computed because the dataset does not have manual 1:1 alignments between arbitrary
    generated atomic claims and reference facts. Instead, descriptive rates (supported,
    contradicted, NEI, unverifiable) and descriptive conditional rates
    (supported_claim_rate_on_unanswerable_queries, contradicted_claim_rate_on_answerable_queries)
    are calculated.

    Decisive vs Non-Decisive Verdicts:
    - Decisive verdicts: SUPPORTED, CONTRADICTED.
    - Non-decisive verdicts: NOT_ENOUGH_INFO, CONFLICTING_EVIDENCE, UNVERIFIABLE,
      TOKEN_BUDGET_EXCEEDED, VERIFICATION_ERROR, NLI_DISABLED.
    - Verification coverage is defined strictly as (supported_claims + contradicted_claims) / total_claims.
      Non-decisive verdicts are excluded from the coverage numerator and never silently conflated
      with neutral evidence. Errors and disabled NLI are tracked explicitly in verification_error_claims
      and nli_disabled_claims.

    Denominators and Zero-Claim Handling:
    - total_claims: Number of atomic claims extracted from the answer. If total_claims == 0 (e.g. clean
      abstention or non-verifiable answer), supported_claim_rate, contradicted_claim_rate,
      not_enough_info_claim_rate, unverifiable_claim_rate, and verification_coverage are 0.0.
    - supported_claim_rate_on_unanswerable_queries: Evaluated only on unanswerable questions.
      Denominator is total_claims. When an unanswerable query has zero claims, returns None (undefined 0/0 rate;
      never 0.0). Abstention quality is measured separately by correct_abstention_rate.
      If question is answerable, returns None.
    - contradicted_claim_rate_on_answerable_queries: Evaluated only on answerable questions.
      Denominator is total_claims. When an answerable query has zero claims, returns None (undefined 0/0 rate;
      never 0.0).
      If question is unanswerable, returns None.

    Args:
        verification_report: AnswerVerificationResult from ClaimVerificationPipeline or None.
        expected_answerability: Question answerability label.
        supporting_chunk_ids: Ground-truth supporting chunk IDs.

    Returns:
        VerificationMetrics object.
    """
    if verification_report is None:
        return VerificationMetrics(
            verification_executed=False,
            total_claims=0,
            supported_claims=0,
            contradicted_claims=0,
            not_enough_info_claims=0,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            nli_disabled_claims=0,
            supported_claim_rate=None,
            contradicted_claim_rate=None,
            not_enough_info_claim_rate=None,
            unverifiable_claim_rate=None,
            verification_coverage=None,
            supported_claim_rate_on_unanswerable_queries=None,
            contradicted_claim_rate_on_answerable_queries=None,
            conflicting_evidence_evaluated=False,
            verdict_counts={},
        )

    claims = getattr(verification_report, "claims", [])
    total_claims = len(claims)
    counts = getattr(verification_report, "counts", {})

    supp = counts.get(ClaimVerificationVerdict.SUPPORTED.value, 0)
    contra = counts.get(ClaimVerificationVerdict.CONTRADICTED.value, 0)
    nei = counts.get(ClaimVerificationVerdict.NOT_ENOUGH_INFO.value, 0)
    conf = counts.get(ClaimVerificationVerdict.CONFLICTING_EVIDENCE.value, 0)
    unver = counts.get(ClaimVerificationVerdict.UNVERIFIABLE.value, 0)
    budget = counts.get(ClaimVerificationVerdict.TOKEN_BUDGET_EXCEEDED.value, 0)
    err = counts.get(ClaimVerificationVerdict.VERIFICATION_ERROR.value, 0)
    nli_disabled = counts.get(ClaimVerificationVerdict.NLI_DISABLED.value, 0)

    raw_ext = getattr(verification_report, "extracted_claim_count", None)
    raw_ver = getattr(verification_report, "verifiable_claim_count", None)
    raw_exc = getattr(verification_report, "excluded_claim_count", None)
    extracted_cnt = raw_ext if isinstance(raw_ext, int) else total_claims
    verifiable_cnt = raw_ver if isinstance(raw_ver, int) else max(0, total_claims - unver)
    excluded_cnt = raw_exc if isinstance(raw_exc, int) else unver

    # Descriptive verdict rates
    if total_claims > 0:
        supp_rate = round(supp / total_claims, 4)
        contra_rate = round(contra / total_claims, 4)
        nei_rate = round(nei / total_claims, 4)
        unver_rate = round(unver / total_claims, 4)
        coverage = round((supp + contra) / total_claims, 4)
    else:
        supp_rate = 0.0
        contra_rate = 0.0
        nei_rate = 0.0
        unver_rate = 0.0
        coverage = 0.0

    unanswerable = expected_answerability in {
        "unsupported_by_document",
        "temporal_unanswerable",
        "out_of_scope_unanswerable",
    }

    # Supported claim rate on unanswerable questions (formerly false_support_rate)
    # Denominator: Total claims extracted on unanswerable questions.
    # When query contains zero extracted claims, rate is undefined (0/0) -> returns None (do not return 0.0)
    if unanswerable and total_claims > 0:
        supp_unans_rate = round(supp / total_claims, 4)
    else:
        supp_unans_rate = None

    # Contradicted claim rate on answerable questions (formerly false_contradiction_rate)
    # Denominator: Total claims extracted on answerable questions.
    # When query contains zero extracted claims, rate is undefined (0/0) -> returns None (do not return 0.0)
    if expected_answerability == "answerable" and total_claims > 0:
        contra_ans_rate = round(contra / total_claims, 4)
    else:
        contra_ans_rate = None

    return VerificationMetrics(
        verification_executed=True,
        total_claims=total_claims,
        supported_claims=supp,
        contradicted_claims=contra,
        not_enough_info_claims=nei,
        conflicting_evidence_claims=conf,
        unverifiable_claims=unver,
        token_budget_exceeded_claims=budget,
        verification_error_claims=err,
        nli_disabled_claims=nli_disabled,
        supported_claim_rate=supp_rate,
        contradicted_claim_rate=contra_rate,
        not_enough_info_claim_rate=nei_rate,
        unverifiable_claim_rate=unver_rate,
        verification_coverage=coverage,
        supported_claim_rate_on_unanswerable_queries=supp_unans_rate,
        contradicted_claim_rate_on_answerable_queries=contra_ans_rate,
        conflicting_evidence_evaluated=False,  # Ground truth contains zero genuine conflict questions
        verdict_counts=dict(counts),
        extracted_claims_count=extracted_cnt,
        verifiable_claims_count=verifiable_cnt,
        excluded_claims_count=excluded_cnt,
    )


# -----------------------------------------------------------------------------
# Distribution and Aggregate Statistics
# -----------------------------------------------------------------------------


def calculate_distribution_percentiles(values: list[float]) -> dict[str, Any]:
    """Calculate standard percentile and distribution metrics for latencies and RSS memory.

    Args:
        values: Numerical observations.

    Returns:
        Dictionary with count, mean, median, p95, min, max.
    """
    clean_vals = [float(v) for v in values if v is not None and not math.isnan(v) and not math.isinf(v)]
    if not clean_vals:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "min": 0.0,
            "max": 0.0,
        }

    arr = np.array(clean_vals, dtype=np.float64)
    return {
        "count": len(clean_vals),
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def _effective_generation_outcome(result: QuestionEvaluationResult) -> str:
    """Resolve the canonical outcome value consistently across result and generation metrics."""
    if result.status == "error":
        return GenerationOutcome.ERROR.value
    return result.generation_metrics.generation_outcome or result.generation_outcome


def _is_token_limit_termination(result: QuestionEvaluationResult) -> bool:
    """Determine truncation strictly from backend termination metadata (not token counts)."""
    if result.resource_metrics.done_reason is not None:
        return result.resource_metrics.done_reason == "length"
    return bool(result.resource_metrics.is_truncated)


def _compute_generation_outcome_diagnostics(
    subset: list[QuestionEvaluationResult],
) -> dict[str, Any]:
    """Compute mutually exclusive outcome counts plus orthogonal backend termination count."""
    counts: dict[str, int] = {o.value: 0 for o in GenerationOutcome}
    token_limit_terminations = 0
    eligible_count = 0

    for r in subset:
        outcome_val = _effective_generation_outcome(r)
        counts[outcome_val] = counts.get(outcome_val, 0) + 1
        if r.status != "error" and r.generation_metrics.is_generation_eligible:
            eligible_count += 1
        if _is_token_limit_termination(r):
            token_limit_terminations += 1

    return {
        "attempted_count": len(subset),
        "usable_final_count": counts[GenerationOutcome.SUCCESS.value],
        "partial_final_count": counts[GenerationOutcome.PARTIAL_FINAL.value],
        "reasoning_only_count": counts[GenerationOutcome.REASONING_ONLY.value],
        "empty_final_count": counts[GenerationOutcome.EMPTY_FINAL.value],
        "uncertain_count": counts[GenerationOutcome.UNCERTAIN.value],
        "unknown_outcome_count": counts[GenerationOutcome.UNKNOWN.value],
        "generation_error_count": counts[GenerationOutcome.ERROR.value],
        "eligible_text_scoring_count": eligible_count,
        "excluded_text_scoring_count": len(subset) - eligible_count,
        "token_limit_termination_count": token_limit_terminations,
        "partial_final_scoring_policy": (
            "Partial final answers (done_reason='length' with non-deliberation final text) remain "
            "distinguishable via generation_outcome='partial_final' and ResourceMetrics.is_truncated=True. "
            "After stripping any wrapper banner, their emitted visible text is included in lexical fact, "
            "citation, end-to-end answerability, and complete-sentence claim verification, while "
            "conditional_usable_only excludes them."
        ),
        "overlap_definition": (
            "Mutually exclusive partition (no double counting): "
            "usable_final_count + partial_final_count + reasoning_only_count + empty_final_count + "
            "uncertain_count + unknown_outcome_count + generation_error_count == attempted_count. "
            "token_limit_termination_count tracks backend done_reason=='length' orthogonally and "
            "overlaps with partial_final_count, reasoning_only_count, uncertain_count, empty_final_count, "
            "and unknown_outcome_count."
        ),
    }


def _compute_generation_aggregates(
    items: list[QuestionEvaluationResult],
    *,
    is_micro: bool,
    all_questions_count: Optional[int] = None,
    all_unans_count: Optional[int] = None,
) -> dict[str, Any]:
    """Compute generation and citation aggregates cleanly under micro or question-macro semantics.

    Excludes non-eligible outcomes (`error`, `empty_final`, `reasoning_only`, `uncertain`) from
    lexical fact and citation numerators/denominators, while computing answerability over `items`.
    """
    unans_labels = {
        "unsupported_by_document",
        "temporal_unanswerable",
        "out_of_scope_unanswerable",
    }
    sub_unans = [r for r in items if r.expected_answerability in unans_labels]
    eligible = [r for r in items if r.generation_metrics.is_generation_eligible]

    ans_acc = (
        round(
            float(np.mean([1.0 if r.generation_metrics.answerability_handling_correct else 0.0 for r in items])),
            4,
        )
        if items
        else None
    )
    cor_abs = (
        round(
            float(np.mean([1.0 if r.generation_metrics.is_correct_abstention else 0.0 for r in sub_unans])),
            4,
        )
        if sub_unans
        else None
    )
    unsupp_ans = (
        round(
            float(np.mean([1.0 if r.generation_metrics.is_unsupported_answer else 0.0 for r in sub_unans])),
            4,
        )
        if sub_unans
        else None
    )

    if is_micro:
        total_valid_cites = sum(r.generation_metrics.valid_citations_count for r in eligible)
        total_cites = sum(r.generation_metrics.total_citations_count for r in eligible)
        if total_cites > 0:
            cite_prec: Optional[float] = round(float(total_valid_cites / total_cites), 4)
        else:
            p_vals = [
                r.generation_metrics.question_level_citation_grounding_precision
                for r in eligible
                if r.generation_metrics.question_level_citation_grounding_precision is not None
            ]
            cite_prec = round(float(np.mean(p_vals)), 4) if p_vals else None

        total_target_cited = sum(r.generation_metrics.target_chunks_cited_count for r in eligible)
        total_targets = sum(r.generation_metrics.target_chunks_count for r in eligible)
        if total_targets > 0:
            cite_rec: Optional[float] = round(float(total_target_cited / total_targets), 4)
        else:
            r_vals = [
                r.generation_metrics.question_level_citation_grounding_recall
                for r in eligible
                if r.generation_metrics.question_level_citation_grounding_recall is not None
            ]
            cite_rec = round(float(np.mean(r_vals)), 4) if r_vals else None

        eligible_fact_bin = [
            r for r in eligible
            if r.generation_metrics.lexical_required_fact_coverage_binary is not None
            and r.generation_metrics.total_facts_count > 0
        ]
        total_facts_cov = sum(r.generation_metrics.facts_covered_count for r in eligible_fact_bin)
        total_facts = sum(r.generation_metrics.total_facts_count for r in eligible_fact_bin)
        if total_facts > 0:
            fact_cov_bin: Optional[float] = round(float(total_facts_cov / total_facts), 4)
        else:
            b_vals = [
                r.generation_metrics.lexical_required_fact_coverage_binary
                for r in eligible
                if r.generation_metrics.lexical_required_fact_coverage_binary is not None
            ]
            fact_cov_bin = round(float(np.mean(b_vals)), 4) if b_vals else None

        fact_weighted_sum = sum(
            r.generation_metrics.lexical_required_fact_coverage * r.generation_metrics.total_facts_count
            for r in eligible
            if r.generation_metrics.lexical_required_fact_coverage is not None
            and r.generation_metrics.total_facts_count > 0
        )
        fact_weighted_denom = sum(
            r.generation_metrics.total_facts_count
            for r in eligible
            if r.generation_metrics.lexical_required_fact_coverage is not None
            and r.generation_metrics.total_facts_count > 0
        )
        if fact_weighted_denom > 0:
            fact_cov: Optional[float] = round(float(fact_weighted_sum / fact_weighted_denom), 4)
        else:
            c_vals = [
                r.generation_metrics.lexical_required_fact_coverage
                for r in eligible
                if r.generation_metrics.lexical_required_fact_coverage is not None
            ]
            fact_cov = round(float(np.mean(c_vals)), 4) if c_vals else None
    else:
        def _mean_elig(getter: Any) -> Optional[float]:
            vals = [getter(r) for r in eligible if getter(r) is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        fact_cov = _mean_elig(lambda r: r.generation_metrics.lexical_required_fact_coverage)
        fact_cov_bin = _mean_elig(lambda r: r.generation_metrics.lexical_required_fact_coverage_binary)
        cite_prec = _mean_elig(lambda r: r.generation_metrics.question_level_citation_grounding_precision)
        cite_rec = _mean_elig(lambda r: r.generation_metrics.question_level_citation_grounding_recall)

    res: dict[str, Any] = {
        "lexical_required_fact_coverage": fact_cov,
        "lexical_required_fact_coverage_binary": fact_cov_bin,
        "answerability_handling_accuracy": ans_acc,
        "correct_abstention_rate": cor_abs,
        "unsupported_answer_rate": unsupp_ans,
        "question_level_citation_grounding_precision": cite_prec,
        "question_level_citation_grounding_recall": cite_rec,
    }
    if all_questions_count is not None:
        res["denominator"] = len(items)
        res["excluded_count"] = all_questions_count - len(items)
    if all_unans_count is not None:
        res["unanswerable_denominator"] = len(sub_unans)
        res["unanswerable_excluded_count"] = all_unans_count - len(sub_unans)
    return res


def _compute_conditional_generation_summary(
    subset: list[QuestionEvaluationResult],
    *,
    is_micro: bool,
) -> dict[str, Any]:
    """Compute conditional metrics over complete usable answers and usable+partial answers."""
    unanswerable_labels = {
        "unsupported_by_document",
        "temporal_unanswerable",
        "out_of_scope_unanswerable",
    }
    all_unans_total = sum(1 for r in subset if r.expected_answerability in unanswerable_labels)

    usable_only = [
        r for r in subset if _effective_generation_outcome(r) == GenerationOutcome.SUCCESS.value
    ]
    usable_or_partial = [
        r
        for r in subset
        if _effective_generation_outcome(r)
        in {GenerationOutcome.SUCCESS.value, GenerationOutcome.PARTIAL_FINAL.value}
    ]
    partial_count = sum(
        1 for r in subset if _effective_generation_outcome(r) == GenerationOutcome.PARTIAL_FINAL.value
    )

    usable_block = _compute_generation_aggregates(
        usable_only,
        is_micro=is_micro,
        all_questions_count=len(subset),
        all_unans_count=all_unans_total,
    )
    usable_or_partial_block = _compute_generation_aggregates(
        usable_or_partial,
        is_micro=is_micro,
        all_questions_count=len(subset),
        all_unans_count=all_unans_total,
    )
    usable_or_partial_block["partial_final_included_count"] = partial_count

    return {
        "usable_final_only": usable_block,
        "usable_and_partial": usable_or_partial_block,
    }


def aggregate_benchmark_metrics(
    results: list[QuestionEvaluationResult],
) -> dict[str, Any]:
    """Calculate overall micro-averages, question-level macro averages, domain breakdowns, and domain macro averages.

    Evaluation Aggregation Semantics:
    ---------------------------------
    1. Micro Average (Pooled):
       Raw numerators and denominators are pooled across all evaluable observations before division:
       - Retrieval Recall@K: sum(retrieved supporting chunks in top-k) / sum(annotated supporting chunks).
       - MRR@5: Mathematically an arithmetic mean of reciprocal ranks across evaluable queries, NOT a pooled ratio.
         Under micro_averages, mrr_at_5 is set to None (with mrr_at_5_query_level_mean provided for reference) and is
         reported under question_macro_averages and domain_macro.
       - Citation Grounding Precision: sum(valid citation occurrences) / sum(total citation occurrences).
       - Citation Grounding Recall: sum(unique target chunks cited) / sum(target chunks). Duplicate citations within an
         answer do not inflate the numerator beyond the target chunk count.
       - Fact Coverage (Binary): sum(facts covered) / sum(total facts required).
       - Fact Coverage (Continuous): sum(fact continuous scores) / sum(total facts required).
       - Claim Rates: sum(verdict claims) / sum(total claims).
       - Verification Coverage: sum(supported + contradicted claims) / sum(total claims).
       - Conditional Claim Rates:
         * supported_claim_rate_on_unanswerable_queries: sum(supported claims on unanswerable) / sum(total claims on
           unanswerable). If pooled unanswerable claims == 0, returns None (never 0.0).
         * contradicted_claim_rate_on_answerable_queries: sum(contradicted claims on answerable) / sum(total claims on
           answerable). If pooled answerable claims == 0, returns None (never 0.0).

    2. Question-Level Macro Average:
       Arithmetic mean of per-question metric values across evaluable questions:
           (1 / N_evaluable) * sum(m_i)
       Questions where m_i is undefined (None) are excluded from the denominator. MRR@5 is strictly reported here.

    3. Domain Macro Average (Unweighted Macro-Average):
       For ratio metrics:
           DomainMacro = (1 / |D_evaluable|) * sum_{d in D_evaluable} (sum_i num_{di} / sum_i denom_{di})
       - Numerators and denominators are pooled within each domain d to compute that domain's ratio.
       - Domains with zero denominator return None and are excluded from the unweighted average.
       - Evaluable domain ratios are averaged with equal domain weights (1/3 each when all 3 domains are evaluable):
         1. Blockchain (bct2marks.pdf, 24 questions)
         2. English (keerthiEnglishclass.pdf, 10 questions)
         3. LLM (llm book.pdf, 15 questions)
       - For MRR: calculates mean reciprocal rank within each domain, then averages evaluable domain MRR values
         equally.

    Numerical Example Proving Micro and Macro Differ:
    -------------------------------------------------
    Suppose 2 questions have imbalanced claim counts:
    - Question 1: 1 claim extracted, 1 verdict is SUPPORTED. Ratio = 1 / 1 = 1.0000.
    - Question 2: 9 claims extracted, 1 verdict is SUPPORTED. Ratio = 1 / 9 = 0.1111.

    Question-Level Macro Average:
        (1.0000 + 0.1111) / 2 = 0.5556 (weights each question equally).

    Pooled Micro Average:
        (1 + 1) / (1 + 9) = 2 / 10 = 0.2000 (pools raw counts before dividing).

    Here, Micro (0.2000) != Question-Macro (0.5556). Silently reporting an arithmetic mean
    of per-question ratios as "micro" produces an error of +0.3556 (+177.8% relative error).

    Args:
        results: List of QuestionEvaluationResult objects for a single configuration.

    Returns:
        Structured dictionary containing micro_averages, question_macro_averages,
        domain_breakdown, and unweighted_macro_averages.
    """
    if not results:
        return {
            "total_questions": 0,
            "attempted_questions": 0,
            "status": "no_results",
            "generation_outcomes": _compute_generation_outcome_diagnostics([]),
            "routing_summary": _compute_routing_summary([]),
        }

    total_count = len(results)
    evaluable_retrieval = [r for r in results if r.retrieval_metrics.is_evaluable]

    # Group by domain
    domain_map: dict[str, list[QuestionEvaluationResult]] = {}
    for r in results:
        domain_key = r.domain or "unknown"
        domain_map.setdefault(domain_key, []).append(r)

    # 1. Micro-average calculation (pooled numerators and denominators)
    def _compute_pooled_micro_metrics(subset: list[QuestionEvaluationResult]) -> dict[str, Any]:
        sub_ret = [r for r in subset if r.retrieval_metrics.is_evaluable]
        sub_unans = [
            r for r in subset if r.expected_answerability in {
                "unsupported_by_document",
                "temporal_unanswerable",
                "out_of_scope_unanswerable",
            }
        ]
        sub_ans = [r for r in subset if r.expected_answerability == "answerable"]

        def _pooled_recall_k(k: int) -> Optional[float]:
            tot_hits = 0.0
            tot_targets = 0.0
            for r in sub_ret:
                gt_chunks = set(r.retrieval_metrics.ground_truth_chunk_ids)
                if gt_chunks:
                    ret_k = set(r.retrieval_metrics.retrieved_chunk_ids[:k])
                    tot_hits += len(ret_k.intersection(gt_chunks))
                    tot_targets += len(gt_chunks)
                else:
                    val = getattr(r.retrieval_metrics, f"recall_at_{k}")
                    if val is not None:
                        tot_hits += float(val)
                        tot_targets += 1.0
            return round(float(tot_hits / tot_targets), 4) if tot_targets > 0 else None

        # MRR is inherently a mean reciprocal rank across evaluable queries
        mrr_vals = [r.retrieval_metrics.mrr_at_5 for r in sub_ret if r.retrieval_metrics.mrr_at_5 is not None]
        mrr_5 = round(float(np.mean(mrr_vals)), 4) if mrr_vals else None

        page_vals = [
            r.retrieval_metrics.supporting_page_accuracy
            for r in sub_ret
            if r.retrieval_metrics.supporting_page_accuracy is not None
        ]
        page_acc = round(float(np.mean(page_vals)), 4) if page_vals else None

        chunk_vals = [
            r.retrieval_metrics.supporting_chunk_accuracy
            for r in sub_ret
            if r.retrieval_metrics.supporting_chunk_accuracy is not None
        ]
        chunk_acc = round(float(np.mean(chunk_vals)), 4) if chunk_vals else None

        # Generation pooled metrics (exclude failed, empty, reasoning-only, and uncertain outputs
        # from lexical fact and citation scoring, while keeping them as failures in end-to-end answerability)
        eligible_gen = [r for r in subset if r.generation_metrics.is_generation_eligible]
        gen_stats = _compute_generation_aggregates(subset, is_micro=True)
        micro_fact_cov = gen_stats["lexical_required_fact_coverage"]
        micro_fact_cov_bin = gen_stats["lexical_required_fact_coverage_binary"]
        ans_acc = gen_stats["answerability_handling_accuracy"]
        cor_abs = gen_stats["correct_abstention_rate"]
        unsupp_ans = gen_stats["unsupported_answer_rate"]
        micro_cite_prec = gen_stats["question_level_citation_grounding_precision"]
        micro_cite_rec = gen_stats["question_level_citation_grounding_recall"]

        # Verification pooled claims
        ver_exec = [r for r in subset if r.verification_metrics.verification_executed]
        tot_claims = sum(r.verification_metrics.total_claims for r in ver_exec)
        tot_extracted_claims = sum(r.verification_metrics.extracted_claims_count for r in ver_exec)
        tot_verifiable_claims = sum(r.verification_metrics.verifiable_claims_count for r in ver_exec)
        tot_excluded_claims = sum(r.verification_metrics.excluded_claims_count for r in ver_exec)
        supp_claims = sum(r.verification_metrics.supported_claims for r in ver_exec)
        contra_claims = sum(r.verification_metrics.contradicted_claims for r in ver_exec)
        nei_claims = sum(r.verification_metrics.not_enough_info_claims for r in ver_exec)
        unver_claims = sum(r.verification_metrics.unverifiable_claims for r in ver_exec)
        nli_dis_claims = sum(r.verification_metrics.nli_disabled_claims for r in ver_exec)

        if tot_claims > 0:
            ver_cov = round(float((supp_claims + contra_claims) / tot_claims), 4)
            supp_rate = round(float(supp_claims / tot_claims), 4)
            contra_rate = round(float(contra_claims / tot_claims), 4)
            nei_rate = round(float(nei_claims / tot_claims), 4)
            unver_rate = round(float(unver_claims / tot_claims), 4)
        else:
            ver_cov = None
            supp_rate = None
            contra_rate = None
            nei_rate = None
            unver_rate = None

        unans_exec = [r for r in sub_unans if r.verification_metrics.verification_executed]
        unans_tot_claims = sum(r.verification_metrics.total_claims for r in unans_exec)
        unans_supp_claims = sum(r.verification_metrics.supported_claims for r in unans_exec)
        if unans_tot_claims > 0:
            supp_unans_rate = round(float(unans_supp_claims / unans_tot_claims), 4)
        else:
            supp_unans_rate = None

        ans_exec = [r for r in sub_ans if r.verification_metrics.verification_executed]
        ans_tot_claims = sum(r.verification_metrics.total_claims for r in ans_exec)
        ans_contra_claims = sum(r.verification_metrics.contradicted_claims for r in ans_exec)
        if ans_tot_claims > 0:
            contra_ans_rate = round(float(ans_contra_claims / ans_tot_claims), 4)
        else:
            contra_ans_rate = None

        return {
            "question_count": len(subset),
            "retrieval": {
                "evaluable_count": len(sub_ret),
                "recall_at_1": _pooled_recall_k(1),
                "recall_at_3": _pooled_recall_k(3),
                "recall_at_5": _pooled_recall_k(5),
                "recall_at_10": _pooled_recall_k(10),
                "mrr_at_5": None,  # Not a pooled ratio; reported under question_macro_averages
                "mrr_at_5_query_level_mean": mrr_5,
                "mrr_at_5_note": "MRR is a query-level mean, not a pooled ratio. Reported under question_macro.",
                "supporting_page_accuracy": page_acc,
                "supporting_chunk_accuracy": chunk_acc,
            },
            "generation": {
                "lexical_required_fact_coverage": micro_fact_cov,
                "lexical_required_fact_coverage_binary": micro_fact_cov_bin,
                "answerability_handling_accuracy": ans_acc,
                "end_to_end_answerability_denominator": len(subset),
                "correct_abstention_rate": cor_abs,
                "unsupported_answer_rate": unsupp_ans,
                "question_level_citation_grounding_precision": micro_cite_prec,
                "question_level_citation_grounding_recall": micro_cite_rec,
                "eligible_text_scoring_questions": len(eligible_gen),
                "excluded_text_scoring_questions": len(subset) - len(eligible_gen),
                "evaluable_citation_questions": len(
                    [
                        r for r in eligible_gen
                        if r.generation_metrics.question_level_citation_grounding_precision is not None
                    ]
                ),
                "excluded_zero_citation_questions": len(
                    [r for r in eligible_gen if r.generation_metrics.total_citations_count == 0]
                ),
                "conditional_metrics": _compute_conditional_generation_summary(subset, is_micro=True),
            },
            "verification": {
                "verification_coverage": ver_cov,
                "supported_claim_rate": supp_rate,
                "contradicted_claim_rate": contra_rate,
                "not_enough_info_claim_rate": nei_rate,
                "unverifiable_claim_rate": unver_rate,
                "supported_claim_rate_on_unanswerable_queries": supp_unans_rate,
                "evaluable_unanswerable_claim_questions": len(
                    [
                        r for r in sub_unans
                        if r.verification_metrics.supported_claim_rate_on_unanswerable_queries is not None
                    ]
                ),
                "excluded_unanswerable_zero_claim_questions": len(
                    [
                        r for r in sub_unans
                        if r.verification_metrics.verification_executed and r.verification_metrics.total_claims == 0
                    ]
                ),
                "contradicted_claim_rate_on_answerable_queries": contra_ans_rate,
                "evaluable_answerable_claim_questions": len(
                    [
                        r for r in sub_ans
                        if r.verification_metrics.contradicted_claim_rate_on_answerable_queries is not None
                    ]
                ),
                "excluded_answerable_zero_claim_questions": len(
                    [
                        r for r in sub_ans
                        if r.verification_metrics.verification_executed and r.verification_metrics.total_claims == 0
                    ]
                ),
                "total_claims_denominator": tot_claims,
                "extracted_claims_count": tot_extracted_claims,
                "verifiable_claims_denominator": tot_verifiable_claims,
                "excluded_claims_count": tot_excluded_claims,
                "nli_disabled_claims": nli_dis_claims,
                "conflicting_evidence_evaluated": False,
            },
            "resources": {
                "end_to_end_latency_ms": calculate_distribution_percentiles(
                    [r.resource_metrics.end_to_end_latency_ms for r in subset]
                ),
                "retrieval_latency_ms": calculate_distribution_percentiles(
                    [r.resource_metrics.retrieval_latency_ms for r in subset]
                ),
                "generation_latency_ms": calculate_distribution_percentiles(
                    [r.resource_metrics.generation_latency_ms for r in subset]
                ),
                "verification_latency_ms": calculate_distribution_percentiles(
                    [r.resource_metrics.verification_latency_ms for r in subset]
                ),
                "claim_extraction_latency_ms": calculate_distribution_percentiles(
                    [
                        r.resource_metrics.claim_extraction_latency_ms
                        for r in subset
                        if r.resource_metrics.claim_extraction_latency_ms is not None
                    ]
                ),
                "evidence_alignment_latency_ms": calculate_distribution_percentiles(
                    [
                        r.resource_metrics.evidence_alignment_latency_ms
                        for r in subset
                        if r.resource_metrics.evidence_alignment_latency_ms is not None
                    ]
                ),
                "nli_inference_latency_ms": calculate_distribution_percentiles(
                    [
                        r.resource_metrics.nli_inference_latency_ms
                        for r in subset
                        if r.resource_metrics.nli_inference_latency_ms is not None
                    ]
                ),
                "peak_rss_mb": calculate_distribution_percentiles(
                    [r.resource_metrics.peak_rss_mb for r in subset]
                ),
                "throughput_tok_per_sec": calculate_distribution_percentiles(
                    [
                        r.resource_metrics.generation_throughput_tok_per_sec
                        for r in subset
                        if r.resource_metrics.generation_throughput_tok_per_sec is not None
                    ]
                ),
            },
        }

    # 2. Question-level macro average calculation: (1 / N_evaluable) * sum(m_i)
    def _compute_question_macro_metrics(subset: list[QuestionEvaluationResult]) -> dict[str, Any]:
        sub_ret = [r for r in subset if r.retrieval_metrics.is_evaluable]
        sub_unans = [
            r for r in subset if r.expected_answerability in {
                "unsupported_by_document",
                "temporal_unanswerable",
                "out_of_scope_unanswerable",
            }
        ]
        sub_ans = [r for r in subset if r.expected_answerability == "answerable"]

        def _mean_metric(items: list[Any], extractor: Any) -> Optional[float]:
            vals = [extractor(it) for it in items if extractor(it) is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        sub_ver = [
            r for r in subset
            if r.verification_metrics.verification_executed and r.verification_metrics.total_claims > 0
        ]

        return {
            "question_count": len(subset),
            "retrieval": {
                "evaluable_count": len(sub_ret),
                "recall_at_1": _mean_metric(sub_ret, lambda r: r.retrieval_metrics.recall_at_1),
                "recall_at_3": _mean_metric(sub_ret, lambda r: r.retrieval_metrics.recall_at_3),
                "recall_at_5": _mean_metric(sub_ret, lambda r: r.retrieval_metrics.recall_at_5),
                "recall_at_10": _mean_metric(sub_ret, lambda r: r.retrieval_metrics.recall_at_10),
                "mrr_at_5": _mean_metric(sub_ret, lambda r: r.retrieval_metrics.mrr_at_5),
                "supporting_page_accuracy": _mean_metric(
                    sub_ret, lambda r: r.retrieval_metrics.supporting_page_accuracy
                ),
                "supporting_chunk_accuracy": _mean_metric(
                    sub_ret, lambda r: r.retrieval_metrics.supporting_chunk_accuracy
                ),
            },
            "generation": {
                "lexical_required_fact_coverage": _mean_metric(
                    [r for r in subset if r.generation_metrics.is_generation_eligible],
                    lambda r: r.generation_metrics.lexical_required_fact_coverage,
                ),
                "lexical_required_fact_coverage_binary": _mean_metric(
                    [r for r in subset if r.generation_metrics.is_generation_eligible],
                    lambda r: r.generation_metrics.lexical_required_fact_coverage_binary,
                ),
                "answerability_handling_accuracy": _mean_metric(
                    subset, lambda r: 1.0 if r.generation_metrics.answerability_handling_correct else 0.0
                ),
                "end_to_end_answerability_denominator": len(subset),
                "correct_abstention_rate": _mean_metric(
                    sub_unans,
                    lambda r: 1.0 if r.generation_metrics.is_correct_abstention else 0.0
                ),
                "unsupported_answer_rate": _mean_metric(
                    sub_unans,
                    lambda r: 1.0 if r.generation_metrics.is_unsupported_answer else 0.0
                ),
                "question_level_citation_grounding_precision": _mean_metric(
                    [r for r in subset if r.generation_metrics.is_generation_eligible],
                    lambda r: r.generation_metrics.question_level_citation_grounding_precision,
                ),
                "question_level_citation_grounding_recall": _mean_metric(
                    [r for r in subset if r.generation_metrics.is_generation_eligible],
                    lambda r: r.generation_metrics.question_level_citation_grounding_recall,
                ),
                "eligible_text_scoring_questions": len(
                    [r for r in subset if r.generation_metrics.is_generation_eligible]
                ),
                "excluded_text_scoring_questions": len(
                    [r for r in subset if not r.generation_metrics.is_generation_eligible]
                ),
                "evaluable_citation_questions": len(
                    [
                        r for r in subset
                        if r.generation_metrics.is_generation_eligible
                        and r.generation_metrics.question_level_citation_grounding_precision is not None
                    ]
                ),
                "excluded_zero_citation_questions": len(
                    [
                        r for r in subset
                        if r.generation_metrics.is_generation_eligible
                        and r.generation_metrics.total_citations_count == 0
                    ]
                ),
                "conditional_metrics": _compute_conditional_generation_summary(subset, is_micro=False),
            },
            "verification": {
                "verification_coverage": _mean_metric(
                    sub_ver, lambda r: r.verification_metrics.verification_coverage
                ),
                "supported_claim_rate": _mean_metric(
                    sub_ver, lambda r: r.verification_metrics.supported_claim_rate
                ),
                "contradicted_claim_rate": _mean_metric(
                    sub_ver, lambda r: r.verification_metrics.contradicted_claim_rate
                ),
                "not_enough_info_claim_rate": _mean_metric(
                    sub_ver, lambda r: r.verification_metrics.not_enough_info_claim_rate
                ),
                "unverifiable_claim_rate": _mean_metric(
                    sub_ver, lambda r: r.verification_metrics.unverifiable_claim_rate
                ),
                "supported_claim_rate_on_unanswerable_queries": _mean_metric(
                    sub_unans, lambda r: r.verification_metrics.supported_claim_rate_on_unanswerable_queries
                ),
                "evaluable_unanswerable_claim_questions": len(
                    [
                        r for r in sub_unans
                        if r.verification_metrics.supported_claim_rate_on_unanswerable_queries is not None
                    ]
                ),
                "excluded_unanswerable_zero_claim_questions": len(
                    [
                        r for r in sub_unans
                        if r.verification_metrics.verification_executed and r.verification_metrics.total_claims == 0
                    ]
                ),
                "contradicted_claim_rate_on_answerable_queries": _mean_metric(
                    sub_ans, lambda r: r.verification_metrics.contradicted_claim_rate_on_answerable_queries
                ),
                "evaluable_answerable_claim_questions": len(
                    [
                        r for r in sub_ans
                        if r.verification_metrics.contradicted_claim_rate_on_answerable_queries is not None
                    ]
                ),
                "excluded_answerable_zero_claim_questions": len(
                    [
                        r for r in sub_ans
                        if r.verification_metrics.verification_executed and r.verification_metrics.total_claims == 0
                    ]
                ),
                "conflicting_evidence_evaluated": False,
            },
            "resources": {
                "end_to_end_latency_ms": calculate_distribution_percentiles(
                    [r.resource_metrics.end_to_end_latency_ms for r in subset]
                ),
                "retrieval_latency_ms": calculate_distribution_percentiles(
                    [r.resource_metrics.retrieval_latency_ms for r in subset]
                ),
                "generation_latency_ms": calculate_distribution_percentiles(
                    [r.resource_metrics.generation_latency_ms for r in subset]
                ),
                "verification_latency_ms": calculate_distribution_percentiles(
                    [r.resource_metrics.verification_latency_ms for r in subset]
                ),
                "claim_extraction_latency_ms": calculate_distribution_percentiles(
                    [
                        r.resource_metrics.claim_extraction_latency_ms
                        for r in subset
                        if r.resource_metrics.claim_extraction_latency_ms is not None
                    ]
                ),
                "evidence_alignment_latency_ms": calculate_distribution_percentiles(
                    [
                        r.resource_metrics.evidence_alignment_latency_ms
                        for r in subset
                        if r.resource_metrics.evidence_alignment_latency_ms is not None
                    ]
                ),
                "nli_inference_latency_ms": calculate_distribution_percentiles(
                    [
                        r.resource_metrics.nli_inference_latency_ms
                        for r in subset
                        if r.resource_metrics.nli_inference_latency_ms is not None
                    ]
                ),
                "peak_rss_mb": calculate_distribution_percentiles(
                    [r.resource_metrics.peak_rss_mb for r in subset]
                ),
                "throughput_tok_per_sec": calculate_distribution_percentiles(
                    [
                        r.resource_metrics.generation_throughput_tok_per_sec
                        for r in subset
                        if r.resource_metrics.generation_throughput_tok_per_sec is not None
                    ]
                ),
            },
        }

    # Micro aggregates (pooled)
    micro_summary = _compute_pooled_micro_metrics(results)

    # Question-macro aggregates
    question_macro_summary = _compute_question_macro_metrics(results)

    # Per domain aggregates:
    # 1. Pool relevant numerators and denominators within each domain for ratio metrics
    # 2. Compute query-level mean for MRR within each domain
    domain_summaries: dict[str, dict[str, Any]] = {}
    for d_name, d_items in domain_map.items():
        d_summary = _compute_pooled_micro_metrics(d_items)
        sub_d_ret = [r for r in d_items if r.retrieval_metrics.is_evaluable]
        d_mrr_vals = [r.retrieval_metrics.mrr_at_5 for r in sub_d_ret if r.retrieval_metrics.mrr_at_5 is not None]
        d_summary["retrieval"]["mrr_at_5"] = round(float(np.mean(d_mrr_vals)), 4) if d_mrr_vals else None
        d_summary["question_macro"] = _compute_question_macro_metrics(d_items)
        d_summary["generation_outcomes"] = _compute_generation_outcome_diagnostics(d_items)
        domain_summaries[d_name] = d_summary

    # Unweighted Macro-average across domains (Domain-Macro)
    # Prevents large domains from dominating smaller domains
    macro_summary: dict[str, Any] = {"domains_averaged": list(domain_map.keys())}
    macro_targets = [
        ("retrieval", "recall_at_1"),
        ("retrieval", "recall_at_3"),
        ("retrieval", "recall_at_5"),
        ("retrieval", "recall_at_10"),
        ("retrieval", "mrr_at_5"),
        ("retrieval", "supporting_page_accuracy"),
        ("retrieval", "supporting_chunk_accuracy"),
        ("generation", "lexical_required_fact_coverage"),
        ("generation", "lexical_required_fact_coverage_binary"),
        ("generation", "answerability_handling_accuracy"),
        ("generation", "correct_abstention_rate"),
        ("generation", "unsupported_answer_rate"),
        ("generation", "question_level_citation_grounding_precision"),
        ("generation", "question_level_citation_grounding_recall"),
        ("verification", "verification_coverage"),
        ("verification", "supported_claim_rate"),
        ("verification", "contradicted_claim_rate"),
        ("verification", "not_enough_info_claim_rate"),
        ("verification", "unverifiable_claim_rate"),
        ("verification", "supported_claim_rate_on_unanswerable_queries"),
        ("verification", "contradicted_claim_rate_on_answerable_queries"),
    ]

    for section, m_key in macro_targets:
        domain_vals = [
            domain_summaries[d][section][m_key]
            for d in domain_summaries
            if domain_summaries[d][section].get(m_key) is not None
        ]
        if domain_vals:
            macro_summary.setdefault(section, {})[m_key] = round(float(np.mean(domain_vals)), 4)
        else:
            macro_summary.setdefault(section, {})[m_key] = None

    generation_outcomes = _compute_generation_outcome_diagnostics(results)
    routing_summary = _compute_routing_summary(results)

    return {
        "total_questions": total_count,
        "attempted_questions": total_count,
        "evaluable_retrieval_questions": len(evaluable_retrieval),
        "generation_outcomes": generation_outcomes,
        "routing_summary": routing_summary,
        "conditional_usable_metrics": {
            "micro": micro_summary["generation"]["conditional_metrics"],
            "question_macro": question_macro_summary["generation"]["conditional_metrics"],
        },
        "micro_averages": micro_summary,
        "question_macro_averages": question_macro_summary,
        "domain_breakdown": domain_summaries,
        "unweighted_macro_averages": macro_summary,
    }


def _compute_routing_summary(results: list[QuestionEvaluationResult]) -> dict[str, Any]:
    """Summarize explicit routing decisions, rerank execution counts, and cold-start downgrades."""
    requested = 0
    executed = 0
    cold_skips = 0
    nominated_counts: dict[str, int] = {}
    executed_counts: dict[str, int] = {}
    skip_reasons: dict[str, int] = {}

    for r in results:
        rd = r.routing_diagnostics
        if rd.reranking_requested:
            requested += 1
        if rd.reranking_executed:
            executed += 1
        if rd.skipped_due_to_cold_start:
            cold_skips += 1
        if rd.initially_nominated_strategy:
            nominated_counts[rd.initially_nominated_strategy] = (
                nominated_counts.get(rd.initially_nominated_strategy, 0) + 1
            )
        if rd.executed_strategy:
            executed_counts[rd.executed_strategy] = (
                executed_counts.get(rd.executed_strategy, 0) + 1
            )
        if rd.skip_or_downgrade_reason:
            skip_reasons[rd.skip_or_downgrade_reason] = (
                skip_reasons.get(rd.skip_or_downgrade_reason, 0) + 1
            )

    return {
        "total_questions": len(results),
        "reranking_requested_count": requested,
        "reranking_executed_count": executed,
        "skipped_due_to_cold_start_count": cold_skips,
        "nominated_strategy_counts": nominated_counts,
        "executed_strategy_counts": executed_counts,
        "skip_or_downgrade_reason_counts": skip_reasons,
    }


# -----------------------------------------------------------------------------
# Internal Helpers
# -----------------------------------------------------------------------------


def _get_chunk_id(candidate: Any) -> str:
    """Extract chunk ID from various candidate types or dicts."""
    if hasattr(candidate, "chunk_id"):
        return str(candidate.chunk_id)
    if isinstance(candidate, dict):
        return str(candidate.get("chunk_id", candidate.get("id", "")))
    return str(candidate)


def _get_page_number(candidate: Any) -> Optional[int]:
    """Extract page number from candidate object or metadata."""
    if hasattr(candidate, "page_number") and candidate.page_number is not None:
        return int(candidate.page_number)
    if hasattr(candidate, "metadata") and isinstance(candidate.metadata, dict):
        p = candidate.metadata.get("page_number")
        if p is not None:
            return int(p)
    if isinstance(candidate, dict):
        p = candidate.get("page_number", candidate.get("metadata", {}).get("page_number"))
        if p is not None:
            return int(p)
    return None


def _get_document_id(candidate: Any) -> Optional[str]:
    """Extract document ID or filename from candidate object or metadata."""
    if hasattr(candidate, "document_id") and candidate.document_id:
        return str(candidate.document_id)
    if hasattr(candidate, "metadata") and isinstance(candidate.metadata, dict):
        d = candidate.metadata.get("document_id", candidate.metadata.get("filename"))
        if d:
            return str(d)
    if isinstance(candidate, dict):
        d = candidate.get("document_id", candidate.get("filename"))
        if d:
            return str(d)
    return None


def _tokenize_content_words(text: str) -> list[str]:
    """Extract meaningful alphanumeric words excluding common stopwords."""
    words = re.findall(r"\b[a-zA-Z0-9_\-]+\b", text.lower())
    return [w for w in words if len(w) >= 3 and w not in STOPWORDS]
