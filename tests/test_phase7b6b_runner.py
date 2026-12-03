"""Unit and regression tests for AEG-RAG Phase 7B.6B Reproducible Evaluation Runner.

Tests all seven experimental configurations, component ablations, metrics calculators,
statistical aggregators, edge cases, and frozen dataset integrity.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.evaluation.configurations import (
    BenchmarkConfiguration,
    ConfigurationSpec,
    CONFIGURATIONS_REGISTRY,
    get_configuration_spec,
)
from src.evaluation.metrics import (
    GenerationMetrics,
    QuestionEvaluationResult,
    ResourceMetrics,
    RetrievalMetrics,
    VerificationMetrics,
    aggregate_benchmark_metrics,
    calculate_distribution_percentiles,
    compute_generation_metrics,
    compute_retrieval_metrics,
    compute_verification_metrics,
)
from src.evaluation.runner import (
    FROZEN_DATASET_TOTAL_QUESTIONS,
    BenchmarkExecutionEngine,
    BenchmarkRunner,
    collect_system_metadata,
    generate_markdown_report,
    verify_benchmark_run_integrity,
    verify_frozen_dataset,
)
from src.generation.generator import GenerationOutcome, GroundedGenerationResult
from src.generation.prompt_builder import SourceReference
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.router import AdaptiveRetrievalRouter, RoutedRetrievalResult
from src.verification.models import ClaimVerificationVerdict
from src.verification.pipeline import ClaimVerificationPipeline


# -----------------------------------------------------------------------------
# Test Fixtures & Lightweight Mocks
# -----------------------------------------------------------------------------


class FakeTokenizer:
    model_max_length = 512

    def __call__(self, premise: str, hypothesis: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        words = premise.split() + hypothesis.split()
        return {"input_ids": list(range(len(words) + (4 if add_special_tokens else 0)))}


@pytest.fixture
def frozen_dataset_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    return root / "data/evaluation/phase7b6_dataset_v2.json"


@pytest.fixture
def mock_engine() -> BenchmarkExecutionEngine:
    retriever = MagicMock(spec=HybridRetriever)
    router = MagicMock(spec=AdaptiveRetrievalRouter)
    router_no_rerank = MagicMock(spec=AdaptiveRetrievalRouter)
    reranker = MagicMock()
    generator = MagicMock()
    verifier_pipe = MagicMock(spec=ClaimVerificationPipeline)
    verifier_pipe_no_bundle = MagicMock(spec=ClaimVerificationPipeline)
    verifier_pipe_no_nli = MagicMock(spec=ClaimVerificationPipeline)

    return BenchmarkExecutionEngine(
        retriever=retriever,
        router=router,
        router_no_rerank=router_no_rerank,
        reranker=reranker,
        generator=generator,
        verifier_pipeline=verifier_pipe,
        verifier_pipeline_no_bundling=verifier_pipe_no_bundle,
        verifier_pipeline_no_nli=verifier_pipe_no_nli,
    )


# -----------------------------------------------------------------------------
# 1. Dataset Integrity & Loading Tests
# -----------------------------------------------------------------------------


def test_frozen_dataset_hash_and_schema(frozen_dataset_path: Path) -> None:
    """Verify that phase7b6_dataset_v2.json matches the frozen SHA-256 and has exactly 49 questions."""
    dataset = verify_frozen_dataset(frozen_dataset_path)
    assert len(dataset["questions"]) == FROZEN_DATASET_TOTAL_QUESTIONS
    assert dataset["metadata"]["dataset_version"] == "v2.0"
    assert dataset["metadata"]["total_questions"] == 49


def test_frozen_dataset_tamper_detection(tmp_path: Path) -> None:
    """Verify that tampering with the dataset raises ValueError."""
    fake_file = tmp_path / "tampered.json"
    fake_file.write_text(json.dumps({"questions": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="Dataset SHA-256 integrity check failed"):
        verify_frozen_dataset(fake_file)


# -----------------------------------------------------------------------------
# 2. Configuration Matrix & Ablation Definition Tests
# -----------------------------------------------------------------------------


def test_seven_configurations_registered() -> None:
    """Verify that all seven benchmark configurations exist with correct specifications."""
    assert len(CONFIGURATIONS_REGISTRY) == 7
    expected = [
        "dense_baseline",
        "hybrid_rag",
        "full_aeg_rag",
        "ablation_no_routing",
        "ablation_no_reranking",
        "ablation_no_nli",
        "ablation_no_evidence_bundling",
    ]
    for name in expected:
        spec = get_configuration_spec(name)
        assert isinstance(spec, ConfigurationSpec)
        assert spec.name.value == name
        assert spec.default_top_k == 5


def test_configuration_ablation_specifications() -> None:
    """Verify the ablation flags for each configuration."""
    # Dense baseline
    dense = get_configuration_spec(BenchmarkConfiguration.DENSE_BASELINE)
    assert dense.retrieval_mode == "dense"
    assert not dense.routing_enabled
    assert not dense.reranking_enabled
    assert not dense.verification_enabled
    assert not dense.nli_enabled

    # Hybrid RAG
    hybrid = get_configuration_spec(BenchmarkConfiguration.HYBRID_RAG)
    assert hybrid.retrieval_mode == "hybrid"
    assert not hybrid.routing_enabled
    assert not hybrid.verification_enabled

    # Full AEG-RAG
    full = get_configuration_spec(BenchmarkConfiguration.FULL_AEG_RAG)
    assert full.retrieval_mode == "adaptive"
    assert full.routing_enabled
    assert full.reranking_enabled
    assert full.verification_enabled
    assert full.nli_enabled
    assert full.evidence_bundling_enabled

    # Ablation No Routing
    no_route = get_configuration_spec(BenchmarkConfiguration.ABLATION_NO_ROUTING)
    assert no_route.retrieval_mode == "fixed_hybrid_reranked"
    assert not no_route.routing_enabled
    assert no_route.reranking_enabled
    assert no_route.verification_enabled

    # Ablation No Reranking
    no_rerank = get_configuration_spec(BenchmarkConfiguration.ABLATION_NO_RERANKING)
    assert no_rerank.retrieval_mode == "adaptive"
    assert no_rerank.routing_enabled
    assert not no_rerank.reranking_enabled
    assert no_rerank.verification_enabled

    # Ablation No NLI
    no_nli = get_configuration_spec(BenchmarkConfiguration.ABLATION_NO_NLI)
    assert no_nli.retrieval_mode == "adaptive"
    assert no_nli.verification_enabled
    assert not no_nli.nli_enabled
    assert no_nli.evidence_bundling_enabled

    # Ablation No Bundling
    no_bundle = get_configuration_spec(BenchmarkConfiguration.ABLATION_NO_EVIDENCE_BUNDLING)
    assert no_bundle.verification_enabled
    assert no_bundle.nli_enabled
    assert not no_bundle.evidence_bundling_enabled


def test_unknown_configuration_raises_keyerror() -> None:
    """Verify that an invalid configuration name raises KeyError."""
    with pytest.raises(KeyError, match="Unknown configuration"):
        get_configuration_spec("non_existent_config")


# -----------------------------------------------------------------------------
# 3. Retrieval Metrics Fixture Tests
# -----------------------------------------------------------------------------


def test_retrieval_metrics_hand_computed_perfect() -> None:
    """Test retrieval metrics calculation on hand-computed perfect retrieval."""
    candidates = [
        {"chunk_id": "c1", "page_number": 2, "document_id": "bct2marks.pdf"},
        {"chunk_id": "c2", "page_number": 2, "document_id": "bct2marks.pdf"},
        {"chunk_id": "c3", "page_number": 3, "document_id": "bct2marks.pdf"},
    ]
    target_chunks = ["c1"]
    target_pages = [2]

    metrics = compute_retrieval_metrics(
        retrieved_candidates=candidates,
        supporting_chunk_ids=target_chunks,
        supporting_pages=target_pages,
        document_filename="bct2marks.pdf",
        expected_answerability="answerable",
    )

    assert metrics.is_evaluable is True
    assert metrics.recall_at_1 == 1.0
    assert metrics.recall_at_3 == 1.0
    assert metrics.recall_at_5 == 1.0
    assert metrics.mrr_at_5 == 1.0
    assert metrics.supporting_chunk_accuracy == 1.0
    assert metrics.supporting_page_accuracy == 1.0


def test_retrieval_metrics_hand_computed_partial_rank() -> None:
    """Test retrieval metrics when relevant chunk appears at rank 3."""
    candidates = [
        {"chunk_id": "c99", "page_number": 1, "document_id": "bct2marks.pdf"},
        {"chunk_id": "c98", "page_number": 1, "document_id": "bct2marks.pdf"},
        {"chunk_id": "c1", "page_number": 2, "document_id": "bct2marks.pdf"},
        {"chunk_id": "c97", "page_number": 4, "document_id": "bct2marks.pdf"},
    ]
    target_chunks = ["c1", "c2"]
    target_pages = [2]

    metrics = compute_retrieval_metrics(
        retrieved_candidates=candidates,
        supporting_chunk_ids=target_chunks,
        supporting_pages=target_pages,
        document_filename="bct2marks.pdf",
        expected_answerability="answerable",
    )

    assert metrics.is_evaluable is True
    assert metrics.recall_at_1 == 0.0
    assert metrics.recall_at_3 == 0.5  # 1 out of 2 found
    assert metrics.recall_at_5 == 0.5
    assert metrics.mrr_at_5 == pytest.approx(1.0 / 3.0, rel=1e-3)
    assert metrics.supporting_chunk_accuracy == 1.0
    assert metrics.supporting_page_accuracy == 1.0


def test_retrieval_metrics_unanswerable_is_non_evaluable() -> None:
    """Unanswerable questions must not fabricate relevant chunks or alter retrieval denominators."""
    candidates = [{"chunk_id": "c1", "page_number": 1, "document_id": "doc.pdf"}]
    metrics = compute_retrieval_metrics(
        retrieved_candidates=candidates,
        supporting_chunk_ids=[],
        supporting_pages=[],
        document_filename="doc.pdf",
        expected_answerability="unsupported_by_document",
    )
    assert metrics.is_evaluable is False
    assert metrics.recall_at_1 is None
    assert metrics.recall_at_5 is None
    assert metrics.mrr_at_5 is None


# -----------------------------------------------------------------------------
# 4. Generation Metrics Fixture Tests
# -----------------------------------------------------------------------------


def test_generation_metrics_required_facts_and_citations() -> None:
    """Test fact coverage, answerability, and citation metrics."""
    answer = (
        "A nonce is a variable number modified during mining to find a block hash satisfying network difficulty [S1]."
    )
    req_facts = [
        "A nonce is a variable number modified by a miner during block hash searching.",
        "The purpose of a nonce is to find a block hash satisfying network difficulty.",
    ]
    source_ref = SourceReference(
        source_id="[S1]",
        chunk_id="chunk_target",
        filename="bct2marks.pdf",
        page_number=2,
        text_snippet="nonce target text",
    )

    metrics = compute_generation_metrics(
        generated_answer=answer,
        required_facts=req_facts,
        expected_answerability="answerable",
        sources=[source_ref],
        supporting_chunk_ids=["chunk_target"],
        supporting_pages=[2],
        generation_outcome=GenerationOutcome.SUCCESS,
    )

    assert metrics.answerability_handling_correct is True
    assert metrics.is_abstention is False
    assert metrics.lexical_required_fact_coverage is not None
    assert metrics.lexical_required_fact_coverage > 0.60
    assert metrics.lexical_required_fact_coverage_binary == 1.0
    assert metrics.has_negation_inversion is False
    assert metrics.question_level_citation_grounding_precision == 1.0
    assert metrics.question_level_citation_grounding_recall == 1.0


def test_generation_metrics_negation_inversion() -> None:
    """Test that negated answer predicate does not get credit for affirmative reference fact."""
    answer = "A nonce is not a variable number changed by a miner [S1]."
    req_facts = [
        "A nonce is a variable number modified by a miner during block hash searching."
    ]
    metrics = compute_generation_metrics(
        generated_answer=answer,
        required_facts=req_facts,
        expected_answerability="answerable",
        sources=[],
        supporting_chunk_ids=[],
        supporting_pages=[],
        generation_outcome=GenerationOutcome.SUCCESS,
    )
    assert metrics.has_negation_inversion is True
    assert metrics.lexical_required_fact_coverage == 0.0
    assert metrics.lexical_required_fact_coverage_binary == 0.0


def test_generation_metrics_unanswerable_abstention() -> None:
    """Test correct abstention detection on unanswerable question."""
    answer = "The provided evidence does not contain sufficient information to answer this question."
    metrics = compute_generation_metrics(
        generated_answer=answer,
        required_facts=[],
        expected_answerability="unsupported_by_document",
        sources=[],
        supporting_chunk_ids=[],
        supporting_pages=[],
        generation_outcome=GenerationOutcome.SUCCESS,
    )

    assert metrics.is_abstention is True
    assert metrics.answerability_handling_correct is True
    assert metrics.is_correct_abstention is True
    assert metrics.is_unsupported_answer is False


def test_generation_metrics_unanswerable_unsupported_answer() -> None:
    """Test failure to abstain (hallucination/unsupported answer) on unanswerable question."""
    answer = "Proof of Stake was invented in 1995 by researchers at Stanford University."
    metrics = compute_generation_metrics(
        generated_answer=answer,
        required_facts=[],
        expected_answerability="unsupported_by_document",
        sources=[],
        supporting_chunk_ids=[],
        supporting_pages=[],
        generation_outcome=GenerationOutcome.SUCCESS,
    )

    assert metrics.is_abstention is False
    assert metrics.answerability_handling_correct is False
    assert metrics.is_correct_abstention is False
    assert metrics.is_unsupported_answer is True


# -----------------------------------------------------------------------------
# 5. Verification Metrics Fixture Tests
# -----------------------------------------------------------------------------


def test_verification_metrics_supported_and_coverage() -> None:
    """Test claim verification metrics calculation."""
    report = MagicMock()
    report.claims = [MagicMock(), MagicMock()]
    report.counts = {
        ClaimVerificationVerdict.SUPPORTED.value: 2,
        ClaimVerificationVerdict.CONTRADICTED.value: 0,
        ClaimVerificationVerdict.NOT_ENOUGH_INFO.value: 0,
        ClaimVerificationVerdict.CONFLICTING_EVIDENCE.value: 0,
        ClaimVerificationVerdict.UNVERIFIABLE.value: 0,
        ClaimVerificationVerdict.TOKEN_BUDGET_EXCEEDED.value: 0,
        ClaimVerificationVerdict.VERIFICATION_ERROR.value: 0,
    }

    metrics = compute_verification_metrics(
        verification_report=report,
        expected_answerability="answerable",
        supporting_chunk_ids=["chunk_target"],
    )

    assert metrics.verification_executed is True
    assert metrics.total_claims == 2
    assert metrics.supported_claims == 2
    assert metrics.supported_claim_rate == 1.0
    assert metrics.contradicted_claim_rate == 0.0
    assert metrics.not_enough_info_claim_rate == 0.0
    assert metrics.unverifiable_claim_rate == 0.0
    assert metrics.verification_coverage == 1.0
    assert metrics.contradicted_claim_rate_on_answerable_queries == 0.0
    assert metrics.supported_claim_rate_on_unanswerable_queries is None
    assert metrics.conflicting_evidence_evaluated is False


def test_verification_metrics_none_when_disabled() -> None:
    """Verification metrics must cleanly represent unexecuted verification."""
    metrics = compute_verification_metrics(
        verification_report=None,
        expected_answerability="answerable",
        supporting_chunk_ids=["chunk_target"],
    )

    assert metrics.verification_executed is False
    assert metrics.total_claims == 0
    assert metrics.verification_coverage is None
    assert metrics.conflicting_evidence_evaluated is False


# -----------------------------------------------------------------------------
# 6. Statistical Distribution Percentile Tests
# -----------------------------------------------------------------------------


def test_calculate_distribution_percentiles() -> None:
    """Test statistical percentiles calculation against known fixtures."""
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    stats = calculate_distribution_percentiles(vals)

    assert stats["count"] == 5
    assert stats["min"] == 10.0
    assert stats["max"] == 50.0
    assert stats["mean"] == 30.0
    assert stats["median"] == 30.0
    assert stats["p95"] == pytest.approx(48.0, rel=1e-2)


def test_calculate_distribution_percentiles_empty() -> None:
    """Test percentiles calculation on empty input."""
    stats = calculate_distribution_percentiles([])
    assert stats["count"] == 0
    assert stats["mean"] == 0.0
    assert stats["median"] == 0.0


# -----------------------------------------------------------------------------
# 7. Domain Breakdown and Macro/Micro Aggregation Tests
# -----------------------------------------------------------------------------


def test_domain_breakdown_and_unweighted_macro_averages() -> None:
    """Verify that unweighted macro-averages prevent large domains from skewing results."""
    # Create 3 results in Blockchain with recall 1.0
    bct_results = [
        QuestionEvaluationResult(
            question_id=f"EXP-{i}",
            domain="Blockchain",
            document_filename="bct2marks.pdf",
            question_type="direct_factual",
            expected_answerability="answerable",
            retrieval_metrics=RetrievalMetrics(is_evaluable=True, recall_at_5=1.0),
            generation_metrics=GenerationMetrics(
                lexical_required_fact_coverage=1.0,
                lexical_required_fact_coverage_binary=1.0,
                facts_covered_count=1,
                total_facts_count=1,
                answerability_handling_correct=True,
                is_abstention=False,
                is_correct_abstention=None,
                is_unsupported_answer=None,
                has_negation_inversion=False,
                question_level_citation_grounding_precision=1.0,
                question_level_citation_grounding_recall=1.0,
            ),
            verification_metrics=VerificationMetrics(
                verification_executed=True,
                total_claims=1,
                supported_claims=1,
                contradicted_claims=0,
                not_enough_info_claims=0,
                conflicting_evidence_claims=0,
                unverifiable_claims=0,
                token_budget_exceeded_claims=0,
                verification_error_claims=0,
                supported_claim_rate=1.0,
                contradicted_claim_rate=0.0,
                not_enough_info_claim_rate=0.0,
                unverifiable_claim_rate=0.0,
                verification_coverage=1.0,
            ),
            resource_metrics=ResourceMetrics(
                end_to_end_latency_ms=10.0,
                retrieval_latency_ms=2.0,
                rerank_latency_ms=0.0,
                generation_latency_ms=5.0,
                verification_latency_ms=3.0,
                model_load_latency_ms=0.0,
                initial_rss_mb=100.0,
                final_rss_mb=100.0,
                peak_rss_mb=100.0,
                rss_delta_mb=0.0,
                available_memory_mb=1000.0,
            ),
        )
        for i in range(3)
    ]

    # Create 1 result in English with recall 0.5
    eng_results = [
        QuestionEvaluationResult(
            question_id="ENG-1",
            domain="English",
            document_filename="keerthiEnglishclass.pdf",
            question_type="direct_factual",
            expected_answerability="answerable",
            retrieval_metrics=RetrievalMetrics(is_evaluable=True, recall_at_5=0.5),
            generation_metrics=GenerationMetrics(
                lexical_required_fact_coverage=0.5,
                lexical_required_fact_coverage_binary=0.0,
                facts_covered_count=0,
                total_facts_count=1,
                answerability_handling_correct=True,
                is_abstention=False,
                is_correct_abstention=None,
                is_unsupported_answer=None,
                has_negation_inversion=False,
                question_level_citation_grounding_precision=0.5,
                question_level_citation_grounding_recall=0.5,
            ),
            verification_metrics=VerificationMetrics(
                verification_executed=True,
                total_claims=1,
                supported_claims=1,
                contradicted_claims=0,
                not_enough_info_claims=0,
                conflicting_evidence_claims=0,
                unverifiable_claims=0,
                token_budget_exceeded_claims=0,
                verification_error_claims=0,
                supported_claim_rate=0.5,
                contradicted_claim_rate=0.0,
                not_enough_info_claim_rate=0.5,
                unverifiable_claim_rate=0.0,
                verification_coverage=0.5,
            ),
            resource_metrics=ResourceMetrics(
                end_to_end_latency_ms=20.0,
                retrieval_latency_ms=4.0,
                rerank_latency_ms=0.0,
                generation_latency_ms=10.0,
                verification_latency_ms=6.0,
                model_load_latency_ms=0.0,
                initial_rss_mb=100.0,
                final_rss_mb=100.0,
                peak_rss_mb=100.0,
                rss_delta_mb=0.0,
                available_memory_mb=1000.0,
            ),
        )
    ]

    # Create 1 result in LLM with recall 0.2
    llm_results = [
        QuestionEvaluationResult(
            question_id="LLM-1",
            domain="LLM",
            document_filename="llm book.pdf",
            question_type="direct_factual",
            expected_answerability="answerable",
            retrieval_metrics=RetrievalMetrics(is_evaluable=True, recall_at_5=0.2),
            generation_metrics=GenerationMetrics(
                lexical_required_fact_coverage=0.2,
                lexical_required_fact_coverage_binary=0.0,
                facts_covered_count=0,
                total_facts_count=1,
                answerability_handling_correct=True,
                is_abstention=False,
                is_correct_abstention=None,
                is_unsupported_answer=None,
                has_negation_inversion=False,
                question_level_citation_grounding_precision=0.2,
                question_level_citation_grounding_recall=0.2,
            ),
            verification_metrics=VerificationMetrics(
                verification_executed=True,
                total_claims=1,
                supported_claims=1,
                contradicted_claims=0,
                not_enough_info_claims=0,
                conflicting_evidence_claims=0,
                unverifiable_claims=0,
                token_budget_exceeded_claims=0,
                verification_error_claims=0,
                supported_claim_rate=0.2,
                contradicted_claim_rate=0.0,
                not_enough_info_claim_rate=0.8,
                unverifiable_claim_rate=0.0,
                verification_coverage=0.2,
            ),
            resource_metrics=ResourceMetrics(
                end_to_end_latency_ms=30.0,
                retrieval_latency_ms=6.0,
                rerank_latency_ms=0.0,
                generation_latency_ms=15.0,
                verification_latency_ms=9.0,
                model_load_latency_ms=0.0,
                initial_rss_mb=100.0,
                final_rss_mb=100.0,
                peak_rss_mb=100.0,
                rss_delta_mb=0.0,
                available_memory_mb=1000.0,
            ),
        )
    ]

    all_results = bct_results + eng_results + llm_results
    summary = aggregate_benchmark_metrics(all_results)

    # Micro average across all 5 questions: (1.0 + 1.0 + 1.0 + 0.5 + 0.2) / 5 = 3.7 / 5 = 0.74
    micro_r5 = summary["micro_averages"]["retrieval"]["recall_at_5"]
    assert micro_r5 == pytest.approx(0.74, rel=1e-3)

    # Macro average across the 3 domains: (1.0 + 0.5 + 0.2) / 3 = 1.7 / 3 = 0.5667
    macro_r5 = summary["unweighted_macro_averages"]["retrieval"]["recall_at_5"]
    assert macro_r5 == pytest.approx(0.5667, rel=1e-3)


# -----------------------------------------------------------------------------
# 8. Execution Engine Dispatch Tests
# -----------------------------------------------------------------------------


def test_engine_dispatch_dense_baseline(mock_engine: BenchmarkExecutionEngine) -> None:
    """Verify that dense baseline executes dense retrieval, generator, and skips verification."""
    mock_engine.retriever.retrieve_dense.return_value = [
        {"chunk_id": "c1", "page_number": 1, "document_id": "bct2marks.pdf"}
    ]
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="test",
        answer="Grounded answer [S1].",
        sources=[SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "preview")],
        retrieval_strategy=None,
        retrieval_latency_ms=1.0,
        generation_latency_ms=5.0,
        model_load_latency_ms=0.0,
        total_latency_ms=6.0,
        prompt_tokens=10,
        completion_tokens=5,
        model_name="mock-model",
        has_insufficient_evidence=False,
    )

    q = {
        "question_id": "EXP-01",
        "question": "What is a nonce?",
        "document_filename": "bct2marks.pdf",
        "expected_answerability": "answerable",
        "supporting_chunk_ids": ["c1"],
        "supporting_pages": [1],
        "required_facts": ["nonce definition"],
    }

    result = mock_engine.evaluate_question(q, BenchmarkConfiguration.DENSE_BASELINE)

    assert result.status == "success"
    mock_engine.retriever.retrieve_dense.assert_called_once()
    mock_engine.generator.generate_response.assert_called_once()
    mock_engine.verifier_pipeline.verify.assert_not_called()
    assert result.verification_metrics.verification_executed is False


def test_engine_dispatch_ablation_no_evidence_bundling(mock_engine: BenchmarkExecutionEngine) -> None:
    """Verify that ablation_no_evidence_bundling routes to verifier_pipeline_no_bundling."""
    mock_routed = MagicMock(spec=RoutedRetrievalResult)
    mock_routed.results = [{"chunk_id": "c1", "page_number": 1, "document_id": "bct2marks.pdf"}]
    mock_routed.retrieval_latency_ms = 2.0
    mock_routed.rerank_latency_ms = 1.0
    mock_routed.model_load_latency_ms = 0.0

    mock_engine.router.route_and_retrieve.return_value = mock_routed
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="test",
        answer="Grounded answer [S1].",
        sources=[SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "preview")],
        retrieval_strategy="hybrid_reranked",
        retrieval_latency_ms=2.0,
        generation_latency_ms=5.0,
        model_load_latency_ms=0.0,
        total_latency_ms=7.0,
        prompt_tokens=10,
        completion_tokens=5,
        model_name="mock-model",
        has_insufficient_evidence=False,
    )
    mock_engine.verifier_pipeline_no_bundling.verify.return_value = MagicMock(claims=[], counts={})

    q = {
        "question_id": "EXP-01",
        "question": "What is a nonce?",
        "document_filename": "bct2marks.pdf",
        "expected_answerability": "answerable",
        "supporting_chunk_ids": ["c1"],
        "supporting_pages": [1],
    }

    result = mock_engine.evaluate_question(q, BenchmarkConfiguration.ABLATION_NO_EVIDENCE_BUNDLING)

    assert result.status == "success"
    mock_engine.router.route_and_retrieve.assert_called_once()
    mock_engine.verifier_pipeline_no_bundling.verify.assert_called_once()
    mock_engine.verifier_pipeline.verify.assert_not_called()


# -----------------------------------------------------------------------------
# 9. Markdown Reporting & Metadata Tests
# -----------------------------------------------------------------------------


def test_generate_markdown_report_structure() -> None:
    """Verify that markdown report formats all necessary sections and tables."""
    spec = get_configuration_spec(BenchmarkConfiguration.FULL_AEG_RAG)
    metadata = collect_system_metadata()
    summary = {
        "run_id": "test_run_123",
        "micro_averages": {
            "retrieval": {"recall_at_5": 0.85, "mrr_at_5": 0.75},
            "generation": {"lexical_required_fact_coverage": 0.90, "answerability_handling_accuracy": 0.95},
            "verification": {"verification_coverage": 0.88, "supported_claim_rate": 0.92},
            "resources": {
                "end_to_end_latency_ms": {"mean": 12.0, "median": 10.0, "p95": 18.0, "min": 5.0, "max": 20.0},
                "peak_rss_mb": {"mean": 250.0, "median": 250.0, "p95": 260.0, "min": 240.0, "max": 265.0},
            },
        },
        "domain_breakdown": {
            "Blockchain": {
                "question_count": 24,
                "retrieval": {"recall_at_5": 0.90, "mrr_at_5": 0.80},
                "generation": {"lexical_required_fact_coverage": 0.95},
                "verification": {"verification_coverage": 0.92},
            }
        },
        "unweighted_macro_averages": {
            "retrieval": {"recall_at_5": 0.85, "mrr_at_5": 0.75},
            "generation": {"lexical_required_fact_coverage": 0.90},
            "verification": {"verification_coverage": 0.88},
        },
    }

    report = generate_markdown_report(spec, summary, metadata)

    assert "# AEG-RAG Phase 7B.6B Evaluation Report — full_aeg_rag" in report
    assert "test_run_123" in report
    assert "A. Retrieval Performance" in report
    assert "B. Generation & Answerability Performance" in report
    assert "C. Claim-Level Verification Performance" in report
    assert "2. Domain-Level Breakdown" in report
    assert "3. Resource and Latency Profiles" in report
    assert "Process RSS reflects total virtual-to-resident address space" in report


# -----------------------------------------------------------------------------
# 10. Additional Configuration Dispatch & Edge Case Tests
# -----------------------------------------------------------------------------


def test_engine_dispatch_hybrid_rag(mock_engine: BenchmarkExecutionEngine) -> None:
    """Verify that hybrid_rag calls retrieve and skips verification."""
    mock_engine.retriever.retrieve.return_value = [{"chunk_id": "c1", "page_number": 1, "document_id": "doc.pdf"}]
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="test",
        answer="Hybrid answer [S1].",
        sources=[SourceReference("[S1]", "c1", "doc.pdf", 1, "preview")],
        retrieval_strategy=None,
        retrieval_latency_ms=1.5,
        generation_latency_ms=4.0,
        model_load_latency_ms=0.0,
        total_latency_ms=5.5,
        prompt_tokens=10,
        completion_tokens=5,
        model_name="mock-model",
        has_insufficient_evidence=False,
    )

    q = {
        "question_id": "EXP-02",
        "question": "Query?",
        "document_filename": "doc.pdf",
        "expected_answerability": "answerable",
        "supporting_chunk_ids": ["c1"],
        "supporting_pages": [1],
    }

    result = mock_engine.evaluate_question(q, BenchmarkConfiguration.HYBRID_RAG)

    assert result.status == "success"
    mock_engine.retriever.retrieve.assert_called_once()
    mock_engine.generator.generate_response.assert_called_once()
    mock_engine.verifier_pipeline.verify.assert_not_called()
    assert result.verification_metrics.verification_executed is False


def test_engine_dispatch_ablation_no_routing(mock_engine: BenchmarkExecutionEngine) -> None:
    """Verify that ablation_no_routing retrieves candidates and unconditionally reranks."""
    mock_engine.retriever.retrieve.return_value = [{"chunk_id": "c1"}, {"chunk_id": "c2"}]
    mock_engine.reranker.rerank.return_value = [{"chunk_id": "c1", "page_number": 1, "document_id": "doc.pdf"}]
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="test",
        answer="Reranked answer [S1].",
        sources=[SourceReference("[S1]", "c1", "doc.pdf", 1, "preview")],
        retrieval_strategy="hybrid_reranked",
        retrieval_latency_ms=2.0,
        generation_latency_ms=4.0,
        model_load_latency_ms=0.0,
        total_latency_ms=6.0,
        prompt_tokens=10,
        completion_tokens=5,
        model_name="mock-model",
        has_insufficient_evidence=False,
    )
    mock_engine.verifier_pipeline.verify.return_value = MagicMock(claims=[], counts={})

    q = {
        "question_id": "EXP-03",
        "question": "Query?",
        "document_filename": "doc.pdf",
        "expected_answerability": "answerable",
        "supporting_chunk_ids": ["c1"],
        "supporting_pages": [1],
    }

    result = mock_engine.evaluate_question(q, BenchmarkConfiguration.ABLATION_NO_ROUTING)

    assert result.status == "success"
    mock_engine.retriever.retrieve.assert_called_once()
    mock_engine.reranker.rerank.assert_called_once()
    mock_engine.verifier_pipeline.verify.assert_called_once()


def test_engine_dispatch_ablation_no_reranking(mock_engine: BenchmarkExecutionEngine) -> None:
    """Verify that ablation_no_reranking uses router_no_rerank."""
    mock_routed = MagicMock(spec=RoutedRetrievalResult)
    mock_routed.results = [{"chunk_id": "c1", "page_number": 1, "document_id": "doc.pdf"}]
    mock_routed.retrieval_latency_ms = 1.0
    mock_routed.rerank_latency_ms = 0.0
    mock_routed.model_load_latency_ms = 0.0

    mock_engine.router_no_rerank.route_and_retrieve.return_value = mock_routed
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="test",
        answer="No rerank answer [S1].",
        sources=[SourceReference("[S1]", "c1", "doc.pdf", 1, "preview")],
        retrieval_strategy="hybrid",
        retrieval_latency_ms=1.0,
        generation_latency_ms=4.0,
        model_load_latency_ms=0.0,
        total_latency_ms=5.0,
        prompt_tokens=10,
        completion_tokens=5,
        model_name="mock-model",
        has_insufficient_evidence=False,
    )
    mock_engine.verifier_pipeline.verify.return_value = MagicMock(claims=[], counts={})

    q = {
        "question_id": "EXP-04",
        "question": "Query?",
        "document_filename": "doc.pdf",
        "expected_answerability": "answerable",
        "supporting_chunk_ids": ["c1"],
        "supporting_pages": [1],
    }

    result = mock_engine.evaluate_question(q, BenchmarkConfiguration.ABLATION_NO_RERANKING)

    assert result.status == "success"
    mock_engine.router_no_rerank.route_and_retrieve.assert_called_once()
    mock_engine.verifier_pipeline.verify.assert_called_once()


def test_engine_dispatch_ablation_no_nli(mock_engine: BenchmarkExecutionEngine) -> None:
    """Verify that ablation_no_nli executes verifier_pipeline_no_nli with NLI disabled."""
    mock_routed = MagicMock(spec=RoutedRetrievalResult)
    mock_routed.results = [{"chunk_id": "c1", "page_number": 1, "document_id": "doc.pdf"}]
    mock_routed.retrieval_latency_ms = 1.0
    mock_routed.rerank_latency_ms = 0.5
    mock_routed.model_load_latency_ms = 0.0

    mock_engine.router.route_and_retrieve.return_value = mock_routed
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="test",
        answer="No NLI answer [S1].",
        sources=[SourceReference("[S1]", "c1", "doc.pdf", 1, "preview")],
        retrieval_strategy="hybrid_reranked",
        retrieval_latency_ms=1.0,
        generation_latency_ms=4.0,
        model_load_latency_ms=0.0,
        total_latency_ms=5.0,
        prompt_tokens=10,
        completion_tokens=5,
        model_name="mock-model",
        has_insufficient_evidence=False,
    )
    mock_engine.verifier_pipeline_no_nli.verify.return_value = MagicMock(
        claims=[], counts={}, status="nli_disabled"
    )

    q = {
        "question_id": "EXP-05",
        "question": "Query?",
        "document_filename": "doc.pdf",
        "expected_answerability": "answerable",
        "supporting_chunk_ids": ["c1"],
        "supporting_pages": [1],
    }

    result = mock_engine.evaluate_question(q, BenchmarkConfiguration.ABLATION_NO_NLI)

    assert result.status == "success"
    mock_engine.router.route_and_retrieve.assert_called_once()
    mock_engine.verifier_pipeline_no_nli.verify.assert_called_once()
    mock_engine.verifier_pipeline.verify.assert_not_called()
    assert result.verification_metrics.verification_executed is True


def test_partially_answerable_aspect_handling() -> None:
    """Test retrieval and generation evaluation on partially answerable questions."""
    candidates = [{"chunk_id": "c_part_1", "page_number": 3, "document_id": "doc.pdf"}]
    ret_metrics = compute_retrieval_metrics(
        retrieved_candidates=candidates,
        supporting_chunk_ids=["c_part_1"],
        supporting_pages=[3],
        document_filename="doc.pdf",
        expected_answerability="partially_answerable",
    )
    assert ret_metrics.is_evaluable is True
    assert ret_metrics.recall_at_1 == 1.0
    assert ret_metrics.supporting_chunk_accuracy == 1.0

    gen_metrics = compute_generation_metrics(
        generated_answer="The network achieves 15 transactions per second, though latency is unstated [S1].",
        required_facts=["The network achieves 15 transactions per second."],
        expected_answerability="partially_answerable",
        sources=[SourceReference("[S1]", "c_part_1", "doc.pdf", 3, "snippet")],
        supporting_chunk_ids=["c_part_1"],
        supporting_pages=[3],
        generation_outcome=GenerationOutcome.SUCCESS,
    )
    assert gen_metrics.answerability_handling_correct is True
    assert gen_metrics.question_level_citation_grounding_precision == 1.0


def test_runner_error_handling_preserves_question_record(mock_engine: BenchmarkExecutionEngine) -> None:
    """When a component throws an exception, the question status is 'error' and denominator is preserved."""
    mock_engine.retriever.retrieve_dense.side_effect = RuntimeError("FAISS search failure")

    q = {
        "question_id": "EXP-FAIL",
        "question": "Crashing question?",
        "document_filename": "doc.pdf",
        "expected_answerability": "answerable",
    }

    result = mock_engine.evaluate_question(q, BenchmarkConfiguration.DENSE_BASELINE)

    assert result.status == "error"
    assert "FAISS search failure" in str(result.error_message)
    assert result.question_id == "EXP-FAIL"


def test_benchmark_runner_full_run_configuration(tmp_path: Path, mock_engine: BenchmarkExecutionEngine) -> None:
    """Test BenchmarkRunner writing all 5 output artifacts to disk."""
    mock_engine.retriever.retrieve_dense.return_value = [
        {"chunk_id": "c1", "page_number": 1, "document_id": "bct2marks.pdf"}
    ]
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="test",
        answer="Grounded answer [S1].",
        sources=[SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "preview")],
        retrieval_strategy=None,
        retrieval_latency_ms=1.0,
        generation_latency_ms=5.0,
        model_load_latency_ms=0.0,
        total_latency_ms=6.0,
        prompt_tokens=10,
        completion_tokens=5,
        model_name="mock-model",
        has_insufficient_evidence=False,
    )

    runner = BenchmarkRunner(engine=mock_engine, output_base_dir=tmp_path)
    mini_dataset = {
        "questions": [
            {
                "question_id": "EXP-01",
                "question": "What is a nonce?",
                "document_filename": "bct2marks.pdf",
                "expected_answerability": "answerable",
                "supporting_chunk_ids": ["c1"],
                "supporting_pages": [1],
                "required_facts": ["nonce definition"],
            }
        ]
    }

    summary = runner.run_configuration(
        config=BenchmarkConfiguration.DENSE_BASELINE,
        dataset=mini_dataset,
        run_id="test_run_artifacts",
    )

    run_dir = tmp_path / "test_run_artifacts"
    assert (run_dir / "config_snapshot.json").is_file()
    assert (run_dir / "metadata.json").is_file()
    assert (run_dir / "results.jsonl").is_file()
    assert (run_dir / "summary_metrics.json").is_file()
    assert (run_dir / "report.md").is_file()
    assert summary["total_questions"] == 1


# -----------------------------------------------------------------------------
# 11. Citation Grounding Edge Cases & No-NLI Pipeline Tests
# -----------------------------------------------------------------------------


def test_citation_metrics_zero_citations_returns_none() -> None:
    """When an answer contains zero citations, precision returns None (not 1.0)."""
    # Answerable question with zero citations: precision is None, recall is 0.0
    ans_metrics = compute_generation_metrics(
        generated_answer="A nonce is a variable number modified during mining without citing sources.",
        required_facts=["A nonce is a variable number."],
        expected_answerability="answerable",
        sources=[],
        supporting_chunk_ids=["chunk_target_1"],
        supporting_pages=[1],
        generation_outcome=GenerationOutcome.SUCCESS,
    )
    assert ans_metrics.total_citations_count == 0
    assert ans_metrics.question_level_citation_grounding_precision is None
    assert ans_metrics.question_level_citation_grounding_recall == 0.0

    # Unanswerable question with zero citations: precision is None, recall is None
    unans_metrics = compute_generation_metrics(
        generated_answer="The provided evidence does not contain sufficient information to answer.",
        required_facts=[],
        expected_answerability="unsupported_by_document",
        sources=[],
        supporting_chunk_ids=[],
        supporting_pages=[],
        generation_outcome=GenerationOutcome.SUCCESS,
    )
    assert unans_metrics.total_citations_count == 0
    assert unans_metrics.question_level_citation_grounding_precision is None
    assert unans_metrics.question_level_citation_grounding_recall is None


def test_citation_metrics_irrelevant_citations() -> None:
    """When citations point to irrelevant chunks/pages, precision and recall are 0.0."""
    source_ref = SourceReference(
        source_id="[S1]",
        chunk_id="chunk_irrelevant",
        filename="bct2marks.pdf",
        page_number=99,
        text_snippet="irrelevant text",
    )
    metrics = compute_generation_metrics(
        generated_answer="Blockchain achieves consensus through voting [S1].",
        required_facts=["consensus mechanisms"],
        expected_answerability="answerable",
        sources=[source_ref],
        supporting_chunk_ids=["chunk_target_1"],
        supporting_pages=[1],
        generation_outcome=GenerationOutcome.SUCCESS,
    )
    assert metrics.total_citations_count == 1
    assert metrics.valid_citations_count == 0
    assert metrics.question_level_citation_grounding_precision == 0.0
    assert metrics.question_level_citation_grounding_recall == 0.0


def test_citation_metrics_partially_correct_citations() -> None:
    """When some citations are valid and others irrelevant, precision and recall reflect the fractions."""
    s1 = SourceReference("[S1]", "chunk_target_1", "bct2marks.pdf", 1, "relevant snippet")
    s2 = SourceReference("[S2]", "chunk_irrelevant", "bct2marks.pdf", 99, "irrelevant snippet")

    metrics = compute_generation_metrics(
        generated_answer="Consensus is established [S1], but latency is variable [S2].",
        required_facts=["Consensus is established."],
        expected_answerability="answerable",
        sources=[s1, s2],
        supporting_chunk_ids=["chunk_target_1", "chunk_target_2"],
        supporting_pages=[1, 2],
        generation_outcome=GenerationOutcome.SUCCESS,
    )
    assert metrics.total_citations_count == 2
    assert metrics.valid_citations_count == 1
    assert metrics.question_level_citation_grounding_precision == 0.5  # 1 valid out of 2 total
    assert metrics.question_level_citation_grounding_recall == 0.5  # 1 target chunk cited out of 2


def test_citation_metrics_duplicate_citations_do_not_inflate_recall() -> None:
    """Repeating the same valid citation multiple times must not inflate recall beyond 1.0."""
    s1 = SourceReference("[S1]", "chunk_target_1", "bct2marks.pdf", 1, "target snippet")

    metrics = compute_generation_metrics(
        generated_answer="Distributed consensus ensures agreement [S1]. Proof of work uses nonce [S1].",
        required_facts=["consensus"],
        expected_answerability="answerable",
        sources=[s1],
        supporting_chunk_ids=["chunk_target_1"],
        supporting_pages=[1],
        generation_outcome=GenerationOutcome.SUCCESS,
    )
    assert metrics.total_citations_count == 2
    assert metrics.valid_citations_count == 2
    assert metrics.question_level_citation_grounding_precision == 1.0
    assert metrics.question_level_citation_grounding_recall == 1.0  # Exactly 1.0, not 2.0


def test_citation_metrics_multiple_supporting_chunks() -> None:
    """Evaluate citation recall when an answer grounds a subset of multiple required supporting chunks."""
    s1 = SourceReference("[S1]", "chunk_target_1", "bct2marks.pdf", 1, "first chunk")
    s2 = SourceReference("[S2]", "chunk_target_2", "bct2marks.pdf", 2, "second chunk")

    metrics = compute_generation_metrics(
        generated_answer="Block hashes depend on prev_hash [S1] and merkle root [S2].",
        required_facts=["block structure"],
        expected_answerability="answerable",
        sources=[s1, s2],
        supporting_chunk_ids=["chunk_target_1", "chunk_target_2", "chunk_target_3"],
        supporting_pages=[1, 2, 3],
        generation_outcome=GenerationOutcome.SUCCESS,
    )
    assert metrics.total_citations_count == 2
    assert metrics.valid_citations_count == 2
    assert metrics.question_level_citation_grounding_precision == 1.0
    assert metrics.question_level_citation_grounding_recall == pytest.approx(2.0 / 3.0, rel=1e-3)


def test_no_routing_ablation_spec_and_documentation() -> None:
    """Verify that ablation_no_routing documentation and candidate budgets match specifications."""
    spec = get_configuration_spec(BenchmarkConfiguration.ABLATION_NO_ROUTING)
    expected_clause = (
        "This configuration compares adaptive retrieval policy selection against a fixed "
        "hybrid-plus-reranking policy. It does not isolate routing independently from "
        "retrieval-backend selection and conditional reranking."
    )
    assert expected_clause in spec.ablation_scope
    assert spec.rerank_candidate_k == 10
    assert spec.default_top_k == 5
    assert spec.routing_enabled is False
    assert spec.reranking_enabled is True


def test_pipeline_no_nli_execution_and_typed_verdict() -> None:
    """Verify that ClaimVerificationPipeline(enable_nli=False) extracts claims and sets NLI_DISABLED."""
    from src.verification.evidence_aligner import EvidenceAligner
    from src.verification.pipeline import ClaimVerificationPipeline

    aligner = EvidenceAligner(tokenizer=FakeTokenizer())
    pipeline = ClaimVerificationPipeline(evidence_aligner=aligner, enable_nli=False)

    gen = GroundedGenerationResult(
        query="What is a nonce?",
        answer="A nonce is a variable number modified during mining [S1].",
        sources=[SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "A nonce is a 32-bit field.")],
        retrieval_strategy="hybrid_reranked",
        retrieval_latency_ms=1.0,
        generation_latency_ms=5.0,
        model_load_latency_ms=0.0,
        total_latency_ms=6.0,
        prompt_tokens=10,
        completion_tokens=5,
        model_name="mock-model",
        has_insufficient_evidence=False,
    )
    pool = [{"chunk_id": "c1", "text": "A nonce is a 32-bit field modified during mining.", "page_number": 1}]

    res = pipeline.verify(gen, pool)

    assert res.status == "nli_disabled"
    assert len(res.claims) >= 1
    for claim_rec in res.claims:
        assert claim_rec.verification.verdict == ClaimVerificationVerdict.NLI_DISABLED
        assert claim_rec.verification.inference_latency_ms == 0.0
        assert claim_rec.verification.is_short_circuited is True
        assert "NLI inference disabled by configuration" in claim_rec.verification.reason

    # Test metric computation on NLI_DISABLED result
    ver_metrics = compute_verification_metrics(
        res, expected_answerability="answerable", supporting_chunk_ids=["c1"]
    )
    assert ver_metrics.verification_executed is True
    assert ver_metrics.nli_disabled_claims == len(res.claims)
    assert ver_metrics.supported_claims == 0
    assert ver_metrics.contradicted_claims == 0
    assert ver_metrics.verification_coverage == 0.0
    assert ver_metrics.contradicted_claim_rate_on_answerable_queries == 0.0


# -----------------------------------------------------------------------------
# 12. Zero-Denominator Handling & No-NLI Timing Breakdown Tests (Phase 7B.6B.1.3)
# -----------------------------------------------------------------------------


def test_verification_metrics_zero_claims_unanswerable_returns_none() -> None:
    """Zero claims on an unanswerable query must yield None, not 0.0 (undefined 0/0)."""
    report = MagicMock()
    report.claims = []
    report.counts = {verdict.value: 0 for verdict in ClaimVerificationVerdict}

    metrics = compute_verification_metrics(
        verification_report=report,
        expected_answerability="unsupported_by_document",
        supporting_chunk_ids=[],
    )

    assert metrics.verification_executed is True
    assert metrics.total_claims == 0
    assert metrics.supported_claim_rate_on_unanswerable_queries is None
    assert metrics.contradicted_claim_rate_on_answerable_queries is None
    assert metrics.verification_coverage == 0.0


def test_verification_metrics_zero_claims_answerable_returns_none() -> None:
    """Zero claims on an answerable query must yield None, not 0.0 (undefined 0/0)."""
    report = MagicMock()
    report.claims = []
    report.counts = {verdict.value: 0 for verdict in ClaimVerificationVerdict}

    metrics = compute_verification_metrics(
        verification_report=report,
        expected_answerability="answerable",
        supporting_chunk_ids=["chunk_target_1"],
    )

    assert metrics.verification_executed is True
    assert metrics.total_claims == 0
    assert metrics.contradicted_claim_rate_on_answerable_queries is None
    assert metrics.supported_claim_rate_on_unanswerable_queries is None
    assert metrics.verification_coverage == 0.0


def test_mixed_group_aggregation_excludes_undefined_zero_claim_queries() -> None:
    """Micro-averaging must exclude None values and not treat zero-claim queries as 0.0."""
    # Q1: Answerable, 2 claims, 1 contradicted -> rate = 0.50
    q1 = QuestionEvaluationResult(
        question_id="Q1",
        domain="Blockchain",
        document_filename="bct2marks.pdf",
        question_type="direct_factual",
        expected_answerability="answerable",
        retrieval_metrics=RetrievalMetrics(is_evaluable=True),
        generation_metrics=GenerationMetrics(
            lexical_required_fact_coverage=1.0,
            lexical_required_fact_coverage_binary=1.0,
            facts_covered_count=1,
            total_facts_count=1,
            answerability_handling_correct=True,
            is_abstention=False,
            is_correct_abstention=None,
            is_unsupported_answer=None,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=1.0,
            question_level_citation_grounding_recall=1.0,
        ),
        verification_metrics=VerificationMetrics(
            verification_executed=True,
            total_claims=2,
            supported_claims=1,
            contradicted_claims=1,
            not_enough_info_claims=0,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            verification_coverage=1.0,
            contradicted_claim_rate_on_answerable_queries=0.5,
        ),
        resource_metrics=ResourceMetrics(
            end_to_end_latency_ms=10.0,
            retrieval_latency_ms=2.0,
            rerank_latency_ms=0.0,
            generation_latency_ms=5.0,
            verification_latency_ms=3.0,
            model_load_latency_ms=0.0,
            initial_rss_mb=100.0,
            final_rss_mb=100.0,
            peak_rss_mb=100.0,
            rss_delta_mb=0.0,
            available_memory_mb=1000.0,
        ),
    )

    # Q2: Answerable, 0 claims (e.g. refusal or non-verifiable) -> rate = None
    q2 = QuestionEvaluationResult(
        question_id="Q2",
        domain="Blockchain",
        document_filename="bct2marks.pdf",
        question_type="direct_factual",
        expected_answerability="answerable",
        retrieval_metrics=RetrievalMetrics(is_evaluable=True),
        generation_metrics=GenerationMetrics(
            lexical_required_fact_coverage=0.0,
            lexical_required_fact_coverage_binary=0.0,
            facts_covered_count=0,
            total_facts_count=1,
            answerability_handling_correct=False,
            is_abstention=True,
            is_correct_abstention=None,
            is_unsupported_answer=None,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=None,
            question_level_citation_grounding_recall=0.0,
        ),
        verification_metrics=VerificationMetrics(
            verification_executed=True,
            total_claims=0,
            supported_claims=0,
            contradicted_claims=0,
            not_enough_info_claims=0,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            verification_coverage=0.0,
            contradicted_claim_rate_on_answerable_queries=None,
        ),
        resource_metrics=ResourceMetrics(
            end_to_end_latency_ms=10.0,
            retrieval_latency_ms=2.0,
            rerank_latency_ms=0.0,
            generation_latency_ms=5.0,
            verification_latency_ms=3.0,
            model_load_latency_ms=0.0,
            initial_rss_mb=100.0,
            final_rss_mb=100.0,
            peak_rss_mb=100.0,
            rss_delta_mb=0.0,
            available_memory_mb=1000.0,
        ),
    )

    # Q3: Answerable, 1 claim, 0 contradicted -> rate = 0.0
    q3 = QuestionEvaluationResult(
        question_id="Q3",
        domain="Blockchain",
        document_filename="bct2marks.pdf",
        question_type="direct_factual",
        expected_answerability="answerable",
        retrieval_metrics=RetrievalMetrics(is_evaluable=True),
        generation_metrics=GenerationMetrics(
            lexical_required_fact_coverage=1.0,
            lexical_required_fact_coverage_binary=1.0,
            facts_covered_count=1,
            total_facts_count=1,
            answerability_handling_correct=True,
            is_abstention=False,
            is_correct_abstention=None,
            is_unsupported_answer=None,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=1.0,
            question_level_citation_grounding_recall=1.0,
        ),
        verification_metrics=VerificationMetrics(
            verification_executed=True,
            total_claims=1,
            supported_claims=1,
            contradicted_claims=0,
            not_enough_info_claims=0,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            verification_coverage=1.0,
            contradicted_claim_rate_on_answerable_queries=0.0,
        ),
        resource_metrics=ResourceMetrics(
            end_to_end_latency_ms=10.0,
            retrieval_latency_ms=2.0,
            rerank_latency_ms=0.0,
            generation_latency_ms=5.0,
            verification_latency_ms=3.0,
            model_load_latency_ms=0.0,
            initial_rss_mb=100.0,
            final_rss_mb=100.0,
            peak_rss_mb=100.0,
            rss_delta_mb=0.0,
            available_memory_mb=1000.0,
        ),
    )

    summary = aggregate_benchmark_metrics([q1, q2, q3])
    ver_micro = summary["micro_averages"]["verification"]
    ver_qmac = summary["question_macro_averages"]["verification"]

    # True pooled micro: (1 contradicted claim) / (2 + 1 claims) = 1/3 = 0.3333
    assert ver_micro["contradicted_claim_rate_on_answerable_queries"] == pytest.approx(1.0 / 3.0, rel=1e-3)
    assert ver_micro["evaluable_answerable_claim_questions"] == 2
    assert ver_micro["excluded_answerable_zero_claim_questions"] == 1

    # Question-macro: (0.50 + 0.0) / 2 = 0.2500 (weights each evaluable question equally)
    assert ver_qmac["contradicted_claim_rate_on_answerable_queries"] == pytest.approx(0.25, rel=1e-3)


def test_macro_aggregation_with_undefined_values() -> None:
    """Macro-averaging must average only over domains with evaluable rates, ignoring None domains."""
    # Domain 1: Unanswerable, rate = 0.40
    res_d1 = [
        QuestionEvaluationResult(
            question_id="D1-1",
            domain="Blockchain",
            document_filename="bct2marks.pdf",
            question_type="unanswerable",
            expected_answerability="unsupported_by_document",
            retrieval_metrics=RetrievalMetrics(is_evaluable=False),
            generation_metrics=GenerationMetrics(
                lexical_required_fact_coverage=None,
                lexical_required_fact_coverage_binary=None,
                facts_covered_count=0,
                total_facts_count=0,
                answerability_handling_correct=False,
                is_abstention=False,
                is_correct_abstention=False,
                is_unsupported_answer=True,
                has_negation_inversion=False,
                question_level_citation_grounding_precision=None,
                question_level_citation_grounding_recall=None,
            ),
            verification_metrics=VerificationMetrics(
                verification_executed=True,
                total_claims=5,
                supported_claims=2,
                contradicted_claims=0,
                not_enough_info_claims=3,
                conflicting_evidence_claims=0,
                unverifiable_claims=0,
                token_budget_exceeded_claims=0,
                verification_error_claims=0,
                supported_claim_rate_on_unanswerable_queries=0.40,
            ),
            resource_metrics=ResourceMetrics(10.0, 2.0, 0.0, 5.0, 3.0, 0.0, 100.0, 100.0, 100.0, 0.0, 1000.0),
        )
    ]

    # Domain 2: Unanswerable, perfectly abstained, 0 claims -> rate = None
    res_d2 = [
        QuestionEvaluationResult(
            question_id="D2-1",
            domain="English",
            document_filename="keerthiEnglishclass.pdf",
            question_type="unanswerable",
            expected_answerability="unsupported_by_document",
            retrieval_metrics=RetrievalMetrics(is_evaluable=False),
            generation_metrics=GenerationMetrics(
                lexical_required_fact_coverage=None,
                lexical_required_fact_coverage_binary=None,
                facts_covered_count=0,
                total_facts_count=0,
                answerability_handling_correct=True,
                is_abstention=True,
                is_correct_abstention=True,
                is_unsupported_answer=False,
                has_negation_inversion=False,
                question_level_citation_grounding_precision=None,
                question_level_citation_grounding_recall=None,
            ),
            verification_metrics=VerificationMetrics(
                verification_executed=True,
                total_claims=0,
                supported_claims=0,
                contradicted_claims=0,
                not_enough_info_claims=0,
                conflicting_evidence_claims=0,
                unverifiable_claims=0,
                token_budget_exceeded_claims=0,
                verification_error_claims=0,
                supported_claim_rate_on_unanswerable_queries=None,
            ),
            resource_metrics=ResourceMetrics(10.0, 2.0, 0.0, 5.0, 3.0, 0.0, 100.0, 100.0, 100.0, 0.0, 1000.0),
        )
    ]

    # Domain 3: Unanswerable, rate = 0.20
    res_d3 = [
        QuestionEvaluationResult(
            question_id="D3-1",
            domain="LLM",
            document_filename="llm book.pdf",
            question_type="unanswerable",
            expected_answerability="unsupported_by_document",
            retrieval_metrics=RetrievalMetrics(is_evaluable=False),
            generation_metrics=GenerationMetrics(
                lexical_required_fact_coverage=None,
                lexical_required_fact_coverage_binary=None,
                facts_covered_count=0,
                total_facts_count=0,
                answerability_handling_correct=False,
                is_abstention=False,
                is_correct_abstention=False,
                is_unsupported_answer=True,
                has_negation_inversion=False,
                question_level_citation_grounding_precision=None,
                question_level_citation_grounding_recall=None,
            ),
            verification_metrics=VerificationMetrics(
                verification_executed=True,
                total_claims=5,
                supported_claims=1,
                contradicted_claims=0,
                not_enough_info_claims=4,
                conflicting_evidence_claims=0,
                unverifiable_claims=0,
                token_budget_exceeded_claims=0,
                verification_error_claims=0,
                supported_claim_rate_on_unanswerable_queries=0.20,
            ),
            resource_metrics=ResourceMetrics(10.0, 2.0, 0.0, 5.0, 3.0, 0.0, 100.0, 100.0, 100.0, 0.0, 1000.0),
        )
    ]

    summary = aggregate_benchmark_metrics(res_d1 + res_d2 + res_d3)
    macro_unans = summary["unweighted_macro_averages"]["verification"]["supported_claim_rate_on_unanswerable_queries"]

    # Macro average over evaluable domains (Blockchain=0.40, LLM=0.20): (0.40 + 0.20) / 2 = 0.30 (NOT 0.20)
    assert macro_unans == pytest.approx(0.30, rel=1e-3)


def test_no_nli_stage_timing_and_report_breakdown() -> None:
    """Verify that ablation_no_nli captures extraction, alignment, and 0.0 NLI latency in report and metrics."""
    from src.verification.evidence_aligner import EvidenceAligner
    from src.verification.pipeline import ClaimVerificationPipeline

    aligner = EvidenceAligner(tokenizer=FakeTokenizer())
    pipeline = ClaimVerificationPipeline(evidence_aligner=aligner, enable_nli=False)

    gen = GroundedGenerationResult(
        query="What is a nonce?",
        answer="A nonce is a variable number modified during mining [S1].",
        sources=[SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "A nonce is a 32-bit field.")],
        retrieval_strategy="hybrid_reranked",
        retrieval_latency_ms=1.0,
        generation_latency_ms=5.0,
        model_load_latency_ms=0.0,
        total_latency_ms=6.0,
        prompt_tokens=10,
        completion_tokens=5,
        model_name="mock-model",
        has_insufficient_evidence=False,
    )
    pool = [{"chunk_id": "c1", "text": "A nonce is a 32-bit field modified during mining.", "page_number": 1}]

    ver_res = pipeline.verify(gen, pool)

    assert ver_res.extraction_latency_ms >= 0.0
    assert ver_res.alignment_latency_ms >= 0.0
    assert ver_res.nli_latency_ms == 0.0
    assert ver_res.total_verification_latency_ms >= 0.0

    # Test report generation for ablation_no_nli
    spec = get_configuration_spec(BenchmarkConfiguration.ABLATION_NO_NLI)
    metadata = collect_system_metadata()
    summary = {
        "run_id": "test_no_nli_timing_run",
        "micro_averages": {
            "retrieval": {},
            "generation": {},
            "verification": {},
            "resources": {
                "verification_latency_ms": {"mean": 2.5, "median": 2.5, "p95": 3.0, "min": 2.0, "max": 3.0},
                "claim_extraction_latency_ms": {"mean": 1.0, "median": 1.0, "p95": 1.2, "min": 0.8, "max": 1.2},
                "evidence_alignment_latency_ms": {"mean": 1.5, "median": 1.5, "p95": 1.8, "min": 1.2, "max": 1.8},
                "nli_inference_latency_ms": {"mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0},
            },
        },
        "domain_breakdown": {},
        "unweighted_macro_averages": {},
    }

    report = generate_markdown_report(spec, summary, metadata)

    assert "Total Verification Latency (ms)" in report
    assert "Claim Extraction Latency (ms)" in report
    assert "Evidence Alignment/Bundling Latency (ms)" in report
    assert "NLI Inference Latency (ms)" in report
    assert "Ablation No NLI Stage Latency Breakdown" in report
    assert "NLI neural inference was disabled (0.0 ms)" in report


# -----------------------------------------------------------------------------
# 10. Aggregation Semantics & Dry-Run Integrity Regression Tests (Phase 7B.6B.1.4)
# -----------------------------------------------------------------------------


def test_micro_vs_question_macro_imbalanced_denominators() -> None:
    """Deliberately imbalanced denominators must prove micro and macro differ.

    Numerical Example:
    - Q1: 1 claim extracted, 1 verdict is SUPPORTED (ratio = 1/1 = 1.0000).
    - Q2: 9 claims extracted, 1 verdict is SUPPORTED (ratio = 1/9 = 0.1111).
    Question-Macro: (1.0000 + 0.1111) / 2 = 0.5556
    Pooled Micro:   (1 + 1) / (1 + 9) = 2 / 10 = 0.2000
    """
    dummy_resource = ResourceMetrics(
        10.0, 2.0, 0.0, 5.0, 3.0, 0.0, 100.0, 100.0, 100.0, 0.0, 1000.0
    )

    q1 = QuestionEvaluationResult(
        question_id="IMB-1",
        domain="Blockchain",
        document_filename="bct2marks.pdf",
        question_type="direct_factual",
        expected_answerability="answerable",
        retrieval_metrics=RetrievalMetrics(
            is_evaluable=True,
            recall_at_5=1.0,
            ground_truth_chunk_ids=["chunk_1"],
            retrieved_chunk_ids=["chunk_1"],
        ),
        generation_metrics=GenerationMetrics(
            lexical_required_fact_coverage=1.0,
            lexical_required_fact_coverage_binary=1.0,
            facts_covered_count=1,
            total_facts_count=1,
            answerability_handling_correct=True,
            is_abstention=False,
            is_correct_abstention=None,
            is_unsupported_answer=None,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=1.0,
            question_level_citation_grounding_recall=1.0,
            valid_citations_count=1,
            total_citations_count=1,
            target_chunks_cited_count=1,
            target_chunks_count=1,
        ),
        verification_metrics=VerificationMetrics(
            verification_executed=True,
            total_claims=1,
            supported_claims=1,
            contradicted_claims=0,
            not_enough_info_claims=0,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            supported_claim_rate=1.0,
            verification_coverage=1.0,
        ),
        resource_metrics=dummy_resource,
    )

    q2 = QuestionEvaluationResult(
        question_id="IMB-2",
        domain="Blockchain",
        document_filename="bct2marks.pdf",
        question_type="direct_factual",
        expected_answerability="answerable",
        retrieval_metrics=RetrievalMetrics(
            is_evaluable=True,
            recall_at_5=round(1.0 / 9.0, 4),
            ground_truth_chunk_ids=[f"chunk_{i}" for i in range(1, 10)],
            retrieved_chunk_ids=["chunk_1", "other_1", "other_2", "other_3", "other_4"],
        ),
        generation_metrics=GenerationMetrics(
            lexical_required_fact_coverage=round(1.0 / 9.0, 4),
            lexical_required_fact_coverage_binary=0.0,
            facts_covered_count=1,
            total_facts_count=9,
            answerability_handling_correct=True,
            is_abstention=False,
            is_correct_abstention=None,
            is_unsupported_answer=None,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=round(1.0 / 9.0, 4),
            question_level_citation_grounding_recall=round(1.0 / 9.0, 4),
            valid_citations_count=1,
            total_citations_count=9,
            target_chunks_cited_count=1,
            target_chunks_count=9,
        ),
        verification_metrics=VerificationMetrics(
            verification_executed=True,
            total_claims=9,
            supported_claims=1,
            contradicted_claims=0,
            not_enough_info_claims=8,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            supported_claim_rate=round(1.0 / 9.0, 4),
            verification_coverage=round(1.0 / 9.0, 4),
        ),
        resource_metrics=dummy_resource,
    )

    summary = aggregate_benchmark_metrics([q1, q2])

    # 1. Verification Supported-Claim Rate
    q_macro_supp = summary["question_macro_averages"]["verification"]["supported_claim_rate"]
    assert q_macro_supp == pytest.approx(0.5556, rel=1e-3)
    micro_supp = summary["micro_averages"]["verification"]["supported_claim_rate"]
    assert micro_supp == pytest.approx(0.2000, rel=1e-3)
    assert micro_supp != q_macro_supp

    # 2. Retrieval Recall@5
    q_macro_r5 = summary["question_macro_averages"]["retrieval"]["recall_at_5"]
    assert q_macro_r5 == pytest.approx(0.5556, rel=1e-3)
    micro_r5 = summary["micro_averages"]["retrieval"]["recall_at_5"]
    assert micro_r5 == pytest.approx(0.2000, rel=1e-3)
    assert micro_r5 != q_macro_r5

    # 3. Citation Grounding Precision
    q_macro_prec = summary["question_macro_averages"]["generation"]["question_level_citation_grounding_precision"]
    assert q_macro_prec == pytest.approx(0.5556, rel=1e-3)
    micro_prec = summary["micro_averages"]["generation"]["question_level_citation_grounding_precision"]
    assert micro_prec == pytest.approx(0.2000, rel=1e-3)
    assert micro_prec != q_macro_prec


def test_domain_macro_aggregation_weights_domains_equally_with_undefined() -> None:
    """Domain-macro must weight each domain equally and exclude undefined domains from arithmetic mean."""
    dummy_resource = ResourceMetrics(10.0, 2.0, 0.0, 5.0, 3.0, 0.0, 100.0, 100.0, 100.0, 0.0, 1000.0)

    # Domain 1 (Blockchain): 1 question, rate = 0.80
    d1_res = [
        QuestionEvaluationResult(
            question_id="BCT-1",
            domain="Blockchain",
            document_filename="bct2marks.pdf",
            question_type="direct_factual",
            expected_answerability="answerable",
            retrieval_metrics=RetrievalMetrics(is_evaluable=True),
            generation_metrics=GenerationMetrics(
                lexical_required_fact_coverage=1.0,
                lexical_required_fact_coverage_binary=1.0,
                facts_covered_count=1,
                total_facts_count=1,
                answerability_handling_correct=True,
                is_abstention=False,
                is_correct_abstention=None,
                is_unsupported_answer=None,
                has_negation_inversion=False,
                question_level_citation_grounding_precision=1.0,
                question_level_citation_grounding_recall=1.0,
            ),
            verification_metrics=VerificationMetrics(
                verification_executed=True,
                total_claims=5,
                supported_claims=4,
                contradicted_claims=0,
                not_enough_info_claims=1,
                conflicting_evidence_claims=0,
                unverifiable_claims=0,
                token_budget_exceeded_claims=0,
                verification_error_claims=0,
                supported_claim_rate=0.80,
                verification_coverage=0.80,
            ),
            resource_metrics=dummy_resource,
        )
    ]

    # Domain 2 (English): 5 questions, all 0 claims -> rate = None
    d2_res = [
        QuestionEvaluationResult(
            question_id=f"ENG-{i}",
            domain="English",
            document_filename="keerthiEnglishclass.pdf",
            question_type="direct_factual",
            expected_answerability="answerable",
            retrieval_metrics=RetrievalMetrics(is_evaluable=True),
            generation_metrics=GenerationMetrics(
                lexical_required_fact_coverage=0.0,
                lexical_required_fact_coverage_binary=0.0,
                facts_covered_count=0,
                total_facts_count=1,
                answerability_handling_correct=False,
                is_abstention=True,
                is_correct_abstention=None,
                is_unsupported_answer=None,
                has_negation_inversion=False,
                question_level_citation_grounding_precision=None,
                question_level_citation_grounding_recall=None,
            ),
            verification_metrics=VerificationMetrics(
                verification_executed=True,
                total_claims=0,
                supported_claims=0,
                contradicted_claims=0,
                not_enough_info_claims=0,
                conflicting_evidence_claims=0,
                unverifiable_claims=0,
                token_budget_exceeded_claims=0,
                verification_error_claims=0,
                supported_claim_rate=None,
                verification_coverage=None,
            ),
            resource_metrics=dummy_resource,
        )
        for i in range(5)
    ]

    # Domain 3 (LLM): 20 questions, all rate = 0.40
    d3_res = [
        QuestionEvaluationResult(
            question_id=f"LLM-{i}",
            domain="LLM",
            document_filename="llm book.pdf",
            question_type="direct_factual",
            expected_answerability="answerable",
            retrieval_metrics=RetrievalMetrics(is_evaluable=True),
            generation_metrics=GenerationMetrics(
                lexical_required_fact_coverage=0.5,
                lexical_required_fact_coverage_binary=1.0,
                facts_covered_count=1,
                total_facts_count=1,
                answerability_handling_correct=True,
                is_abstention=False,
                is_correct_abstention=None,
                is_unsupported_answer=None,
                has_negation_inversion=False,
                question_level_citation_grounding_precision=0.4,
                question_level_citation_grounding_recall=0.4,
            ),
            verification_metrics=VerificationMetrics(
                verification_executed=True,
                total_claims=5,
                supported_claims=2,
                contradicted_claims=0,
                not_enough_info_claims=3,
                conflicting_evidence_claims=0,
                unverifiable_claims=0,
                token_budget_exceeded_claims=0,
                verification_error_claims=0,
                supported_claim_rate=0.40,
                verification_coverage=0.40,
            ),
            resource_metrics=dummy_resource,
        )
        for i in range(20)
    ]

    summary = aggregate_benchmark_metrics(d1_res + d2_res + d3_res)
    domain_macro_supp = summary["unweighted_macro_averages"]["verification"]["supported_claim_rate"]

    # Evaluated only over Blockchain (0.80) and LLM (0.40): (0.80 + 0.40) / 2 = 0.6000
    # Equal weight (1/2 each), not overpowered by LLM's 20 questions
    assert domain_macro_supp == pytest.approx(0.6000, rel=1e-3)


def test_duplicate_citations_do_not_inflate_recall_micro_and_question() -> None:
    """Duplicate citation references in an answer must not inflate recall beyond 1.0."""
    sources = [
        SourceReference("[S1]", "chunk_alpha", "bct2marks.pdf", 1, "Preview text alpha"),
    ]
    gen_answer = "This sentence cites the same chunk thrice: [S1] and also [S1], and finally [S1]."
    supporting_chunks = ["chunk_alpha"]

    metrics = compute_generation_metrics(
        generated_answer=gen_answer,
        required_facts=["consensus mechanism"],
        expected_answerability="answerable",
        sources=sources,
        supporting_chunk_ids=supporting_chunks,
        supporting_pages=[1],
        generation_outcome=GenerationOutcome.SUCCESS,
    )

    # 3 citation occurrences, but only 1 unique chunk cited
    assert metrics.total_citations_count == 3
    assert metrics.valid_citations_count == 3
    assert metrics.target_chunks_cited_count == 1
    assert metrics.target_chunks_count == 1
    assert metrics.question_level_citation_grounding_recall == 1.0  # Not 3.0

    # In micro aggregation
    dummy_resource = ResourceMetrics(10.0, 2.0, 0.0, 5.0, 3.0, 0.0, 100.0, 100.0, 100.0, 0.0, 1000.0)
    res = QuestionEvaluationResult(
        question_id="DUP-1",
        domain="Blockchain",
        document_filename="bct2marks.pdf",
        question_type="direct_factual",
        expected_answerability="answerable",
        retrieval_metrics=RetrievalMetrics(is_evaluable=True),
        generation_metrics=metrics,
        verification_metrics=VerificationMetrics(
            verification_executed=False,
            total_claims=0,
            supported_claims=0,
            contradicted_claims=0,
            not_enough_info_claims=0,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
        ),
        resource_metrics=dummy_resource,
    )

    summary = aggregate_benchmark_metrics([res])
    assert summary["micro_averages"]["generation"]["question_level_citation_grounding_recall"] == 1.0


def test_dry_run_warning_in_all_four_artifacts(tmp_path: Path, mock_engine: BenchmarkExecutionEngine) -> None:
    """Dry-run executions must expose the prominent warning in report.md, metadata, results, and summary."""
    runner = BenchmarkRunner(engine=mock_engine, output_base_dir=tmp_path)
    mock_engine.retriever.retrieve_dense.return_value = [
        {"chunk_id": "c1", "page_number": 1, "document_id": "bct2marks.pdf"}
    ]
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="test",
        answer="Grounded answer [S1].",
        sources=[SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "preview")],
        retrieval_strategy="dense",
        retrieval_latency_ms=1.0,
        generation_latency_ms=2.0,
        model_load_latency_ms=0.0,
        total_latency_ms=3.0,
        prompt_tokens=5,
        completion_tokens=5,
        model_name="mock",
        has_insufficient_evidence=False,
    )

    dataset = {
        "dataset_metadata": {"schema_version": "2.0"},
        "questions": [
            {
                "question_id": "DRY-1",
                "domain": "Blockchain",
                "document_filename": "bct2marks.pdf",
                "question": "What is PoW?",
                "question_type": "direct_factual",
                "expected_answerability": "answerable",
                "supporting_evidence": {"chunk_ids": ["c1"], "page_numbers": [1]},
                "ground_truth_answer": {"required_facts": ["Proof of work"]},
            }
        ],
    }

    warning_text = "DRY RUN — SYNTHETIC MOCK DATA — NOT REAL PERFORMANCE MEASUREMENTS"
    run_id = "test_dry_run_artifact_check"

    summary = runner.run_configuration(
        config=BenchmarkConfiguration.DENSE_BASELINE,
        dataset=dataset,
        run_id=run_id,
        is_dry_run=True,
    )

    run_dir = tmp_path / run_id

    # 1. summary_metrics.json
    assert summary["is_dry_run"] is True
    assert summary["warning"] == warning_text
    with open(run_dir / "summary_metrics.json", "r", encoding="utf-8") as f:
        loaded_summary = json.load(f)
        assert loaded_summary["is_dry_run"] is True
        assert loaded_summary["warning"] == warning_text

    # 2. metadata.json
    with open(run_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
        assert meta["is_dry_run"] is True
        assert meta["warning"] == warning_text

    # 3. results.jsonl
    with open(run_dir / "results.jsonl", "r", encoding="utf-8") as f:
        line = f.readline().strip()
        record = json.loads(line)
        assert record["is_dry_run"] is True
        assert record["warning"] == warning_text

    # 4. report.md
    with open(run_dir / "report.md", "r", encoding="utf-8") as f:
        report_content = f.read()
        assert warning_text in report_content
        assert "**Is Dry Run:** `True`" in report_content


def test_prevent_overwriting_existing_run_directory(tmp_path: Path, mock_engine: BenchmarkExecutionEngine) -> None:
    """Attempting to run a configuration into an existing non-empty directory must raise FileExistsError."""
    runner = BenchmarkRunner(engine=mock_engine, output_base_dir=tmp_path)
    run_dir = tmp_path / "colliding_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "existing_artifact.txt").write_text("pre-existing data")

    dataset = {"questions": []}

    with pytest.raises(FileExistsError, match="strictly prohibited to prevent artifact contamination"):
        runner.run_configuration(
            config=BenchmarkConfiguration.DENSE_BASELINE,
            dataset=dataset,
            run_id="colliding_run",
            is_dry_run=False,
        )


def test_prevent_mixing_dry_run_and_real_benchmark_results(tmp_path: Path) -> None:
    """verify_benchmark_run_integrity must raise ValueError when mixing dry-run and real runs."""
    dry_summary = {"run_id": "dry_1", "is_dry_run": True}
    real_summary = {"run_id": "real_1", "is_dry_run": False}

    # Clean sets must pass
    assert verify_benchmark_run_integrity([dry_summary, {"run_id": "dry_2", "is_dry_run": True}]) is True
    assert verify_benchmark_run_integrity([real_summary, {"run_id": "real_2", "is_dry_run": False}]) is True

    # Mixed set must raise ValueError
    with pytest.raises(
        ValueError, match="Attempted to combine dry-run synthetic mock data with real benchmark results"
    ):
        verify_benchmark_run_integrity([dry_summary, real_summary])

    # Path-based check
    dir_dry = tmp_path / "dir_dry"
    dir_dry.mkdir()
    (dir_dry / "summary_metrics.json").write_text(json.dumps(dry_summary))

    dir_real = tmp_path / "dir_real"
    dir_real.mkdir()
    (dir_real / "summary_metrics.json").write_text(json.dumps(real_summary))

    with pytest.raises(ValueError, match="Attempted to combine dry-run synthetic mock data"):
        verify_benchmark_run_integrity([dir_dry, dir_real])


def test_dry_run_neural_model_isolation() -> None:
    """Dry-run execution components must operate purely with mocks and zero neural weight loading."""
    from scripts.run_phase7b6b_benchmark import MockEmbedder, MockLLMClient, MockNLIVerifier, MockTokenizer

    # 1. MockEmbedder creates deterministic synthetic numpy vectors without torch/SentenceTransformer
    embedder = MockEmbedder(dimension=64)
    embs = embedder.embed_batch(["Test query"])
    assert embs.shape == (1, 64)

    # 2. MockTokenizer creates simulated token IDs without downloading huggingface tokenizers
    tok = MockTokenizer(model_max_length=512)
    ids = tok("premise text", "hypothesis text")
    assert "input_ids" in ids
    assert len(ids["input_ids"]) > 0

    # 3. MockLLMClient generates responses without network or Ollama
    client = MockLLMClient()
    resp = client.generate("user prompt", system="system prompt")
    assert resp.done is True
    assert "[S1]" in resp.response_text

    # 4. MockNLIVerifier runs without loading RoBERTa or PyTorch neural weights
    verifier = MockNLIVerifier()
    assert verifier.is_model_loaded() is True


def test_mrr_classification_in_macro_averages_and_report() -> None:
    """MRR is an arithmetic mean of reciprocal ranks, not a pooled micro ratio.

    It must be reported under question_macro_averages and domain_macro, and marked
    as None / N/A (Query Mean) under pooled micro.
    """
    dummy_resource = ResourceMetrics(10.0, 2.0, 0.0, 5.0, 3.0, 0.0, 100.0, 100.0, 100.0, 0.0, 1000.0)
    q1 = QuestionEvaluationResult(
        question_id="MRR-1",
        domain="Blockchain",
        document_filename="bct2marks.pdf",
        question_type="direct_factual",
        expected_answerability="answerable",
        retrieval_metrics=RetrievalMetrics(is_evaluable=True, recall_at_5=1.0, mrr_at_5=1.0),
        generation_metrics=GenerationMetrics(
            lexical_required_fact_coverage=1.0,
            lexical_required_fact_coverage_binary=1.0,
            facts_covered_count=1,
            total_facts_count=1,
            answerability_handling_correct=True,
            is_abstention=False,
            is_correct_abstention=None,
            is_unsupported_answer=None,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=1.0,
            question_level_citation_grounding_recall=1.0,
        ),
        verification_metrics=VerificationMetrics(
            verification_executed=True,
            total_claims=1,
            supported_claims=1,
            contradicted_claims=0,
            not_enough_info_claims=0,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            supported_claim_rate=1.0,
            verification_coverage=1.0,
        ),
        resource_metrics=dummy_resource,
    )
    q2 = QuestionEvaluationResult(
        question_id="MRR-2",
        domain="Blockchain",
        document_filename="bct2marks.pdf",
        question_type="direct_factual",
        expected_answerability="answerable",
        retrieval_metrics=RetrievalMetrics(is_evaluable=True, recall_at_5=1.0, mrr_at_5=0.5),
        generation_metrics=GenerationMetrics(
            lexical_required_fact_coverage=1.0,
            lexical_required_fact_coverage_binary=1.0,
            facts_covered_count=1,
            total_facts_count=1,
            answerability_handling_correct=True,
            is_abstention=False,
            is_correct_abstention=None,
            is_unsupported_answer=None,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=1.0,
            question_level_citation_grounding_recall=1.0,
        ),
        verification_metrics=VerificationMetrics(
            verification_executed=True,
            total_claims=1,
            supported_claims=1,
            contradicted_claims=0,
            not_enough_info_claims=0,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            supported_claim_rate=1.0,
            verification_coverage=1.0,
        ),
        resource_metrics=dummy_resource,
    )

    summary = aggregate_benchmark_metrics([q1, q2])

    # 1. Under micro_averages: mrr_at_5 is None (not a pooled ratio)
    assert summary["micro_averages"]["retrieval"]["mrr_at_5"] is None
    assert summary["micro_averages"]["retrieval"]["mrr_at_5_query_level_mean"] == pytest.approx(0.75, rel=1e-3)

    # 2. Under question_macro_averages: reported as arithmetic mean across evaluable queries: (1.0 + 0.5) / 2 = 0.75
    assert summary["question_macro_averages"]["retrieval"]["mrr_at_5"] == pytest.approx(0.75, rel=1e-3)

    # 3. Under domain_breakdown: reported as domain's query-level mean
    assert summary["domain_breakdown"]["Blockchain"]["retrieval"]["mrr_at_5"] == pytest.approx(0.75, rel=1e-3)

    # 4. Under unweighted_macro_averages: reported as domain macro MRR
    assert summary["unweighted_macro_averages"]["retrieval"]["mrr_at_5"] == pytest.approx(0.75, rel=1e-3)

    # 5. Markdown report formats MRR with N/A (Query Mean) under pooled micro column
    spec = get_configuration_spec(BenchmarkConfiguration.DENSE_BASELINE)
    metadata = collect_system_metadata()
    report = generate_markdown_report(spec, summary, metadata)
    assert "| MRR@5 | N/A (Query Mean) | 0.7500 | 0.7500 |" in report


def test_domain_macro_formula_with_imbalanced_sizes_and_denominators() -> None:
    """Verify DomainMacro = (1/D) * sum(sum_i num_di / sum_i denom_di).

    Domain 1 (Blockchain, 2 questions with imbalanced claim counts):
    - Q1: 1 claim, 1 supported (1/1)
    - Q2: 9 claims, 1 supported (1/9)
    Domain 1 pooled ratio = (1 + 1) / (1 + 9) = 2/10 = 0.2000.
    Domain 1 MRR: Q1 has RR=1.0, Q2 has RR=0.5 -> MRR = (1.0 + 0.5)/2 = 0.7500.

    Domain 2 (English, 1 question):
    - Q3: 4 claims, 3 supported (3/4 = 0.7500).
    - Q3 has RR=0.25 -> MRR = 0.2500.

    Domain 3 (LLM, 1 question):
    - Q4: 0 claims, unanswerable -> zero denominator, returns None.

    DomainMacro Supported Claim Rate:
        (0.2000 + 0.7500) / 2 = 0.4750 (equal 1/2 weight; Domain 3 excluded).
    DomainMacro MRR:
        (0.7500 + 0.2500) / 2 = 0.5000 (equal 1/2 weight; Domain 3 excluded).
    """
    dummy_resource = ResourceMetrics(10.0, 2.0, 0.0, 5.0, 3.0, 0.0, 100.0, 100.0, 100.0, 0.0, 1000.0)

    # Domain 1 (Blockchain)
    q1 = QuestionEvaluationResult(
        question_id="D1-Q1",
        domain="Blockchain",
        document_filename="bct2marks.pdf",
        question_type="direct_factual",
        expected_answerability="answerable",
        retrieval_metrics=RetrievalMetrics(is_evaluable=True, recall_at_5=1.0, mrr_at_5=1.0),
        generation_metrics=GenerationMetrics(
            lexical_required_fact_coverage=1.0,
            lexical_required_fact_coverage_binary=1.0,
            facts_covered_count=1,
            total_facts_count=1,
            answerability_handling_correct=True,
            is_abstention=False,
            is_correct_abstention=None,
            is_unsupported_answer=None,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=1.0,
            question_level_citation_grounding_recall=1.0,
        ),
        verification_metrics=VerificationMetrics(
            verification_executed=True,
            total_claims=1,
            supported_claims=1,
            contradicted_claims=0,
            not_enough_info_claims=0,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            supported_claim_rate=1.0,
            verification_coverage=1.0,
        ),
        resource_metrics=dummy_resource,
    )
    q2 = QuestionEvaluationResult(
        question_id="D1-Q2",
        domain="Blockchain",
        document_filename="bct2marks.pdf",
        question_type="direct_factual",
        expected_answerability="answerable",
        retrieval_metrics=RetrievalMetrics(is_evaluable=True, recall_at_5=0.5, mrr_at_5=0.5),
        generation_metrics=GenerationMetrics(
            lexical_required_fact_coverage=0.5,
            lexical_required_fact_coverage_binary=0.0,
            facts_covered_count=0,
            total_facts_count=1,
            answerability_handling_correct=True,
            is_abstention=False,
            is_correct_abstention=None,
            is_unsupported_answer=None,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=0.5,
            question_level_citation_grounding_recall=0.5,
        ),
        verification_metrics=VerificationMetrics(
            verification_executed=True,
            total_claims=9,
            supported_claims=1,
            contradicted_claims=0,
            not_enough_info_claims=8,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            supported_claim_rate=round(1.0 / 9.0, 4),
            verification_coverage=round(1.0 / 9.0, 4),
        ),
        resource_metrics=dummy_resource,
    )

    # Domain 2 (English)
    q3 = QuestionEvaluationResult(
        question_id="D2-Q3",
        domain="English",
        document_filename="keerthiEnglishclass.pdf",
        question_type="direct_factual",
        expected_answerability="answerable",
        retrieval_metrics=RetrievalMetrics(is_evaluable=True, recall_at_5=0.25, mrr_at_5=0.25),
        generation_metrics=GenerationMetrics(
            lexical_required_fact_coverage=0.75,
            lexical_required_fact_coverage_binary=1.0,
            facts_covered_count=1,
            total_facts_count=1,
            answerability_handling_correct=True,
            is_abstention=False,
            is_correct_abstention=None,
            is_unsupported_answer=None,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=0.75,
            question_level_citation_grounding_recall=0.75,
        ),
        verification_metrics=VerificationMetrics(
            verification_executed=True,
            total_claims=4,
            supported_claims=3,
            contradicted_claims=0,
            not_enough_info_claims=1,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            supported_claim_rate=0.75,
            verification_coverage=0.75,
        ),
        resource_metrics=dummy_resource,
    )

    # Domain 3 (LLM) - unanswerable with 0 claims
    q4 = QuestionEvaluationResult(
        question_id="D3-Q4",
        domain="LLM",
        document_filename="llm book.pdf",
        question_type="direct_factual",
        expected_answerability="unsupported_by_document",
        retrieval_metrics=RetrievalMetrics(is_evaluable=False),
        generation_metrics=GenerationMetrics(
            lexical_required_fact_coverage=None,
            lexical_required_fact_coverage_binary=None,
            facts_covered_count=0,
            total_facts_count=0,
            answerability_handling_correct=True,
            is_abstention=True,
            is_correct_abstention=True,
            is_unsupported_answer=False,
            has_negation_inversion=False,
            question_level_citation_grounding_precision=None,
            question_level_citation_grounding_recall=None,
        ),
        verification_metrics=VerificationMetrics(
            verification_executed=True,
            total_claims=0,
            supported_claims=0,
            contradicted_claims=0,
            not_enough_info_claims=0,
            conflicting_evidence_claims=0,
            unverifiable_claims=0,
            token_budget_exceeded_claims=0,
            verification_error_claims=0,
            supported_claim_rate=None,
            verification_coverage=None,
        ),
        resource_metrics=dummy_resource,
    )

    summary = aggregate_benchmark_metrics([q1, q2, q3, q4])

    # Check Domain 1 pooled ratio: (1 + 1) / (1 + 9) = 2/10 = 0.2000
    d1_supp = summary["domain_breakdown"]["Blockchain"]["verification"]["supported_claim_rate"]
    assert d1_supp == pytest.approx(0.2000, rel=1e-3)

    # Check Domain 2 pooled ratio: 3/4 = 0.7500
    d2_supp = summary["domain_breakdown"]["English"]["verification"]["supported_claim_rate"]
    assert d2_supp == pytest.approx(0.7500, rel=1e-3)

    # Check Domain 3 ratio is None (0 claims)
    d3_supp = summary["domain_breakdown"]["LLM"]["verification"]["supported_claim_rate"]
    assert d3_supp is None

    # Check DomainMacro Supported Claim Rate: (0.2000 + 0.7500) / 2 = 0.4750
    macro_supp = summary["unweighted_macro_averages"]["verification"]["supported_claim_rate"]
    assert macro_supp == pytest.approx(0.4750, rel=1e-3)

    # Check Domain 1 MRR: (1.0 + 0.5) / 2 = 0.7500
    d1_mrr = summary["domain_breakdown"]["Blockchain"]["retrieval"]["mrr_at_5"]
    assert d1_mrr == pytest.approx(0.7500, rel=1e-3)

    # Check Domain 2 MRR: 0.2500
    d2_mrr = summary["domain_breakdown"]["English"]["retrieval"]["mrr_at_5"]
    assert d2_mrr == pytest.approx(0.2500, rel=1e-3)

    # Check DomainMacro MRR: (0.7500 + 0.2500) / 2 = 0.5000
    macro_mrr = summary["unweighted_macro_averages"]["retrieval"]["mrr_at_5"]
    assert macro_mrr == pytest.approx(0.5000, rel=1e-3)


def test_generate_master_report(tmp_path: Path) -> None:
    """Test synthesis of multi-configuration master report and summary JSON."""
    from src.evaluation.master_report import generate_master_report

    meta = collect_system_metadata()
    meta["is_dry_run"] = True
    master_summary = {
        cfg.value: {
            "total_questions": 49,
            "successful_questions": 49,
            "failed_questions": 0,
            "micro_averages": {
                "retrieval": {"recall_at_5": 0.85},
                "generation": {"lexical_required_fact_coverage": 0.90},
                "verification": {"verification_coverage": 0.92},
                "resources": {},
            },
            "question_macro_averages": {
                "retrieval": {"mrr_at_5": 0.80},
                "generation": {},
                "verification": {},
            },
            "unweighted_macro_averages": {
                "retrieval": {"recall_at_5": 0.83, "mrr_at_5": 0.78},
                "generation": {"lexical_required_fact_coverage": 0.88},
                "verification": {},
            },
        }
        for cfg in BenchmarkConfiguration
    }

    md, top_summary = generate_master_report(
        base_run_id="test_run_master",
        master_summary=master_summary,
        metadata=meta,
        run_base_dir=tmp_path,
    )

    assert "AEG-RAG Phase 7B.6B.2" in md
    assert (tmp_path / "report.md").is_file()
    assert (tmp_path / "top_level_experiment_summary.json").is_file()
    assert top_summary["run_id"] == "test_run_master"
    assert len(top_summary["completion_status"]) == 7


# -----------------------------------------------------------------------------
# 15. Generation Outcome Propagation & Eligibility Regression Tests (Step 2)
# -----------------------------------------------------------------------------


def test_fatal_generation_error_skips_verification_preserves_retrieval_and_fails_answerability(
    mock_engine: BenchmarkExecutionEngine,
) -> None:
    """Fatal generation errors must set status='error', skip NLI, fail answerability, and preserve retrieval."""
    mock_routed = MagicMock(spec=RoutedRetrievalResult)
    mock_routed.results = [{"chunk_id": "c1", "page_number": 1, "document_id": "bct2marks.pdf"}]
    mock_routed.retrieval_latency_ms = 3.0
    mock_routed.rerank_latency_ms = 0.0
    mock_routed.model_load_latency_ms = 0.0
    mock_engine.router.route_and_retrieve.return_value = mock_routed

    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="Explain Mempool?",
        answer="An unexpected error occurred during generation: timed out",
        sources=[SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "mempool text")],
        retrieval_strategy="hybrid",
        retrieval_latency_ms=3.0,
        generation_latency_ms=60002.0,
        model_load_latency_ms=0.0,
        total_latency_ms=60005.0,
        prompt_tokens=None,
        completion_tokens=None,
        model_name="qwen3:4b",
        has_insufficient_evidence=False,
        done_reason=None,
        is_truncated=False,
        warning_or_error="Generation error: Request to Ollama timed out after 60.0s: timed out",
        outcome=GenerationOutcome.ERROR,
        fatal_error="Generation error: Request to Ollama timed out after 60.0s: timed out",
    )

    q = {
        "question_id": "EXP-06",
        "question": "Explain Mempool?",
        "document_filename": "bct2marks.pdf",
        "expected_answerability": "answerable",
        "supporting_chunk_ids": ["c1"],
        "supporting_pages": [1],
        "required_facts": ["Mempool stores unconfirmed transactions before block inclusion."],
    }

    res = mock_engine.evaluate_question(q, BenchmarkConfiguration.FULL_AEG_RAG)

    assert res.status == "error"
    assert res.error_message is not None and "timed out" in res.error_message
    assert res.generation_outcome == GenerationOutcome.ERROR.value
    mock_engine.verifier_pipeline.verify.assert_not_called()
    assert res.verification_metrics.verification_executed is False
    # Retrieval metrics survive downstream generation timeout
    assert res.retrieval_metrics.is_evaluable is True
    assert res.retrieval_metrics.recall_at_5 == 1.0
    assert res.retrieval_metrics.mrr_at_5 == 1.0
    # Error text cannot count as correct answerability or earn fact/citation credit
    assert res.generation_metrics.answerability_handling_correct is False
    assert res.generation_metrics.is_abstention is False
    assert res.generation_metrics.is_generation_eligible is False
    assert res.generation_metrics.lexical_required_fact_coverage is None
    assert res.generation_metrics.lexical_required_fact_coverage_binary is None
    assert res.generation_metrics.question_level_citation_grounding_precision is None
    assert res.generation_metrics.question_level_citation_grounding_recall is None
    assert res.generation_metrics.total_citations_count == 0
    assert res.generation_metrics.total_facts_count == 0


def test_reasoning_only_and_empty_outputs_excluded_from_scoring_and_verification(
    mock_engine: BenchmarkExecutionEngine,
) -> None:
    """Reasoning-only and empty outputs fail answerability, skip verification, and get no lexical credit."""
    mock_routed = MagicMock(spec=RoutedRetrievalResult)
    mock_routed.results = [{"chunk_id": "c1", "page_number": 1, "document_id": "bct2marks.pdf"}]
    mock_routed.retrieval_latency_ms = 2.0
    mock_routed.rerank_latency_ms = 0.0
    mock_routed.model_load_latency_ms = 0.0
    mock_engine.router.route_and_retrieve.return_value = mock_routed

    # Reasoning-only output containing target fact terms, [S1], and refusal phrase inside CoT
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="What is nonce?",
        answer=(
            "[Truncated Deliberation: reached token limit]\n\n"
            "Let me analyze evidence [S1]: A nonce is a number changed during Proof of Work [S1]. "
            "The provided evidence does not contain sufficient information"
        ),
        sources=[SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "nonce text")],
        retrieval_strategy="hybrid",
        retrieval_latency_ms=2.0,
        generation_latency_ms=45000.0,
        model_load_latency_ms=0.0,
        total_latency_ms=45002.0,
        prompt_tokens=500,
        completion_tokens=1024,
        model_name="qwen3:4b",
        done_reason="length",
        is_truncated=True,
        nonfatal_warning="Generation truncated during internal reasoning.",
        outcome=GenerationOutcome.REASONING_ONLY,
    )

    q_unans = {
        "question_id": "EXP-UNANS",
        "question": "Unrelated question?",
        "document_filename": "bct2marks.pdf",
        "expected_answerability": "unsupported_by_document",
        "supporting_chunk_ids": [],
        "supporting_pages": [],
        "required_facts": [],
    }
    res_reason = mock_engine.evaluate_question(q_unans, BenchmarkConfiguration.FULL_AEG_RAG)

    assert res_reason.status == "success"
    assert res_reason.generation_outcome == GenerationOutcome.REASONING_ONLY.value
    assert res_reason.resource_metrics.is_truncated is True
    assert res_reason.resource_metrics.done_reason == "length"
    mock_engine.verifier_pipeline.verify.assert_not_called()
    assert res_reason.generation_metrics.answerability_handling_correct is False
    assert res_reason.generation_metrics.is_abstention is False
    assert res_reason.generation_metrics.is_correct_abstention is False
    assert res_reason.generation_metrics.is_generation_eligible is False
    assert res_reason.generation_metrics.total_citations_count == 0
    assert res_reason.generation_metrics.lexical_required_fact_coverage is None

    # Empty final output on an unanswerable question must also NOT count as abstention
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="Unrelated question?",
        answer="",
        sources=[],
        retrieval_strategy="hybrid",
        retrieval_latency_ms=2.0,
        generation_latency_ms=500.0,
        model_load_latency_ms=0.0,
        total_latency_ms=502.0,
        prompt_tokens=200,
        completion_tokens=0,
        model_name="qwen3:4b",
        done_reason="stop",
        is_truncated=False,
        nonfatal_warning="Generation produced empty final output.",
        outcome=GenerationOutcome.EMPTY_FINAL,
    )
    res_empty = mock_engine.evaluate_question(q_unans, BenchmarkConfiguration.FULL_AEG_RAG)

    mock_engine.verifier_pipeline.verify.assert_not_called()
    assert res_empty.generation_outcome == GenerationOutcome.EMPTY_FINAL.value
    assert res_empty.generation_metrics.answerability_handling_correct is False
    assert res_empty.generation_metrics.is_abstention is False
    assert res_empty.generation_metrics.is_correct_abstention is False
    assert res_empty.generation_metrics.is_generation_eligible is False


def test_partial_direct_answer_truncation_propagation_and_legitimate_abstention(
    mock_engine: BenchmarkExecutionEngine,
) -> None:
    """Partial finals stay distinct, set is_truncated=True, and verify; abstentions stay eligible."""
    mock_routed = MagicMock(spec=RoutedRetrievalResult)
    mock_routed.results = [{"chunk_id": "c1", "page_number": 1, "document_id": "bct2marks.pdf"}]
    mock_routed.retrieval_latency_ms = 2.0
    mock_routed.rerank_latency_ms = 0.0
    mock_routed.model_load_latency_ms = 0.0
    mock_engine.router.route_and_retrieve.return_value = mock_routed
    mock_engine.verifier_pipeline.verify.return_value = MagicMock(claims=[], counts={})

    # 1. Partial direct answer truncated without think tags -> eligible, truncated=True, verified
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="What is PoW?",
        answer="[Truncated Answer: Response cut off at token limit]\n\nProof of Work uses a nonce [S1].",
        sources=[SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "nonce pow")],
        retrieval_strategy="hybrid",
        retrieval_latency_ms=2.0,
        generation_latency_ms=10000.0,
        model_load_latency_ms=0.0,
        total_latency_ms=10002.0,
        prompt_tokens=150,
        completion_tokens=1024,
        model_name="qwen3:4b",
        done_reason="length",
        is_truncated=True,
        nonfatal_warning="Generation truncated before natural completion.",
        outcome=GenerationOutcome.PARTIAL_FINAL,
    )
    q_ans = {
        "question_id": "EXP-01",
        "question": "What is PoW?",
        "document_filename": "bct2marks.pdf",
        "expected_answerability": "answerable",
        "supporting_chunk_ids": ["c1"],
        "supporting_pages": [1],
        "required_facts": ["Proof of Work uses a nonce."],
    }
    res_partial = mock_engine.evaluate_question(q_ans, BenchmarkConfiguration.FULL_AEG_RAG)
    assert res_partial.status == "success"
    assert res_partial.generation_outcome == GenerationOutcome.PARTIAL_FINAL.value
    assert res_partial.resource_metrics.is_truncated is True
    assert res_partial.resource_metrics.done_reason == "length"
    assert res_partial.generation_metrics.is_generation_eligible is True
    assert res_partial.generation_metrics.facts_covered_count == 1
    mock_engine.verifier_pipeline.verify.assert_called_once()

    # 2. Legitimate abstention stays eligible and counts as correct abstention
    mock_engine.verifier_pipeline.verify.reset_mock()
    mock_engine.generator.generate_response.return_value = GroundedGenerationResult(
        query="Out of scope?",
        answer="The provided evidence does not contain sufficient information to answer this question.",
        sources=[],
        retrieval_strategy="hybrid",
        retrieval_latency_ms=2.0,
        generation_latency_ms=2000.0,
        model_load_latency_ms=0.0,
        total_latency_ms=2002.0,
        prompt_tokens=150,
        completion_tokens=30,
        model_name="qwen3:4b",
        has_insufficient_evidence=True,
        done_reason="stop",
        is_truncated=False,
        outcome=GenerationOutcome.SUCCESS,
    )
    q_oos = {
        "question_id": "EXP-OOS",
        "question": "Out of scope?",
        "document_filename": "bct2marks.pdf",
        "expected_answerability": "out_of_scope_unanswerable",
        "supporting_chunk_ids": [],
        "supporting_pages": [],
        "required_facts": [],
    }
    res_abs = mock_engine.evaluate_question(q_oos, BenchmarkConfiguration.FULL_AEG_RAG)
    assert res_abs.generation_outcome == GenerationOutcome.SUCCESS.value
    assert res_abs.generation_metrics.is_abstention is True
    assert res_abs.generation_metrics.answerability_handling_correct is True
    assert res_abs.generation_metrics.is_correct_abstention is True
    assert res_abs.generation_metrics.is_generation_eligible is True


def test_outcome_summary_diagnostics_and_conditional_denominators() -> None:
    """Verify mutually exclusive outcome counts, backend done_reason truncation, and conditional denominators."""
    def _res(
        qid: str,
        outcome: GenerationOutcome,
        *,
        ans_ok: bool,
        expected_ans: str = "answerable",
        fact_cov: float | None = 1.0,
        facts_cov: int = 1,
        facts_tot: int = 1,
        cites_valid: int = 1,
        cites_tot: int = 1,
        is_abs: bool = False,
        is_cor_abs: bool | None = None,
        done_reason: str | None = "stop",
        is_trunc: bool = False,
        c_tok: int | None = 50,
        status: str = "success",
    ) -> QuestionEvaluationResult:
        eligible = outcome in {GenerationOutcome.SUCCESS, GenerationOutcome.PARTIAL_FINAL}
        bin_cov = (
            (1.0 if facts_cov == facts_tot else 0.0)
            if (eligible and facts_tot > 0)
            else None
        )
        unsupp_ans = (
            False
            if (not eligible and expected_ans != "answerable")
            else (None if expected_ans == "answerable" else not is_abs)
        )
        cite_prec = (cites_valid / cites_tot) if (eligible and cites_tot > 0) else None
        return QuestionEvaluationResult(
            question_id=qid,
            domain="Blockchain",
            document_filename="bct2marks.pdf",
            question_type="direct_factual",
            expected_answerability=expected_ans,
            retrieval_metrics=RetrievalMetrics(is_evaluable=(expected_ans == "answerable"), recall_at_5=1.0),
            generation_metrics=GenerationMetrics(
                lexical_required_fact_coverage=fact_cov if eligible else None,
                lexical_required_fact_coverage_binary=bin_cov,
                facts_covered_count=facts_cov if eligible else 0,
                total_facts_count=facts_tot if eligible else 0,
                answerability_handling_correct=ans_ok,
                is_abstention=is_abs if eligible else False,
                is_correct_abstention=is_cor_abs,
                is_unsupported_answer=unsupp_ans,
                has_negation_inversion=False,
                question_level_citation_grounding_precision=cite_prec,
                question_level_citation_grounding_recall=1.0 if eligible else None,
                valid_citations_count=cites_valid if eligible else 0,
                total_citations_count=cites_tot if eligible else 0,
                target_chunks_cited_count=1 if eligible else 0,
                target_chunks_count=1 if eligible else 0,
                generation_outcome=outcome.value,
                is_generation_eligible=eligible,
                excluded_from_text_scoring=not eligible,
            ),
            verification_metrics=VerificationMetrics(
                verification_executed=False,
                total_claims=0,
                supported_claims=0,
                contradicted_claims=0,
                not_enough_info_claims=0,
                conflicting_evidence_claims=0,
                unverifiable_claims=0,
                token_budget_exceeded_claims=0,
                verification_error_claims=0,
            ),
            resource_metrics=ResourceMetrics(
                end_to_end_latency_ms=10.0,
                retrieval_latency_ms=2.0,
                rerank_latency_ms=0.0,
                generation_latency_ms=8.0,
                verification_latency_ms=0.0,
                model_load_latency_ms=0.0,
                initial_rss_mb=100.0,
                final_rss_mb=100.0,
                peak_rss_mb=100.0,
                rss_delta_mb=0.0,
                available_memory_mb=2000.0,
                completion_tokens=c_tok,
                is_truncated=is_trunc,
                done_reason=done_reason,
            ),
            status=status,
            generation_outcome=outcome.value,
        )

    batch = [
        _res("Q1", GenerationOutcome.SUCCESS, ans_ok=True),
        # Proves completion_tokens=1024 with done_reason="stop" does NOT count as token_limit_termination
        _res("Q2", GenerationOutcome.SUCCESS, ans_ok=True, done_reason="stop", is_trunc=False, c_tok=1024),
        # Proves completion_tokens=None with done_reason="stop" stays usable SUCCESS
        _res("Q3", GenerationOutcome.SUCCESS, ans_ok=True, done_reason="stop", c_tok=None),
        # Legitimate abstention on unanswerable
        _res(
            "Q4",
            GenerationOutcome.SUCCESS,
            ans_ok=True,
            expected_ans="unsupported_by_document",
            fact_cov=None,
            facts_cov=0,
            facts_tot=0,
            cites_valid=0,
            cites_tot=0,
            is_abs=True,
            is_cor_abs=True,
        ),
        # Partial final truncated at done_reason="length"
        _res(
            "Q5",
            GenerationOutcome.PARTIAL_FINAL,
            ans_ok=True,
            fact_cov=0.5,
            facts_cov=0,
            facts_tot=1,
            done_reason="length",
            is_trunc=True,
            c_tok=1024,
        ),
        # Reasoning-only truncated at done_reason="length"
        _res("Q6", GenerationOutcome.REASONING_ONLY, ans_ok=False, done_reason="length", is_trunc=True, c_tok=1024),
        # Empty final on unanswerable
        _res(
            "Q7",
            GenerationOutcome.EMPTY_FINAL,
            ans_ok=False,
            expected_ans="unsupported_by_document",
            is_cor_abs=False,
            done_reason="stop",
            c_tok=0,
        ),
        # Fatal generation error
        _res("Q8", GenerationOutcome.ERROR, ans_ok=False, done_reason=None, c_tok=None, status="error"),
    ]

    summary = aggregate_benchmark_metrics(batch)
    out = summary["generation_outcomes"]

    assert out["attempted_count"] == 8
    assert out["usable_final_count"] == 4
    assert out["partial_final_count"] == 1
    assert out["reasoning_only_count"] == 1
    assert out["empty_final_count"] == 1
    assert out["uncertain_count"] == 0
    assert out["generation_error_count"] == 1
    assert (
        out["usable_final_count"]
        + out["partial_final_count"]
        + out["reasoning_only_count"]
        + out["empty_final_count"]
        + out["uncertain_count"]
        + out["generation_error_count"]
        == out["attempted_count"]
    )
    # Q5 and Q6 had done_reason='length'; Q2 had completion_tokens=1024 with done_reason='stop' -> count == 2
    assert out["token_limit_termination_count"] == 2

    micro_gen = summary["micro_averages"]["generation"]
    # End-to-end answerability: 5 correct out of 8 attempted = 0.6250
    assert micro_gen["end_to_end_answerability_denominator"] == 8
    assert micro_gen["answerability_handling_accuracy"] == pytest.approx(5 / 8, rel=1e-3)
    # Excluded Q6, Q7, Q8 from lexical/citation scoring
    assert micro_gen["eligible_text_scoring_questions"] == 5
    assert micro_gen["excluded_text_scoring_questions"] == 3
    # Lexical fact coverage pooled strictly over Q1(1/1), Q2(1/1), Q3(1/1), Q5(0.5/1) = 3.5 / 4 = 0.875
    assert micro_gen["lexical_required_fact_coverage"] == pytest.approx(0.875, rel=1e-3)

    cond_usable = summary["conditional_usable_metrics"]["micro"]["usable_final_only"]
    assert cond_usable["denominator"] == 4
    assert cond_usable["excluded_count"] == 4
    assert cond_usable["answerability_handling_accuracy"] == 1.0
    assert cond_usable["lexical_required_fact_coverage"] == 1.0
    assert cond_usable["unanswerable_denominator"] == 1
    assert cond_usable["unanswerable_excluded_count"] == 1
    assert cond_usable["correct_abstention_rate"] == 1.0

    # Markdown report includes Generation Outcome Diagnostics section
    spec = get_configuration_spec(BenchmarkConfiguration.FULL_AEG_RAG)
    meta = collect_system_metadata()
    md = generate_markdown_report(spec, summary, meta)
    assert "Generation Outcome Diagnostics & Eligibility" in md
    assert "Token-Limit Terminations (`done_reason='length'`)" in md


def test_stage2_exception_preserves_retrieval_metrics_and_fails_safely(
    mock_engine: BenchmarkExecutionEngine,
) -> None:
    """If Stage 2 generator raises an exception after retrieval succeeds, Stage 1 retrieval metrics survive."""
    mock_engine.retriever.retrieve.return_value = [
        {"chunk_id": "c_target", "page_number": 4, "document_id": "bct2marks.pdf"}
    ]
    mock_engine.generator.generate_response.side_effect = RuntimeError("Unexpected client pipe failure")

    q = {
        "question_id": "EXP-PIPE-ERR",
        "question": "Explain PoW?",
        "document_filename": "bct2marks.pdf",
        "expected_answerability": "answerable",
        "supporting_chunk_ids": ["c_target"],
        "supporting_pages": [4],
        "required_facts": ["PoW uses mining."],
    }

    res = mock_engine.evaluate_question(q, BenchmarkConfiguration.HYBRID_RAG)
    assert res.status == "error"
    assert "Unexpected client pipe failure" in str(res.error_message)
    assert res.generation_outcome == GenerationOutcome.ERROR.value
    assert res.retrieval_metrics.is_evaluable is True
    assert res.retrieval_metrics.recall_at_5 == 1.0
    assert res.retrieval_metrics.mrr_at_5 == 1.0
    assert res.generation_metrics.answerability_handling_correct is False
    assert res.generation_metrics.is_abstention is False
    assert res.generation_metrics.is_generation_eligible is False
    assert res.generation_metrics.total_facts_count == 0
    assert res.verification_metrics.verification_executed is False


# -----------------------------------------------------------------------------
# 16. Step 2B: Generation-Metric Eligibility & Legacy Compatibility Tests
# -----------------------------------------------------------------------------


def test_missing_outcome_with_empty_or_whitespace_never_usable() -> None:
    """Missing outcome with blank text (and even explicit SUCCESS on blank text) must resolve to EMPTY_FINAL."""
    for raw in ("", "   \n\t  ", "<think>reasoning</think>\n   "):
        for mode in ("strict", "allow_untyped_prose"):
            m = compute_generation_metrics(
                generated_answer=raw,
                required_facts=[],
                expected_answerability="unsupported_by_document",
                sources=[],
                supporting_chunk_ids=[],
                supporting_pages=[],
                generation_outcome=None,
                legacy_compatibility_mode=mode,
            )
            assert m.generation_outcome == GenerationOutcome.EMPTY_FINAL.value
            assert m.eligibility_status == "ineligible"
            assert m.is_generation_eligible is False
            assert m.excluded_from_text_scoring is True
            assert m.answerability_handling_correct is False
            assert m.is_abstention is False
            assert m.is_correct_abstention is False

    # Even if an upstream caller passes SUCCESS with blank text, empty text cannot qualify as usable
    m_forced = compute_generation_metrics(
        generated_answer="   ",
        required_facts=["Nonce definition."],
        expected_answerability="answerable",
        sources=[],
        supporting_chunk_ids=["c1"],
        supporting_pages=[1],
        generation_outcome=GenerationOutcome.SUCCESS,
    )
    assert m_forced.generation_outcome == GenerationOutcome.EMPTY_FINAL.value
    assert m_forced.is_generation_eligible is False
    assert m_forced.answerability_handling_correct is False


def test_missing_outcome_with_recognized_legacy_failures_and_wrappers() -> None:
    """Recognized legacy error prefixes and wrappers must stay ineligible under both strict and compat modes."""
    s1 = SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "nonce definition")
    legacy_errors = [
        "An unexpected error occurred during generation: timed out",
        "Error generating answer: Connection refused to 11434",
    ]
    for err_text in legacy_errors:
        for mode in ("strict", "allow_untyped_prose"):
            m = compute_generation_metrics(
                generated_answer=err_text,
                required_facts=["A nonce is used for mining."],
                expected_answerability="answerable",
                sources=[s1],
                supporting_chunk_ids=["c1"],
                supporting_pages=[1],
                generation_outcome=None,
                legacy_compatibility_mode=mode,
            )
            assert m.generation_outcome == GenerationOutcome.ERROR.value
            assert m.eligibility_status == "ineligible"
            assert m.is_generation_eligible is False
            assert m.answerability_handling_correct is False
            assert m.lexical_required_fact_coverage is None
            assert m.total_facts_count == 0
            assert m.total_citations_count == 0

    m_delib = compute_generation_metrics(
        generated_answer="[Truncated Deliberation: limit]\n\nLet's analyze nonce [S1].",
        required_facts=["nonce"],
        expected_answerability="answerable",
        sources=[s1],
        supporting_chunk_ids=["c1"],
        supporting_pages=[1],
        generation_outcome=None,
    )
    assert m_delib.generation_outcome == GenerationOutcome.REASONING_ONLY.value
    assert m_delib.eligibility_status == "ineligible"
    assert m_delib.is_generation_eligible is False
    assert m_delib.lexical_required_fact_coverage is None
    assert m_delib.total_citations_count == 0


def test_missing_outcome_ordinary_factual_prose_strict_vs_compat() -> None:
    """Missing outcome must expose unknown_eligibility by default and never promote old records to success."""
    s1 = SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "nonce definition")
    prose = "A nonce is a variable number changed during Proof of Work mining [S1]."
    facts = ["A nonce is a variable number changed during Proof of Work."]

    # Default strict mode refuses to invent SUCCESS
    strict_m = compute_generation_metrics(
        generated_answer=prose,
        required_facts=facts,
        expected_answerability="answerable",
        sources=[s1],
        supporting_chunk_ids=["c1"],
        supporting_pages=[1],
    )
    assert strict_m.generation_outcome == GenerationOutcome.UNKNOWN.value
    assert strict_m.eligibility_status == "unknown_eligibility"
    assert strict_m.is_generation_eligible is False
    assert strict_m.excluded_from_text_scoring is True
    assert strict_m.answerability_handling_correct is False
    assert strict_m.lexical_required_fact_coverage is None
    assert strict_m.total_citations_count == 0

    # Explicit opt-in compatibility scores text while keeping generation_outcome='unknown' (NOT 'success')
    compat_m = compute_generation_metrics(
        generated_answer=prose,
        required_facts=facts,
        expected_answerability="answerable",
        sources=[s1],
        supporting_chunk_ids=["c1"],
        supporting_pages=[1],
        legacy_compatibility_mode="allow_untyped_prose",
    )
    assert compat_m.generation_outcome == GenerationOutcome.UNKNOWN.value
    assert compat_m.eligibility_status == "legacy_compat_eligible"
    assert compat_m.is_generation_eligible is True
    assert compat_m.excluded_from_text_scoring is False
    assert compat_m.answerability_handling_correct is True
    assert compat_m.lexical_required_fact_coverage is not None and compat_m.lexical_required_fact_coverage > 0.6
    assert compat_m.valid_citations_count == 1


def test_legitimate_answer_discussing_timeout_errors_not_misclassified() -> None:
    """Prose containing words like 'timeout', 'error', and 'reasoning' must stay eligible when not a failure."""
    s1 = SourceReference("[S1]", "c1", "network.pdf", 2, "RPC timeout error handling")
    ans = (
        "Timeout errors happen when an RPC node fails to reply before the deadline, "
        "which requires careful error recovery and timeout reasoning [S1]."
    )
    facts = ["Timeout errors occur when an RPC node misses the deadline."]

    explicit_m = compute_generation_metrics(
        generated_answer=ans,
        required_facts=facts,
        expected_answerability="answerable",
        sources=[s1],
        supporting_chunk_ids=["c1"],
        supporting_pages=[2],
        generation_outcome=GenerationOutcome.SUCCESS,
    )
    assert explicit_m.generation_outcome == GenerationOutcome.SUCCESS.value
    assert explicit_m.eligibility_status == "eligible"
    assert explicit_m.is_generation_eligible is True
    assert explicit_m.answerability_handling_correct is True
    assert explicit_m.valid_citations_count == 1
    assert explicit_m.lexical_required_fact_coverage is not None and explicit_m.lexical_required_fact_coverage > 0.6

    compat_m = compute_generation_metrics(
        generated_answer=ans,
        required_facts=facts,
        expected_answerability="answerable",
        sources=[s1],
        supporting_chunk_ids=["c1"],
        supporting_pages=[2],
        legacy_compatibility_mode="allow_untyped_prose",
    )
    assert compat_m.generation_outcome == GenerationOutcome.UNKNOWN.value
    assert compat_m.eligibility_status == "legacy_compat_eligible"
    assert compat_m.is_generation_eligible is True
    assert compat_m.valid_citations_count == 1


def test_explicit_successful_abstention_failed_generation_and_partial_final_metrics() -> None:
    """Verify explicit SUCCESS abstention, explicit ERROR failure, and PARTIAL_FINAL banner-stripped scoring."""
    s1 = SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "consensus nonce")

    abs_m = compute_generation_metrics(
        generated_answer="The provided evidence does not contain sufficient information to answer this question.",
        required_facts=[],
        expected_answerability="temporal_unanswerable",
        sources=[],
        supporting_chunk_ids=[],
        supporting_pages=[],
        has_insufficient_evidence=True,
        generation_outcome=GenerationOutcome.SUCCESS,
    )
    assert abs_m.generation_outcome == GenerationOutcome.SUCCESS.value
    assert abs_m.eligibility_status == "eligible"
    assert abs_m.is_generation_eligible is True
    assert abs_m.is_abstention is True
    assert abs_m.answerability_handling_correct is True
    assert abs_m.is_correct_abstention is True

    err_m = compute_generation_metrics(
        generated_answer="Consensus uses nonce [S1].",
        required_facts=["Consensus uses nonce."],
        expected_answerability="answerable",
        sources=[s1],
        supporting_chunk_ids=["c1"],
        supporting_pages=[1],
        generation_outcome=GenerationOutcome.ERROR,
    )
    assert err_m.generation_outcome == GenerationOutcome.ERROR.value
    assert err_m.eligibility_status == "ineligible"
    assert err_m.is_generation_eligible is False
    assert err_m.answerability_handling_correct is False
    assert err_m.lexical_required_fact_coverage is None
    assert err_m.total_citations_count == 0

    partial_m = compute_generation_metrics(
        generated_answer="[Truncated Answer: Response cut off at token limit]\n\nConsensus uses a nonce [S1]. Extra",
        required_facts=["Consensus uses a nonce."],
        expected_answerability="answerable",
        sources=[s1],
        supporting_chunk_ids=["c1"],
        supporting_pages=[1],
        generation_outcome=GenerationOutcome.PARTIAL_FINAL,
    )
    assert partial_m.generation_outcome == GenerationOutcome.PARTIAL_FINAL.value
    assert partial_m.eligibility_status == "eligible"
    assert partial_m.is_generation_eligible is True
    assert partial_m.answerability_handling_correct is True
    assert partial_m.facts_covered_count == 1
    assert partial_m.valid_citations_count == 1


def test_master_report_new_schema_and_explicit_legacy_schema_handling(tmp_path: Path) -> None:
    """master_report must cleanly handle both explicit_v2 and legacy_inferred schemas without false success."""
    from src.evaluation.master_report import analyze_cold_vs_warm, generate_master_report

    def _write_cfg_jsonl(base: Path, cfg_name: str, rows: list[dict[str, object]]) -> None:
        cfg_dir = base / cfg_name
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "results.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
        )

    # 1. Explicit v2 schema run (including valid prose mentioning 'timed out' and 'truncated')
    new_dir = tmp_path / "new_run"
    new_rows = [
        {
            "question_id": "Q1",
            "status": "success",
            "error_message": None,
            "generation_outcome": "success",
            "generated_answer": "An RPC client timed out and truncated logs during retry [S1].",
            "generation": {"is_generation_eligible": True, "generation_outcome": "success"},
            "verification": {"total_claims": 1, "supported_claims": 1},
            "resource": {
                "end_to_end_latency_ms": 100.0,
                "retrieval_latency_ms": 5.0,
                "rerank_latency_ms": 0.0,
                "generation_latency_ms": 90.0,
                "verification_latency_ms": 5.0,
                "peak_rss_mb": 200.0,
                "available_memory_mb": 3000.0,
                "is_truncated": False,
                "done_reason": "stop",
                "completion_tokens": 25,
            },
        },
        {
            "question_id": "Q2",
            "status": "success",
            "error_message": None,
            "generation_outcome": "partial_final",
            "generated_answer": "[Truncated Answer: limit]\n\nPartial factual answer [S1].",
            "generation": {"is_generation_eligible": True, "generation_outcome": "partial_final"},
            "verification": {"total_claims": 1, "supported_claims": 1},
            "resource": {
                "end_to_end_latency_ms": 200.0,
                "retrieval_latency_ms": 5.0,
                "rerank_latency_ms": 0.0,
                "generation_latency_ms": 190.0,
                "verification_latency_ms": 5.0,
                "peak_rss_mb": 200.0,
                "available_memory_mb": 3000.0,
                "is_truncated": True,
                "done_reason": "length",
                "completion_tokens": 1024,
            },
        },
        {
            "question_id": "Q3",
            "status": "error",
            "error_message": "Generation error: timed out",
            "generation_outcome": "error",
            "generated_answer": "Error generating answer: timed out",
            "generation": {"is_generation_eligible": False, "generation_outcome": "error"},
            "verification": {"total_claims": 0},
            "resource": {
                "end_to_end_latency_ms": 60000.0,
                "retrieval_latency_ms": 5.0,
                "rerank_latency_ms": 0.0,
                "generation_latency_ms": 59995.0,
                "verification_latency_ms": 0.0,
                "peak_rss_mb": 200.0,
                "available_memory_mb": 3000.0,
                "is_truncated": False,
                "done_reason": None,
                "completion_tokens": None,
            },
        },
    ]
    for cfg in BenchmarkConfiguration:
        _write_cfg_jsonl(new_dir, cfg.value, new_rows)

    profile_new = analyze_cold_vs_warm(new_dir / BenchmarkConfiguration.FULL_AEG_RAG.value / "results.jsonl")
    assert profile_new["schema_mode"] == "explicit_v2"
    assert profile_new["generation_timeouts"] == ["Q3"]  # Q1 prose mentioning 'timed out' is NOT flagged
    assert profile_new["truncated_responses_count"] == 1  # Only Q2 (done_reason='length'), not Q1
    diag_new = profile_new["outcome_diagnostics"]
    assert diag_new["attempted_count"] == 3
    assert diag_new["usable_final_count"] == 1
    assert diag_new["partial_final_count"] == 1
    assert diag_new["generation_error_count"] == 1
    assert diag_new["eligible_text_scoring_count"] == 2
    assert diag_new["excluded_text_scoring_count"] == 1
    assert diag_new["token_limit_termination_count"] == 1

    meta_new = collect_system_metadata()
    meta_new["is_dry_run"] = True
    empty_new_master = {
        cfg.value: {
            "total_questions": 3,
            "micro_averages": {"retrieval": {}, "generation": {}, "verification": {}, "resources": {}},
            "question_macro_averages": {"retrieval": {}, "generation": {}, "verification": {}},
            "unweighted_macro_averages": {"retrieval": {}, "generation": {}, "verification": {}},
        }
        for cfg in BenchmarkConfiguration
    }
    md_new, top_new = generate_master_report(
        base_run_id="new_audit_check",
        master_summary=empty_new_master,
        metadata=meta_new,
        run_base_dir=new_dir,
    )
    c_new_full = top_new["completion_status"][BenchmarkConfiguration.FULL_AEG_RAG.value]
    assert c_new_full["schema_mode"] == "explicit_v2"
    assert c_new_full["outcome_diagnostics"]["usable_final_count"] == 1
    assert c_new_full["outcome_diagnostics"]["partial_final_count"] == 1
    assert c_new_full["outcome_diagnostics"]["generation_error_count"] == 1
    assert "Legacy Compatibility Accounting" not in md_new
    assert "`explicit_v2`" in md_new

    # 2. Legacy schema run (missing generation_outcome / done_reason)
    legacy_dir = tmp_path / "legacy_run"
    legacy_rows = [
        {
            "question_id": "L1",
            "status": "success",
            "error_message": None,
            "generated_answer": "Ordinary untyped factual answer [S1].",
            "verification": {"total_claims": 1, "supported_claims": 1},
            "resource": {
                "end_to_end_latency_ms": 100.0,
                "retrieval_latency_ms": 5.0,
                "rerank_latency_ms": 0.0,
                "generation_latency_ms": 95.0,
                "verification_latency_ms": 0.0,
                "peak_rss_mb": 200.0,
                "available_memory_mb": 3000.0,
                "is_truncated": False,
                "completion_tokens": 500,
            },
        },
        {
            "question_id": "L2",
            "status": "success",
            "error_message": None,
            "generated_answer": "An unexpected error occurred during generation: timed out",
            "verification": {"total_claims": 1, "not_enough_info_claims": 1},
            "resource": {
                "end_to_end_latency_ms": 60000.0,
                "retrieval_latency_ms": 5.0,
                "rerank_latency_ms": 0.0,
                "generation_latency_ms": 59995.0,
                "verification_latency_ms": 0.0,
                "peak_rss_mb": 200.0,
                "available_memory_mb": 3000.0,
                "is_truncated": False,
                "completion_tokens": None,
            },
        },
        {
            "question_id": "L3",
            "status": "success",
            "error_message": None,
            "generated_answer": "[Truncated Deliberation: limit]\n\nLet me analyze...",
            "verification": {"total_claims": 0},
            "resource": {
                "end_to_end_latency_ms": 40000.0,
                "retrieval_latency_ms": 5.0,
                "rerank_latency_ms": 0.0,
                "generation_latency_ms": 39995.0,
                "verification_latency_ms": 0.0,
                "peak_rss_mb": 200.0,
                "available_memory_mb": 3000.0,
                "is_truncated": False,
                "completion_tokens": 1024,
            },
        },
    ]
    for cfg in BenchmarkConfiguration:
        _write_cfg_jsonl(legacy_dir, cfg.value, legacy_rows)

    meta = collect_system_metadata()
    meta["is_dry_run"] = True
    empty_master = {
        cfg.value: {
            "total_questions": 3,
            "micro_averages": {"retrieval": {}, "generation": {}, "verification": {}, "resources": {}},
            "question_macro_averages": {"retrieval": {}, "generation": {}, "verification": {}},
            "unweighted_macro_averages": {"retrieval": {}, "generation": {}, "verification": {}},
        }
        for cfg in BenchmarkConfiguration
    }
    md_legacy, top_legacy = generate_master_report(
        base_run_id="legacy_audit_check",
        master_summary=empty_master,
        metadata=meta,
        run_base_dir=legacy_dir,
    )
    c_full = top_legacy["completion_status"][BenchmarkConfiguration.FULL_AEG_RAG.value]
    assert c_full["schema_mode"] == "legacy_inferred"
    # L1 untyped prose must stay unknown (usable_final_count == 0, NEVER promoted to verified success)
    assert c_full["outcome_diagnostics"]["usable_final_count"] == 0
    assert c_full["outcome_diagnostics"]["unknown_outcome_count"] == 1
    assert c_full["outcome_diagnostics"]["generation_error_count"] == 1
    assert c_full["outcome_diagnostics"]["reasoning_only_count"] == 1
    assert c_full["outcome_diagnostics"]["token_limit_termination_count"] == 1
    assert c_full["generation_timeouts"] == ["L2"]
    assert "Legacy Compatibility Accounting" in md_legacy


# -----------------------------------------------------------------------------
# 14. Step 3 Regression Tests: Residency Isolation, Lifecycle & Timing
# -----------------------------------------------------------------------------


class _StatefulFakeReranker:
    """Zero-download stateful reranker simulating real CrossEncoderReranker lifecycle."""

    model_name = "fake-reranker"

    def __init__(self, device: str = "cpu", load_delay_s: float = 0.0) -> None:
        self.device = device
        self.load_delay_s = load_delay_s
        self._model: object | None = None
        self.model_load_latency_ms: float = 0.0
        self.load_calls = 0
        self.unload_calls = 0
        self.rerank_calls = 0
        self.fail_unload = False
        self.fail_load = False

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model(self) -> object:
        if self._model is None:
            self.ensure_loaded()
        return self._model

    def ensure_loaded(self) -> float:
        import time as _t

        if self._model is not None:
            return 0.0
        self.load_calls += 1
        t0 = _t.perf_counter()
        if self.load_delay_s > 0:
            _t.sleep(self.load_delay_s)
        if self.fail_load:
            self.model_load_latency_ms = 0.0
            return 0.0
        self._model = object()
        self.model_load_latency_ms = (_t.perf_counter() - t0) * 1000.0
        return self.model_load_latency_ms

    def unload_model(self) -> None:
        self.unload_calls += 1
        if not self.fail_unload:
            self._model = None
            self.model_load_latency_ms = 0.0

    def rerank(self, query: str, candidates: list[dict], top_k: int | None = None) -> list[dict]:
        self.rerank_calls += 1
        if self._model is None:
            self.ensure_loaded()
        limit = top_k if top_k is not None else len(candidates)
        return list(candidates[:limit])


class _StatefulFakeNLIVerifier:
    """Zero-download stateful NLI verifier simulating real NLIVerifier lifecycle."""

    model_name = "fake-nli"

    def __init__(self, device_name: str = "cpu", load_delay_s: float = 0.0) -> None:
        self.device_name = device_name
        self.load_delay_s = load_delay_s
        self._model: object | None = None
        self.model_load_latency_ms: float = 0.0
        self.load_calls = 0
        self.unload_calls = 0
        self.verify_calls = 0
        self.fail_unload = False

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self) -> None:
        import time as _t

        if self._model is not None:
            return
        self.load_calls += 1
        t0 = _t.perf_counter()
        if self.load_delay_s > 0:
            _t.sleep(self.load_delay_s)
        self._model = object()
        self.model_load_latency_ms = (_t.perf_counter() - t0) * 1000.0

    def unload_model(self) -> None:
        self.unload_calls += 1
        if not self.fail_unload:
            self._model = None
            self.model_load_latency_ms = 0.0

    def verify_all(self, pairs: list[tuple]) -> list:
        from src.verification.models import ClaimVerificationResult, ClaimVerificationVerdict

        self.verify_calls += 1
        self.ensure_loaded()
        out = []
        for claim, alignment in pairs:
            out.append(
                ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    verdict=(
                        ClaimVerificationVerdict.SUPPORTED
                        if claim.is_verifiable
                        else ClaimVerificationVerdict.UNVERIFIABLE
                    ),
                    confidence=0.9 if claim.is_verifiable else 0.0,
                    alignment_status=alignment.status,
                    alignment_method=alignment.alignment_method,
                    reason="fake nli",
                    source_citations=claim.source_citations,
                    is_short_circuited=not claim.is_verifiable,
                )
            )
        return out


def _build_stateful_test_engine(
    rerank_delay_s: float = 0.0,
    nli_delay_s: float = 0.0,
    allow_reranker_cold_start: bool = False,
) -> tuple[BenchmarkExecutionEngine, _StatefulFakeReranker, _StatefulFakeNLIVerifier]:
    from src.retrieval.hybrid_retriever import HybridSearchResult

    retriever = MagicMock(spec=HybridRetriever)
    retriever.embedder = MagicMock(is_loaded=True, device="cpu")
    hybrid_hits = [
        HybridSearchResult(
            chunk_id="c1",
            score=0.05,
            text="A nonce is a one-time variable modified by miners.",
            metadata={"filename": "bct2marks.pdf", "page_number": 1},
            dense_rank=1,
            bm25_rank=1,
            dense_score=0.9,
            bm25_score=10.0,
        )
    ]
    retriever.retrieve.return_value = hybrid_hits
    retriever.retrieve_dense.return_value = hybrid_hits
    retriever.retrieve_sparse.return_value = hybrid_hits

    reranker = _StatefulFakeReranker(device="cpu", load_delay_s=rerank_delay_s)
    router = AdaptiveRetrievalRouter(
        hybrid_retriever=retriever,
        reranker=reranker,
    )
    router.allow_reranker_cold_start = allow_reranker_cold_start
    router_no_rerank = AdaptiveRetrievalRouter(
        hybrid_retriever=retriever,
        reranker=None,
    )
    router_no_rerank.allow_reranker_cold_start = allow_reranker_cold_start

    generator = MagicMock()
    generator.generate_response.return_value = GroundedGenerationResult(
        query="q",
        answer="A nonce is modified during mining [S1].",
        sources=[SourceReference("[S1]", "c1", "bct2marks.pdf", 1, "preview")],
        retrieval_strategy="hybrid",
        retrieval_latency_ms=1.0,
        generation_latency_ms=3.0,
        model_load_latency_ms=0.0,
        total_latency_ms=4.0,
        prompt_tokens=15,
        completion_tokens=10,
        model_name="mock-model",
        has_insufficient_evidence=False,
        outcome=GenerationOutcome.SUCCESS,
    )

    from src.verification.evidence_aligner import EvidenceAligner

    nli_verifier = _StatefulFakeNLIVerifier(device_name="cpu", load_delay_s=nli_delay_s)
    aligner_bundled = EvidenceAligner(tokenizer=FakeTokenizer(), enable_multi_entry_bundling=True)
    aligner_unbundled = EvidenceAligner(tokenizer=FakeTokenizer(), enable_multi_entry_bundling=False)
    verifier_pipe = ClaimVerificationPipeline(
        evidence_aligner=aligner_bundled,
        nli_verifier=nli_verifier,
    )
    verifier_pipe_no_bundle = ClaimVerificationPipeline(
        evidence_aligner=aligner_unbundled,
        nli_verifier=nli_verifier,
    )
    verifier_pipe_no_nli = ClaimVerificationPipeline(
        evidence_aligner=aligner_bundled,
        enable_nli=False,
    )
    engine = BenchmarkExecutionEngine(
        retriever=retriever,
        router=router,
        router_no_rerank=router_no_rerank,
        reranker=reranker,
        generator=generator,
        verifier_pipeline=verifier_pipe,
        verifier_pipeline_no_bundling=verifier_pipe_no_bundle,
        verifier_pipeline_no_nli=verifier_pipe_no_nli,
    )
    return engine, reranker, nli_verifier


def _complex_dataset() -> dict:
    return {
        "questions": [
            {
                "question_id": "EXP-01",
                "question": "How does Proof-of-Work mining adjust nonce_val with IndexFlatIP verification?",
                "document_filename": "bct2marks.pdf",
                "domain": "Blockchain",
                "expected_answerability": "answerable",
                "supporting_chunk_ids": ["c1"],
                "supporting_pages": [1],
                "required_facts": ["nonce"],
            },
            {
                "question_id": "EXP-02",
                "question": "How does block_hash consensus validate chunk_id proofs across DistributedNodes?",
                "document_filename": "bct2marks.pdf",
                "domain": "Blockchain",
                "expected_answerability": "answerable",
                "supporting_chunk_ids": ["c1"],
                "supporting_pages": [1],
                "required_facts": ["nonce"],
            },
        ]
    }


def test_step3_residency_no_leak_after_ablation_no_routing(tmp_path: Path) -> None:
    """C4 (ablation_no_routing) must never leak reranker or NLI residency into subsequent configs."""
    from src.evaluation.configurations import ResidencyMode

    engine, reranker, nli_verifier = _build_stateful_test_engine()
    assert engine.router.allow_reranker_cold_start is False

    runner = BenchmarkRunner(engine=engine, output_base_dir=tmp_path)
    dataset = _complex_dataset()

    # Run C4: unconditionally loads reranker and NLI during questions, then cleans up
    s_c4 = runner.run_configuration(
        BenchmarkConfiguration.ABLATION_NO_ROUTING,
        dataset,
        run_id="c4",
        residency_mode=ResidencyMode.ISOLATED_COLD,
    )
    assert reranker.is_loaded is False
    assert nli_verifier.is_loaded is False
    assert reranker.rerank_calls == 2
    assert s_c4["routing_summary"]["reranking_executed_count"] == 2
    assert s_c4["residency_diagnostics"]["cleanup_outcome"]["status"] == "completed"

    # Immediately run C3 and C6 on the exact same engine under default isolated_cold
    s_c3 = runner.run_configuration(
        BenchmarkConfiguration.FULL_AEG_RAG,
        dataset,
        run_id="c3",
    )
    assert s_c3["residency_mode"] == "isolated_cold"
    assert s_c3["residency_diagnostics"]["post_preparation_residency"]["reranker_resident"] is False
    assert s_c3["residency_diagnostics"]["post_preparation_residency"]["nli_verifier_resident"] is False
    assert reranker.rerank_calls == 2  # zero additional rerank calls leaked from C4
    assert s_c3["routing_summary"]["reranking_executed_count"] == 0
    assert s_c3["routing_summary"]["skipped_due_to_cold_start_count"] == 2

    rows_c3 = [
        json.loads(line)
        for line in (tmp_path / "c3" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for row in rows_c3:
        assert row["routing"]["initially_nominated_strategy"] == "hybrid_reranked"
        assert row["routing"]["executed_strategy"] == "hybrid"
        assert row["routing"]["reranking_requested"] is True
        assert row["routing"]["reranking_executed"] is False
        assert row["routing"]["skipped_due_to_cold_start"] is True
        assert row["routing"]["reranker_resident_at_decision"] is False
        assert "cold-start" in row["routing"]["skip_or_downgrade_reason"]

    s_c6 = runner.run_configuration(
        BenchmarkConfiguration.ABLATION_NO_NLI,
        dataset,
        run_id="c6",
        residency_mode=ResidencyMode.ISOLATED_COLD,
    )
    assert s_c6["routing_summary"]["reranking_executed_count"] == 0
    assert reranker.rerank_calls == 2


def test_step3_standalone_and_sequential_initial_states_match(tmp_path: Path) -> None:
    """Standalone runs must enforce the same initial residency even if components started dirty."""
    from src.evaluation.configurations import ResidencyMode

    dataset = _complex_dataset()

    # Pre-dirty engine before standalone C6 under isolated_cold
    eng_dirty, rer_dirty, nli_dirty = _build_stateful_test_engine()
    rer_dirty.ensure_loaded()
    nli_dirty.ensure_loaded()
    runner_dirty = BenchmarkRunner(engine=eng_dirty, output_base_dir=tmp_path / "dirty_standalone")
    s_standalone = runner_dirty.run_configuration(
        BenchmarkConfiguration.ABLATION_NO_NLI,
        dataset,
        run_id="c6",
        residency_mode=ResidencyMode.ISOLATED_COLD,
    )

    # Clean sequential C4 -> C6 under isolated_cold
    eng_seq, _, _ = _build_stateful_test_engine()
    runner_seq = BenchmarkRunner(engine=eng_seq, output_base_dir=tmp_path / "sequential")
    runner_seq.run_configuration(
        BenchmarkConfiguration.ABLATION_NO_ROUTING,
        dataset,
        run_id="c4",
        residency_mode=ResidencyMode.ISOLATED_COLD,
    )
    s_seq = runner_seq.run_configuration(
        BenchmarkConfiguration.ABLATION_NO_NLI,
        dataset,
        run_id="c6",
        residency_mode=ResidencyMode.ISOLATED_COLD,
    )

    assert (
        s_standalone["residency_diagnostics"]["post_preparation_residency"]
        == s_seq["residency_diagnostics"]["post_preparation_residency"]
    )
    assert s_standalone["routing_summary"] == s_seq["routing_summary"]


def test_step3_controlled_warm_preloads_enabled_components_only(tmp_path: Path) -> None:
    """controlled_warm preloads config-enabled models before Q1 and lets adaptive routing rerank."""
    from src.evaluation.configurations import ResidencyMode

    engine, reranker, nli_verifier = _build_stateful_test_engine(rerank_delay_s=0.015, nli_delay_s=0.015)
    runner = BenchmarkRunner(engine=engine, output_base_dir=tmp_path)
    dataset = _complex_dataset()

    # C3 (full_aeg_rag): enables BOTH reranker and NLI
    s_c3 = runner.run_configuration(
        BenchmarkConfiguration.FULL_AEG_RAG,
        dataset,
        run_id="c3_warm",
        residency_mode=ResidencyMode.CONTROLLED_WARM,
    )
    prep_c3 = s_c3["residency_diagnostics"]
    assert prep_c3["post_preparation_residency"]["reranker_resident"] is True
    assert prep_c3["post_preparation_residency"]["nli_verifier_resident"] is True
    assert prep_c3["preload_latency_ms"]["reranker_ms"] >= 10.0
    assert prep_c3["preload_latency_ms"]["nli_verifier_ms"] >= 10.0
    assert prep_c3["cleanup_outcome"]["status"] == "completed"
    assert reranker.is_loaded is False
    assert nli_verifier.is_loaded is False
    assert s_c3["routing_summary"]["reranking_executed_count"] == 2
    assert s_c3["routing_summary"]["skipped_due_to_cold_start_count"] == 0

    rows_c3 = [
        json.loads(line)
        for line in (tmp_path / "c3_warm" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows_c3[0]["resource"]["model_load_latency_ms"] == 0.0  # Preload stayed outside Q1!
    assert rows_c3[0]["routing"]["executed_strategy"] == "hybrid_reranked"
    assert rows_c3[0]["routing"]["reranking_executed"] is True
    assert rows_c3[0]["routing"]["reranker_resident_at_decision"] is True
    assert rows_c3[0]["routing"]["nli_resident_at_decision"] is True

    # C6 (ablation_no_nli): enables reranker, disables NLI -> preloads reranker ONLY
    s_c6 = runner.run_configuration(
        BenchmarkConfiguration.ABLATION_NO_NLI,
        dataset,
        run_id="c6_warm",
        residency_mode=ResidencyMode.CONTROLLED_WARM,
    )
    prep_c6 = s_c6["residency_diagnostics"]
    assert prep_c6["post_preparation_residency"]["reranker_resident"] is True
    assert prep_c6["post_preparation_residency"]["nli_verifier_resident"] is False

    # C5 (ablation_no_reranking): disables reranker, enables NLI -> preloads NLI ONLY
    s_c5 = runner.run_configuration(
        BenchmarkConfiguration.ABLATION_NO_RERANKING,
        dataset,
        run_id="c5_warm",
        residency_mode=ResidencyMode.CONTROLLED_WARM,
    )
    prep_c5 = s_c5["residency_diagnostics"]
    assert prep_c5["post_preparation_residency"]["reranker_resident"] is False
    assert prep_c5["post_preparation_residency"]["nli_verifier_resident"] is True


def test_step3_cleanup_runs_on_exception_and_failures_raise_clearly(tmp_path: Path) -> None:
    """Mid-run exceptions trigger cleanup; inability to establish residency raises RuntimeError."""
    from src.evaluation.configurations import ResidencyMode

    engine, reranker, nli_verifier = _build_stateful_test_engine()
    runner = BenchmarkRunner(engine=engine, output_base_dir=tmp_path)
    dataset = _complex_dataset()

    orig_eval = engine.evaluate_question
    call_idx = 0

    def _boom_on_second(q_item: dict, cfg: object) -> QuestionEvaluationResult:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 2:
            raise RuntimeError("Simulated mid-run hardware fault")
        return orig_eval(q_item, cfg)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(engine, "evaluate_question", _boom_on_second)
        with pytest.raises(RuntimeError, match="Simulated mid-run hardware fault"):
            runner.run_configuration(
                BenchmarkConfiguration.ABLATION_NO_ROUTING,
                dataset,
                run_id="c4_crash",
                residency_mode=ResidencyMode.ISOLATED_COLD,
            )

    assert reranker.is_loaded is False
    assert nli_verifier.is_loaded is False
    crashed_meta = json.loads((tmp_path / "c4_crash" / "metadata.json").read_text(encoding="utf-8"))
    assert crashed_meta["residency_diagnostics"]["execution_completed"] is False
    assert crashed_meta["residency_diagnostics"]["cleanup_outcome"]["status"] == "completed"
    assert "Simulated mid-run hardware fault" in crashed_meta["residency_diagnostics"]["execution_error"]

    # Non-unloadable resident reranker must fail clearly in isolated_cold
    reranker.ensure_loaded()
    reranker.fail_unload = True
    with pytest.raises(RuntimeError, match="Failed to unload component"):
        runner.run_configuration(
            BenchmarkConfiguration.FULL_AEG_RAG,
            dataset,
            run_id="cannot_unload",
            residency_mode=ResidencyMode.ISOLATED_COLD,
        )
    reranker.fail_unload = False
    reranker.unload_model()

    # Non-loadable reranker must fail clearly in controlled_warm
    reranker.fail_load = True
    with pytest.raises(RuntimeError, match="Failed to establish preloaded state"):
        runner.run_configuration(
            BenchmarkConfiguration.FULL_AEG_RAG,
            dataset,
            run_id="cannot_load",
            residency_mode=ResidencyMode.CONTROLLED_WARM,
        )


def test_step3_lazy_load_timing_without_double_counting(tmp_path: Path) -> None:
    """Lazy loads in C4 isolated_cold record in model_load_latency_ms and never double count."""
    from src.evaluation.configurations import ResidencyMode

    engine, _, _ = _build_stateful_test_engine(rerank_delay_s=0.02, nli_delay_s=0.02)
    runner = BenchmarkRunner(engine=engine, output_base_dir=tmp_path)
    dataset = _complex_dataset()

    runner.run_configuration(
        BenchmarkConfiguration.ABLATION_NO_ROUTING,
        dataset,
        run_id="c4_timing",
        residency_mode=ResidencyMode.ISOLATED_COLD,
    )
    rows = [
        json.loads(line)
        for line in (tmp_path / "c4_timing" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["status"] == "success"
    assert rows[1]["status"] == "success"
    q1_res, q2_res = rows[0]["resource"], rows[1]["resource"]

    # Q1 incurred lazy reranker + lazy NLI loads (>= ~40ms combined), captured inside model_load_latency_ms & E2E
    assert q1_res["model_load_latency_ms"] >= 35.0
    assert q1_res["end_to_end_latency_ms"] >= q1_res["model_load_latency_ms"]
    # Pure rerank & verification latencies exclude lazy load time
    assert q1_res["rerank_latency_ms"] < 15.0
    assert q1_res["verification_latency_ms"] < 15.0
    assert (q1_res["nli_inference_latency_ms"] or 0.0) < 15.0
    # Q2 runs from warm resident memory
    assert q2_res["model_load_latency_ms"] == 0.0


def test_step3_master_report_uses_explicit_rerank_flags_not_latency_proxy(tmp_path: Path) -> None:
    """master_report prefers explicit routing.reranking_executed over rerank_latency_ms > 0."""
    from src.evaluation.master_report import analyze_cold_vs_warm, generate_master_report

    run_dir = tmp_path / "explicit_report"
    cfg_val = BenchmarkConfiguration.FULL_AEG_RAG.value
    cfg_dir = run_dir / cfg_val
    cfg_dir.mkdir(parents=True)

    # Record has rerank_latency_ms=5.0 (> 0 noise), yet routing.reranking_executed=False!
    row = {
        "question_id": "EXP-01",
        "status": "success",
        "generation_outcome": "success",
        "generated_answer": "Grounded answer.",
        "routing": {
            "initially_nominated_strategy": "hybrid_reranked",
            "executed_strategy": "hybrid",
            "reranking_requested": True,
            "reranking_executed": False,
            "skipped_due_to_cold_start": True,
            "skip_or_downgrade_reason": "cold-start disabled",
            "reranker_resident_at_decision": False,
            "nli_resident_at_decision": False,
        },
        "verification": {"total_claims": 1, "supported_claims": 1},
        "resource": {
            "end_to_end_latency_ms": 20.0,
            "retrieval_latency_ms": 2.0,
            "rerank_latency_ms": 5.0,
            "generation_latency_ms": 10.0,
            "verification_latency_ms": 3.0,
            "peak_rss_mb": 200.0,
            "available_memory_mb": 4000.0,
            "is_truncated": False,
        },
    }
    (cfg_dir / "results.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (cfg_dir / "metadata.json").write_text(
        json.dumps({"residency_mode": "isolated_cold", "residency_diagnostics": {}}),
        encoding="utf-8",
    )

    cw = analyze_cold_vs_warm(cfg_dir / "results.jsonl")
    assert cw["resource_details"]["routing_telemetry_mode"] == "explicit"
    assert cw["resource_details"]["rerank_executed_count"] == 0
    assert cw["resource_details"]["rerank_nonzero_count"] == 1

    meta = collect_system_metadata()
    meta["is_dry_run"] = True
    meta["residency_mode"] = "isolated_cold"
    master_summary = {
        cfg.value: {
            "total_questions": 1,
            "residency_mode": "isolated_cold",
            "micro_averages": {"retrieval": {}, "generation": {}, "verification": {}, "resources": {}},
            "question_macro_averages": {"retrieval": {}, "generation": {}, "verification": {}},
            "unweighted_macro_averages": {"retrieval": {}, "generation": {}, "verification": {}},
        }
        for cfg in BenchmarkConfiguration
    }
    md, top = generate_master_report("step3_flag_test", master_summary, meta, run_dir)
    assert "explicit `reranking_executed` flags" in md
    assert "'full_aeg_rag': 0" in md
    assert "never unloads live Python model objects" in md
    assert "Ollama" in md
    assert top["residency_profiles"][cfg_val]["residency_mode"] == "isolated_cold"


def test_step3_controlled_warm_resource_budget_downgrade_recorded(tmp_path: Path) -> None:
    """Even in controlled_warm, RSS budget violations downgrade reranking with explicit reason."""
    from src.evaluation.configurations import ResidencyMode

    engine, _, _ = _build_stateful_test_engine()
    engine.router.max_process_rss_mb = 1.0  # Force deterministic RSS budget downgrade
    runner = BenchmarkRunner(engine=engine, output_base_dir=tmp_path)
    summary = runner.run_configuration(
        BenchmarkConfiguration.FULL_AEG_RAG,
        _complex_dataset(),
        run_id="c3_rss_gated",
        residency_mode=ResidencyMode.CONTROLLED_WARM,
    )
    assert summary["routing_summary"]["reranking_requested_count"] == 2
    assert summary["routing_summary"]["reranking_executed_count"] == 0
    assert summary["routing_summary"]["skipped_due_to_cold_start_count"] == 0

    rows = [
        json.loads(line)
        for line in (tmp_path / "c3_rss_gated" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["routing"]["reranker_resident_at_decision"] is True
    assert rows[0]["routing"]["skipped_due_to_cold_start"] is False
    assert "exceeds configured memory budget" in (rows[0]["routing"]["skip_or_downgrade_reason"] or "")


def test_step3_cli_dry_run_smoke_both_residency_modes(tmp_path: Path, frozen_dataset_path: Path) -> None:
    """Verify scripts/run_phase7b6b_benchmark.py --dry-run succeeds under both residency modes."""
    import sys as _sys
    from scripts.run_phase7b6b_benchmark import main as cli_main

    for mode in ("isolated_cold", "controlled_warm"):
        run_id = f"dry_run_step3_{mode}"
        argv = [
            "run_phase7b6b_benchmark.py",
            "--config",
            "all",
            "--dataset",
            str(frozen_dataset_path),
            "--output-dir",
            str(tmp_path),
            "--limit",
            "10",
            "--dry-run",
            "--run-id",
            run_id,
            "--residency-mode",
            mode,
        ]
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(_sys, "argv", argv)
            cli_main()

        out_dir = tmp_path / run_id
        assert (out_dir / "report.md").is_file()
        top = json.loads((out_dir / "top_level_experiment_summary.json").read_text(encoding="utf-8"))
        assert top["residency_profiles"]["full_aeg_rag"]["residency_mode"] == mode
        c3_sum = json.loads((out_dir / "full_aeg_rag" / "summary_metrics.json").read_text(encoding="utf-8"))
        # First 10 frozen questions include EXP-10 (nominates HYBRID_RERANKED)
        assert c3_sum["routing_summary"]["reranking_requested_count"] >= 1
        assert c3_sum["routing_summary"]["reranking_executed_count"] == (
            c3_sum["routing_summary"]["reranking_requested_count"] if mode == "controlled_warm" else 0
        )


# -----------------------------------------------------------------------------
# 15. Step 4 Regression Tests: Consistent Claim Extraction & NLI Eligibility
# -----------------------------------------------------------------------------


def _make_step4_verifier_pipelines() -> tuple[ClaimVerificationPipeline, ClaimVerificationPipeline, MagicMock]:
    from src.verification.evidence_aligner import EvidenceAligner
    from src.verification.models import ClaimVerificationResult

    nli_spy = MagicMock()

    def _stub_verify_all(pairs: list[tuple]) -> list:
        out = []
        for claim, alignment in pairs:
            out.append(
                ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    verdict=ClaimVerificationVerdict.SUPPORTED,
                    confidence=0.91,
                    alignment_status=alignment.status,
                    alignment_method=alignment.alignment_method,
                    reason="stub NLI supported",
                    source_citations=list(claim.source_citations),
                    is_short_circuited=False,
                )
            )
        return out

    nli_spy.verify_all.side_effect = _stub_verify_all
    aligner = EvidenceAligner(tokenizer=FakeTokenizer())

    pipe_on = ClaimVerificationPipeline(
        evidence_aligner=aligner,
        nli_verifier=nli_spy,
        enable_nli=True,
    )
    pipe_off = ClaimVerificationPipeline(
        evidence_aligner=aligner,
        nli_verifier=nli_spy,
        enable_nli=False,
    )
    return pipe_on, pipe_off, nli_spy


def _step4_gen_result(
    answer: str,
    *,
    outcome: GenerationOutcome = GenerationOutcome.SUCCESS,
    is_truncated: bool = False,
    has_insufficient: bool = False,
    fatal_error: str | None = None,
) -> GroundedGenerationResult:
    return GroundedGenerationResult(
        query="List hash properties.",
        answer=answer,
        sources=[SourceReference("S1", "c_hash", "bct2marks.pdf", 3, "Important properties include...")],
        retrieval_strategy="hybrid",
        retrieval_latency_ms=1.0,
        generation_latency_ms=5.0,
        model_load_latency_ms=0.0,
        total_latency_ms=6.0,
        prompt_tokens=20,
        completion_tokens=25,
        model_name="qwen3:4b",
        has_insufficient_evidence=has_insufficient,
        done_reason="length" if is_truncated else "stop",
        is_truncated=is_truncated,
        outcome=outcome,
        fatal_error=fatal_error,
    )


def test_step4_canonical_abstention_zero_verifiable_claims_both_modes() -> None:
    """Canonical abstentions produce zero verifiable claims cleanly with NLI on and off."""
    pipe_on, pipe_off, nli_spy = _make_step4_verifier_pipelines()
    abstention = _step4_gen_result(
        "The provided evidence does not contain sufficient information to answer this question.",
        has_insufficient=True,
    )
    evidence = [{"chunk_id": "c_hash", "text": "Unrelated chunk.", "metadata": {"filename": "bct2marks.pdf"}}]

    res_on = pipe_on.verify(abstention, evidence)
    res_off = pipe_off.verify(abstention, evidence)

    assert nli_spy.verify_all.call_count == 0
    for res in (res_on, res_off):
        assert res.status == "no_verifiable_claims"
        assert res.claims == []
        assert res.verifiable_claim_count == 0
        assert res.extracted_claim_count == 1
        assert res.excluded_claim_count == 1
        assert res.excluded_claims[0].reason == "meta_discourse_or_abstention"
        m = compute_verification_metrics(res, "unsupported_by_document", [])
        assert m.total_claims == 0
        assert m.verifiable_claims_count == 0
        assert m.nli_disabled_claims == 0


def test_step4_identical_factual_input_produces_identical_eligible_claims_on_and_off() -> None:
    """Identical EXP-04 and include/includes text emits identical claim IDs/text without calling NLI when disabled."""
    pipe_on, pipe_off, nli_spy = _make_step4_verifier_pipelines()
    gen = _step4_gen_result(
        "The essential functional and security properties of a cryptographic hash function "
        "include deterministic output [S1], fixed-length digest [S1], fast computation [S1], "
        "pre-image resistance [S1], second pre-image resistance [S1], and collision resistance [S1]. "
        "The digest pipeline also includes collision checks [S1]."
    )
    evidence = [
        {
            "chunk_id": "c_hash",
            "text": (
                "Important properties include deterministic output, fixed-length digest, "
                "fast computation, pre-image resistance, second pre-image resistance, and collision resistance. "
                "Digest pipeline checks collision resistance."
            ),
            "metadata": {"filename": "bct2marks.pdf", "page_number": 3},
        }
    ]

    res_off = pipe_off.verify(gen, evidence)
    assert nli_spy.verify_all.call_count == 0
    assert res_off.status == "nli_disabled"
    assert res_off.verifiable_claim_count == 2
    assert all(r.verification.verdict == ClaimVerificationVerdict.NLI_DISABLED for r in res_off.claims)

    res_on = pipe_on.verify(gen, evidence)
    assert nli_spy.verify_all.call_count == 1
    assert res_on.status == "supported"
    assert [(c.claim_id, c.text, c.source_citations) for c in res_on.verifiable_claims] == [
        (c.claim_id, c.text, c.source_citations) for c in res_off.verifiable_claims
    ]
    assert [c.claim.claim_id for c in res_on.claims] == [c.claim.claim_id for c in res_off.claims]


def test_step4_mixed_and_partial_final_outcomes_consistent_across_modes() -> None:
    """Mixed verifiable+nonfactual, partial-final, and failed generation share identical filtering."""
    pipe_on, pipe_off, nli_spy = _make_step4_verifier_pipelines()
    evidence = [
        {
            "chunk_id": "c_hash",
            "text": "Important properties include deterministic output and fixed-length digest.",
            "metadata": {"filename": "bct2marks.pdf", "page_number": 3},
        }
    ]

    # 1. Mixed factual + fragment + question: only factual claim goes to NLI / NLI_DISABLED
    mixed = _step4_gen_result(
        "Important hash properties include deterministic output [S1]. "
        "Deterministic fixed-length digest. What else matters?"
    )
    r_off = pipe_off.verify(mixed, evidence)
    assert nli_spy.verify_all.call_count == 0
    r_on = pipe_on.verify(mixed, evidence)
    assert len(nli_spy.verify_all.call_args[0][0]) == 1  # Non-verifiable fragment/question excluded from NLI

    assert r_on.verifiable_claim_count == r_off.verifiable_claim_count == 1
    assert r_on.excluded_claim_count == r_off.excluded_claim_count == 2
    assert [c.verification.verdict for c in r_on.claims] == [
        ClaimVerificationVerdict.SUPPORTED,
        ClaimVerificationVerdict.UNVERIFIABLE,
        ClaimVerificationVerdict.UNVERIFIABLE,
    ]
    assert [c.verification.verdict for c in r_off.claims] == [
        ClaimVerificationVerdict.NLI_DISABLED,
        ClaimVerificationVerdict.UNVERIFIABLE,
        ClaimVerificationVerdict.UNVERIFIABLE,
    ]

    # 2. Partial final retains complete sentence only and keeps incomplete trailing text out
    partial = _step4_gen_result(
        "[Truncated Answer: hit max_tokens]\n\n"
        "Hash properties include deterministic output [S1]. Second pre-image resistance also includes",
        outcome=GenerationOutcome.PARTIAL_FINAL,
        is_truncated=True,
    )
    p_off = pipe_off.verify(partial, evidence)
    p_on = pipe_on.verify(partial, evidence)
    assert p_off.verifiable_claim_count == p_on.verifiable_claim_count == 1
    assert p_off.claims[0].claim.text == p_on.claims[0].claim.text == "Hash properties include deterministic output."
    assert p_off.claims[0].claim.is_from_truncated is True

    # 3. Failed/reasoning-only outputs produce zero verifiable claims in both modes
    failed = _step4_gen_result(
        "An unexpected error occurred during generation: timed out",
        outcome=GenerationOutcome.ERROR,
        fatal_error="timeout",
    )
    f_off = pipe_off.verify(failed, evidence)
    f_on = pipe_on.verify(failed, evidence)
    assert f_off.claims == f_on.claims == []
    assert f_off.status == f_on.status == "no_verifiable_claims"


def test_step4_summary_denominators_match_across_nli_enabled_and_disabled() -> None:
    """Aggregate summary claim denominators must match between NLI-on and NLI-off runs."""
    pipe_on, pipe_off, _ = _make_step4_verifier_pipelines()
    evidence = [
        {
            "chunk_id": "c_hash",
            "text": "Hash properties include deterministic output and collision resistance.",
            "metadata": {"filename": "bct2marks.pdf", "page_number": 3},
        }
    ]
    suite = [
        (
            "EXP-04",
            "answerable",
            _step4_gen_result(
                "The properties of a cryptographic hash function include deterministic output [S1]."
            ),
        ),
        (
            "EXP-16",
            "unsupported_by_document",
            _step4_gen_result(
                "The provided evidence does not contain sufficient information to answer this question.",
                has_insufficient=True,
            ),
        ),
        (
            "EXP-14",
            "partially_answerable",
            _step4_gen_result(
                "A transaction includes cryptographic hashes [S1]. Short noun phrase."
            ),
        ),
    ]

    dummy_res = ResourceMetrics(10.0, 2.0, 0.0, 5.0, 3.0, 0.0, 100.0, 100.0, 100.0, 0.0, 1000.0)
    results_on: list[QuestionEvaluationResult] = []
    results_off: list[QuestionEvaluationResult] = []

    for qid, ans_exp, gen_res in suite:
        rep_on = pipe_on.verify(gen_res, evidence)
        rep_off = pipe_off.verify(gen_res, evidence)
        gm = compute_generation_metrics(
            generated_answer=gen_res.answer,
            required_facts=[],
            expected_answerability=ans_exp,
            sources=gen_res.sources,
            supporting_chunk_ids=["c_hash"],
            supporting_pages=[3],
            has_insufficient_evidence=gen_res.has_insufficient_evidence,
            generation_outcome=gen_res.outcome,
        )
        rm = RetrievalMetrics(is_evaluable=(ans_exp == "answerable"), recall_at_5=1.0)
        results_on.append(
            QuestionEvaluationResult(
                question_id=qid,
                domain="Blockchain",
                document_filename="bct2marks.pdf",
                question_type="direct",
                expected_answerability=ans_exp,
                retrieval_metrics=rm,
                generation_metrics=gm,
                verification_metrics=compute_verification_metrics(rep_on, ans_exp, ["c_hash"]),
                resource_metrics=dummy_res,
            )
        )
        results_off.append(
            QuestionEvaluationResult(
                question_id=qid,
                domain="Blockchain",
                document_filename="bct2marks.pdf",
                question_type="direct",
                expected_answerability=ans_exp,
                retrieval_metrics=rm,
                generation_metrics=gm,
                verification_metrics=compute_verification_metrics(rep_off, ans_exp, ["c_hash"]),
                resource_metrics=dummy_res,
            )
        )

    sum_on = aggregate_benchmark_metrics(results_on)["micro_averages"]["verification"]
    sum_off = aggregate_benchmark_metrics(results_off)["micro_averages"]["verification"]

    assert sum_on["total_claims_denominator"] == sum_off["total_claims_denominator"] == 3
    assert sum_on["verifiable_claims_denominator"] == sum_off["verifiable_claims_denominator"] == 2
    assert sum_on["excluded_claims_count"] == sum_off["excluded_claims_count"] == 2
    assert sum_on["extracted_claims_count"] == sum_off["extracted_claims_count"] == 4
    assert sum_on["nli_disabled_claims"] == 0
    assert sum_off["nli_disabled_claims"] == sum_off["verifiable_claims_denominator"] == 2
    assert sum_on["unverifiable_claim_rate"] == sum_off["unverifiable_claim_rate"]
    assert sum_on["excluded_unanswerable_zero_claim_questions"] == sum_off["excluded_unanswerable_zero_claim_questions"]
