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
from src.generation.generator import GroundedGenerationResult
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

