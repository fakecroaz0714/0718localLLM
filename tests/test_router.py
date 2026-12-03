"""Unit tests for Adaptive Retrieval Router (src/retrieval/router.py).

Verifies deterministic feature extraction, transparent heuristic routing, resource-aware
fallbacks, configuration validation, metadata preservation, and edge case handling using
fully mocked retriever backends (zero model weights downloaded).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.bm25_store import BM25SearchResult
from src.retrieval.hybrid_retriever import HybridSearchResult
from src.retrieval.reranker import RerankedResult
from src.retrieval.router import (
    AdaptiveRetrievalRouter,
    QueryFeatures,
    ResourceSnapshot,
    RetrievalStrategy,
    RoutingDecision,
)
from src.retrieval.vector_store import VectorSearchResult


# ---------------------------------------------------------------------------
# Test Fixtures & Mocks
# ---------------------------------------------------------------------------

@dataclass
class DummyProcessMem:
    rss: int


class MockHybridRetriever:
    """Mock HybridRetriever returning synthetic candidate dataclasses."""

    def __init__(self) -> None:
        self.retrieve_dense_called = False
        self.retrieve_sparse_called = False
        self.retrieve_called = False

    def retrieve_dense(self, query: str, top_k: int = 10) -> list[VectorSearchResult]:
        self.retrieve_dense_called = True
        return [
            VectorSearchResult(
                chunk_id=f"dense_chunk_{i}",
                score=0.85 - (i * 0.05),
                metadata={"source": "test.pdf", "page": i + 1, "text": f"Dense text {i}"},
            )
            for i in range(min(top_k, 3))
        ]

    def retrieve_sparse(self, query: str, top_k: int = 10) -> list[BM25SearchResult]:
        self.retrieve_sparse_called = True
        return [
            BM25SearchResult(
                chunk_id=f"sparse_chunk_{i}",
                score=12.5 - (i * 1.5),
                text=f"Sparse lexical text {i}",
                metadata={"source": "code.py", "token": "IndexFlatIP"},
            )
            for i in range(min(top_k, 3))
        ]

    def retrieve(
        self,
        query: str,
        final_top_k: int = 5,
        dense_top_k: int = 10,
        sparse_top_k: int = 10,
        rrf_k: int = 60,
    ) -> list[HybridSearchResult]:
        self.retrieve_called = True
        return [
            HybridSearchResult(
                chunk_id=f"hybrid_chunk_{i}",
                score=0.032 - (i * 0.005),
                text=f"Hybrid text {i}",
                metadata={"source": "hybrid.pdf", "section": "intro"},
                dense_rank=i + 1,
                bm25_rank=i + 1,
                dense_score=0.9 - (i * 0.1),
                bm25_score=15.0 - (i * 2.0),
            )
            for i in range(min(final_top_k, 3))
        ]


class MockReranker:
    """Mock CrossEncoderReranker returning synthetic reranked results."""

    def __init__(self, is_loaded: bool = True) -> None:
        self._is_loaded = is_loaded
        self.rerank_called = False
        self.load_called = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def model(self) -> Any:
        self.load_called = True
        self._is_loaded = True
        return MagicMock()

    def rerank(
        self,
        query: str,
        candidates: list[HybridSearchResult],
        top_k: Optional[int] = None,
    ) -> list[RerankedResult]:
        self.rerank_called = True
        limit = top_k if top_k is not None else len(candidates)
        return [
            RerankedResult(
                chunk_id=c.chunk_id,
                rerank_score=4.5 - (idx * 0.5),
                rrf_score=c.score,
                text=c.text,
                metadata=dict(c.metadata),
                dense_rank=c.dense_rank,
                bm25_rank=c.bm25_rank,
                dense_score=c.dense_score,
                bm25_score=c.bm25_score,
            )
            for idx, c in enumerate(candidates[:limit])
        ]


@pytest.fixture
def mock_retriever() -> MockHybridRetriever:
    return MockHybridRetriever()


@pytest.fixture
def mock_reranker() -> MockReranker:
    return MockReranker(is_loaded=True)


@pytest.fixture
def router(mock_retriever: MockHybridRetriever, mock_reranker: MockReranker) -> AdaptiveRetrievalRouter:
    return AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        reranker=mock_reranker,
        config_path="configs/router_config.yaml",
    )


# ---------------------------------------------------------------------------
# Query Feature Extraction Tests
# ---------------------------------------------------------------------------

def test_feature_extraction_empty_query(router: AdaptiveRetrievalRouter) -> None:
    features = router.extract_features("   ")
    assert features.char_length == 0
    assert features.token_count == 0
    assert features.technical_token_count == 0
    assert not features.is_exact_lookup
    assert not features.is_conceptual


def test_feature_extraction_exact_code_query(router: AdaptiveRetrievalRouter) -> None:
    features = router.extract_features("IndexFlatIP pdf_loader.py v1.5")
    assert features.has_version_number is True
    assert features.technical_token_count >= 2
    assert features.exact_term_ratio >= 0.5
    assert features.is_exact_lookup is True
    assert features.is_conceptual is False


def test_feature_extraction_conceptual_question(router: AdaptiveRetrievalRouter) -> None:
    features = router.extract_features("What is the main advantage of adaptive retrieval in modern architectures?")
    assert features.has_question_pattern is True
    assert features.technical_token_count == 0
    assert features.is_conceptual is True
    assert features.is_exact_lookup is False


def test_feature_extraction_code_syntax(router: AdaptiveRetrievalRouter) -> None:
    features = router.extract_features("vector_store.search() -> list")
    assert features.has_code_syntax is True
    assert features.is_exact_lookup is True


# ---------------------------------------------------------------------------
# Strategy Selection Tests
# ---------------------------------------------------------------------------

def test_route_exact_query_sparse_only(
    router: AdaptiveRetrievalRouter,
    mock_retriever: MockHybridRetriever,
) -> None:
    result = router.route_and_retrieve("IndexFlatIP")
    assert result.strategy == RetrievalStrategy.SPARSE_ONLY
    assert result.decision.is_fallback is False
    assert mock_retriever.retrieve_sparse_called is True
    assert mock_retriever.retrieve_dense_called is False
    assert len(result.results) > 0
    assert isinstance(result.results[0], BM25SearchResult)


def test_route_conceptual_query_dense_only(
    router: AdaptiveRetrievalRouter,
    mock_retriever: MockHybridRetriever,
) -> None:
    result = router.route_and_retrieve("Explain the underlying mechanism of semantic attention")
    assert result.strategy == RetrievalStrategy.DENSE_ONLY
    assert result.decision.is_fallback is False
    assert mock_retriever.retrieve_dense_called is True
    assert mock_retriever.retrieve_sparse_called is False
    assert len(result.results) > 0
    assert isinstance(result.results[0], VectorSearchResult)


def test_route_mixed_short_query_hybrid(
    router: AdaptiveRetrievalRouter,
    mock_retriever: MockHybridRetriever,
) -> None:
    # 4 tokens (< rerank_min_tokens=6) combining technical term and question
    result = router.route_and_retrieve("Does FAISS scale?")
    assert result.strategy == RetrievalStrategy.HYBRID
    assert result.decision.is_fallback is False
    assert mock_retriever.retrieve_called is True
    assert len(result.results) > 0
    assert isinstance(result.results[0], HybridSearchResult)


def test_route_complex_query_hybrid_reranked(
    router: AdaptiveRetrievalRouter,
    mock_retriever: MockHybridRetriever,
    mock_reranker: MockReranker,
) -> None:
    # Multi-token complex query with question and technical terms
    query = "How does Apple Silicon MPS accelerate BGE embeddings compared to CPU execution?"
    result = router.route_and_retrieve(query)
    assert result.strategy == RetrievalStrategy.HYBRID_RERANKED
    assert result.decision.is_fallback is False
    assert mock_retriever.retrieve_called is True
    assert mock_reranker.rerank_called is True
    assert len(result.results) > 0
    assert isinstance(result.results[0], RerankedResult)
    assert result.retrieval_latency_ms >= 0.0
    assert result.rerank_latency_ms >= 0.0
    assert result.total_latency_ms >= 0.0


# ---------------------------------------------------------------------------
# Resource Constraints & Fallback Tests
# ---------------------------------------------------------------------------

def test_fallback_due_to_high_rss(
    router: AdaptiveRetrievalRouter,
    mock_retriever: MockHybridRetriever,
    mock_reranker: MockReranker,
) -> None:
    # Mock psutil process RSS to 3000 MB (> 2048 MB budget)
    high_rss_bytes = 3000 * 1024 * 1024
    with patch("psutil.Process") as mock_proc_cls:
        mock_proc = MagicMock()
        mock_proc.memory_info.return_value = DummyProcessMem(rss=high_rss_bytes)
        mock_proc_cls.return_value = mock_proc

        query = "Detailed comparison of Apple Metal Performance Shaders and CPU execution for cross encoder reranking"
        result = router.route_and_retrieve(query)

        assert result.strategy == RetrievalStrategy.HYBRID
        assert result.decision.initial_strategy == RetrievalStrategy.HYBRID_RERANKED
        assert result.decision.is_fallback is True
        assert result.decision.fallback_reason is not None
        assert "exceeds configured memory budget" in result.decision.fallback_reason
        assert mock_retriever.retrieve_called is True
        assert mock_reranker.rerank_called is False


def test_fallback_due_to_cold_start_disabled(
    mock_retriever: MockHybridRetriever,
) -> None:
    unloaded_reranker = MockReranker(is_loaded=False)
    router = AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        reranker=unloaded_reranker,
        config_path="configs/router_config.yaml",
    )
    # Explicitly disallow cold start
    router.allow_reranker_cold_start = False

    query = "Detailed architectural comparison of Apple Silicon MPS versus CPU execution"
    result = router.route_and_retrieve(query)

    assert result.strategy == RetrievalStrategy.HYBRID
    assert result.decision.is_fallback is True
    assert result.decision.fallback_reason is not None
    assert "cold-start loading is disabled" in result.decision.fallback_reason
    assert unloaded_reranker.rerank_called is False


def test_fallback_due_to_insufficient_latency_budget(
    router: AdaptiveRetrievalRouter,
    mock_retriever: MockHybridRetriever,
    mock_reranker: MockReranker,
) -> None:
    query = "How does Apple Silicon MPS accelerate BGE embeddings compared to CPU execution?"
    # Budget of 30ms is strictly lower than min_latency_budget_for_rerank_ms=60ms
    result = router.route_and_retrieve(query, latency_budget_ms=30.0)

    assert result.strategy == RetrievalStrategy.HYBRID
    assert result.decision.is_fallback is True
    assert result.decision.fallback_reason is not None
    assert "less than minimum required for cross-encoder reranking" in result.decision.fallback_reason
    assert mock_reranker.rerank_called is False


def test_cold_start_disabled_default_skips_unloaded_reranker(
    mock_retriever: MockHybridRetriever,
) -> None:
    unloaded_reranker = MockReranker(is_loaded=False)
    # Using default router_config.yaml (where allow_reranker_cold_start is False)
    router = AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        reranker=unloaded_reranker,
        config_path="configs/router_config.yaml",
    )
    assert router.allow_reranker_cold_start is False

    query = "How does Apple Silicon MPS accelerate BGE embeddings compared to CPU execution?"
    result = router.route_and_retrieve(query)

    assert result.strategy == RetrievalStrategy.HYBRID
    assert result.decision.is_fallback is True
    assert result.decision.skipped_due_to_cold_start is True
    assert "cold-start loading is disabled" in result.decision.fallback_reason
    assert unloaded_reranker.rerank_called is False
    assert result.model_load_latency_ms == 0.0


def test_cold_start_disabled_allows_loaded_reranker(
    mock_retriever: MockHybridRetriever,
) -> None:
    loaded_reranker = MockReranker(is_loaded=True)
    router = AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        reranker=loaded_reranker,
        config_path="configs/router_config.yaml",
    )
    assert router.allow_reranker_cold_start is False

    query = "How does Apple Silicon MPS accelerate BGE embeddings compared to CPU execution?"
    result = router.route_and_retrieve(query)

    assert result.strategy == RetrievalStrategy.HYBRID_RERANKED
    assert result.decision.is_fallback is False
    assert result.decision.skipped_due_to_cold_start is False
    assert loaded_reranker.rerank_called is True
    assert result.model_load_latency_ms == 0.0


def test_cold_start_explicitly_enabled_times_loading_separately(
    mock_retriever: MockHybridRetriever,
) -> None:
    unloaded_reranker = MockReranker(is_loaded=False)
    router = AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        reranker=unloaded_reranker,
        config_path="configs/router_config.yaml",
    )
    # Explicitly enable cold start
    router.allow_reranker_cold_start = True

    query = "How does Apple Silicon MPS accelerate BGE embeddings compared to CPU execution?"
    result = router.route_and_retrieve(query)

    assert result.strategy == RetrievalStrategy.HYBRID_RERANKED
    assert result.decision.is_fallback is False
    assert result.decision.skipped_due_to_cold_start is False
    assert unloaded_reranker.load_called is True
    assert unloaded_reranker.rerank_called is True
    assert result.model_load_latency_ms >= 0.0
    assert result.retrieval_latency_ms >= 0.0
    assert result.rerank_latency_ms >= 0.0
    assert "model_load_latency_ms" in result.to_dict()


def test_multiple_simultaneous_constraints_fallback_reason(
    mock_retriever: MockHybridRetriever,
) -> None:
    unloaded_reranker = MockReranker(is_loaded=False)
    router = AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        reranker=unloaded_reranker,
        config_path="configs/router_config.yaml",
    )
    assert router.allow_reranker_cold_start is False

    # Simulate 3 simultaneous violations:
    # 1. High RSS: 3500 MB (> 2048 MB)
    # 2. Cold-start disabled on unloaded reranker
    # 3. Latency budget: 20 ms (< 60 ms)
    high_rss_bytes = 3500 * 1024 * 1024
    with patch("psutil.Process") as mock_proc_cls:
        mock_proc = MagicMock()
        mock_proc.memory_info.return_value = DummyProcessMem(rss=high_rss_bytes)
        mock_proc_cls.return_value = mock_proc

        query = "Detailed comparison of Apple Metal Performance Shaders and CPU execution for cross encoder reranking"
        result = router.route_and_retrieve(query, latency_budget_ms=20.0)

        assert result.strategy == RetrievalStrategy.HYBRID
        assert result.decision.is_fallback is True
        reason = result.decision.fallback_reason or ""
        assert "exceeds configured memory budget" in reason
        assert "cold-start loading is disabled" in reason
        assert "less than minimum required for cross-encoder reranking" in reason
        assert result.decision.skipped_due_to_cold_start is True


def test_two_simultaneous_constraints_fallback_reason(
    mock_retriever: MockHybridRetriever,
) -> None:
    unloaded_reranker = MockReranker(is_loaded=False)
    router = AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        reranker=unloaded_reranker,
        config_path="configs/router_config.yaml",
    )
    # RSS exceeded + cold start disabled, but latency budget is generous (500 ms)
    high_rss_bytes = 3500 * 1024 * 1024
    with patch("psutil.Process") as mock_proc_cls:
        mock_proc = MagicMock()
        mock_proc.memory_info.return_value = DummyProcessMem(rss=high_rss_bytes)
        mock_proc_cls.return_value = mock_proc

        query = "Detailed comparison of Apple Metal Performance Shaders and CPU execution for cross encoder reranking"
        result = router.route_and_retrieve(query, latency_budget_ms=500.0)

        assert result.strategy == RetrievalStrategy.HYBRID
        assert result.decision.is_fallback is True
        reason = result.decision.fallback_reason or ""
        assert "exceeds configured memory budget" in reason
        assert "cold-start loading is disabled" in reason
        assert "less than minimum required" not in reason


def test_rss_below_threshold_permits_reranker(
    mock_retriever: MockHybridRetriever,
) -> None:
    loaded_reranker = MockReranker(is_loaded=True)
    router = AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        reranker=loaded_reranker,
        config_path="configs/router_config.yaml",
    )
    # RSS comfortably below budget (500 MB < 2048 MB)
    low_rss_bytes = 500 * 1024 * 1024
    with patch("psutil.Process") as mock_proc_cls:
        mock_proc = MagicMock()
        mock_proc.memory_info.return_value = DummyProcessMem(rss=low_rss_bytes)
        mock_proc_cls.return_value = mock_proc

        query = "How does Apple Silicon MPS accelerate BGE embeddings compared to CPU execution?"
        result = router.route_and_retrieve(query, latency_budget_ms=250.0)

        assert result.strategy == RetrievalStrategy.HYBRID_RERANKED
        assert result.decision.is_fallback is False
        assert loaded_reranker.rerank_called is True


def test_router_without_reranker_instance(
    mock_retriever: MockHybridRetriever,
) -> None:
    # Router initialized without reranker
    router = AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        reranker=None,
    )
    query = "Detailed architectural comparison of Apple Silicon MPS versus CPU execution"
    result = router.route_and_retrieve(query)

    # When no reranker exists, it nominates HYBRID directly
    assert result.strategy == RetrievalStrategy.HYBRID
    assert result.decision.is_fallback is False


# ---------------------------------------------------------------------------
# Metadata Preservation & Structure Tests
# ---------------------------------------------------------------------------

def test_result_metadata_preservation(router: AdaptiveRetrievalRouter) -> None:
    res = router.route_and_retrieve("IndexFlatIP")
    first_item = res.results[0]
    assert hasattr(first_item, "chunk_id")
    assert hasattr(first_item, "metadata")
    assert first_item.metadata["token"] == "IndexFlatIP"
    assert first_item.metadata["source"] == "code.py"


def test_result_serialization(router: AdaptiveRetrievalRouter) -> None:
    res = router.route_and_retrieve("What is retrieval augmented generation?")
    d = res.to_dict()
    assert d["strategy"] == "dense_only"
    assert "decision" in d
    assert "query_features" in d["decision"]
    assert "resource_snapshot" in d["decision"]
    assert "results" in d
    assert len(d["results"]) > 0
    assert d["total_latency_ms"] >= 0.0


# ---------------------------------------------------------------------------
# Edge Cases & Validation Tests
# ---------------------------------------------------------------------------

def test_empty_and_whitespace_queries(router: AdaptiveRetrievalRouter) -> None:
    for q in ["", "   ", "\t\n"]:
        res = router.route_and_retrieve(q)
        assert res.strategy == RetrievalStrategy.SPARSE_ONLY
        assert res.results == []
        assert res.count == 0
        assert res.retrieval_latency_ms == 0.0
        assert res.rerank_latency_ms == 0.0


def test_invalid_query_type(router: AdaptiveRetrievalRouter) -> None:
    with pytest.raises(TypeError, match="query must be a string"):
        router.extract_features(123)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="query must be a string"):
        router.route_and_retrieve(None)  # type: ignore[arg-type]


def test_invalid_top_k(router: AdaptiveRetrievalRouter) -> None:
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        router.route_and_retrieve("test query", top_k=-1)

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        router.route_and_retrieve("test query", top_k=0)


def test_invalid_latency_budget(router: AdaptiveRetrievalRouter) -> None:
    with pytest.raises(ValueError, match="latency_budget_ms must be a positive number"):
        router.route_and_retrieve("test query", latency_budget_ms=-10.0)

    with pytest.raises(ValueError, match="latency_budget_ms must be a positive number"):
        router.route_and_retrieve("test query", latency_budget_ms=0.0)


def test_invalid_constructor_types() -> None:
    with pytest.raises(TypeError, match="hybrid_retriever must provide callable"):
        AdaptiveRetrievalRouter(hybrid_retriever=None)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="reranker must provide a callable 'rerank' method"):
        AdaptiveRetrievalRouter(
            hybrid_retriever=MockHybridRetriever(),
            reranker="invalid_reranker",  # type: ignore[arg-type]
        )


def test_config_nonexistent_fallback(mock_retriever: MockHybridRetriever) -> None:
    # Non-existent config file path falls back to default
    r = AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        config_path="non_existent_config.yaml",
    )
    assert r.dense_top_k == 10
    assert r.max_process_rss_mb == 2048.0


def test_config_validation_errors(mock_retriever: MockHybridRetriever, tmp_path: Path) -> None:
    # Corrupt config with negative top_k
    bad_cfg = tmp_path / "bad_config.yaml"
    bad_cfg.write_text("strategy_defaults:\n  dense_top_k: -5\n", encoding="utf-8")

    with pytest.raises(ValueError, match="strategy_defaults.dense_top_k must be positive"):
        AdaptiveRetrievalRouter(
            hybrid_retriever=mock_retriever,
            config_path=bad_cfg,
        )


def test_psutil_failure_graceful_handling(
    router: AdaptiveRetrievalRouter,
) -> None:
    with patch("psutil.Process", side_effect=RuntimeError("psutil error")):
        snapshot = router.check_resources()
        assert snapshot.process_rss_mb == 0.0


def test_dataclasses_asdict() -> None:
    feat = QueryFeatures(
        raw_query="test",
        char_length=4,
        token_count=1,
        technical_token_count=0,
        has_code_syntax=False,
        has_version_number=False,
        has_question_pattern=False,
        exact_term_ratio=0.0,
        is_exact_lookup=False,
        is_conceptual=False,
    )
    snap = ResourceSnapshot(process_rss_mb=120.5, available_memory_mb=4096.0, reranker_is_loaded=True)
    dec = RoutingDecision(
        selected_strategy=RetrievalStrategy.HYBRID,
        initial_strategy=RetrievalStrategy.HYBRID,
        is_fallback=False,
        fallback_reason=None,
        reason="test",
        query_features=feat,
        resource_snapshot=snap,
    )
    assert feat.to_dict()["raw_query"] == "test"
    assert snap.to_dict()["process_rss_mb"] == 120.5
    assert dec.to_dict()["selected_strategy"] == "hybrid"


def test_result_serialization_with_primitive_objects() -> None:
    feat = QueryFeatures(
        raw_query="hello",
        char_length=5,
        token_count=1,
        technical_token_count=0,
        has_code_syntax=False,
        has_version_number=False,
        has_question_pattern=False,
        exact_term_ratio=0.0,
        is_exact_lookup=False,
        is_conceptual=False,
    )
    snap = ResourceSnapshot(process_rss_mb=50.0, available_memory_mb=None, reranker_is_loaded=False)
    dec = RoutingDecision(
        selected_strategy=RetrievalStrategy.SPARSE_ONLY,
        initial_strategy=RetrievalStrategy.SPARSE_ONLY,
        is_fallback=False,
        fallback_reason=None,
        reason="test",
        query_features=feat,
        resource_snapshot=snap,
    )
    from src.retrieval.router import RoutedRetrievalResult

    res = RoutedRetrievalResult(
        query="hello",
        strategy=RetrievalStrategy.SPARSE_ONLY,
        decision=dec,
        results=["plain_string_result"],
        retrieval_latency_ms=1.2,
        rerank_latency_ms=0.0,
        total_latency_ms=1.5,
    )
    d = res.to_dict()
    assert d["results"] == ["plain_string_result"]


def test_config_yaml_non_dict_and_parse_error(tmp_path: Path, mock_retriever: MockHybridRetriever) -> None:
    # 1. Non-dict YAML (e.g. a list)
    list_cfg = tmp_path / "list_config.yaml"
    list_cfg.write_text("- item1\n- item2\n", encoding="utf-8")
    r1 = AdaptiveRetrievalRouter(hybrid_retriever=mock_retriever, config_path=list_cfg)
    assert r1.dense_top_k == 10

    # 2. Corrupt YAML syntax
    corrupt_cfg = tmp_path / "corrupt.yaml"
    corrupt_cfg.write_text(": : bad yaml ::", encoding="utf-8")
    r2 = AdaptiveRetrievalRouter(hybrid_retriever=mock_retriever, config_path=corrupt_cfg)
    assert r2.dense_top_k == 10


def test_config_validation_extra_bounds(tmp_path: Path, mock_retriever: MockHybridRetriever) -> None:
    bad_tokens_cfg = tmp_path / "bad_tokens.yaml"
    bad_tokens_cfg.write_text("feature_thresholds:\n  rerank_min_tokens: -1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rerank_min_tokens must be positive"):
        AdaptiveRetrievalRouter(hybrid_retriever=mock_retriever, config_path=bad_tokens_cfg)

    bad_ratio_cfg = tmp_path / "bad_ratio.yaml"
    bad_ratio_cfg.write_text("feature_thresholds:\n  exact_term_ratio_threshold: 1.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exact_term_ratio_threshold must be between 0.0 and 1.0"):
        AdaptiveRetrievalRouter(hybrid_retriever=mock_retriever, config_path=bad_ratio_cfg)

    bad_rss_cfg = tmp_path / "bad_rss.yaml"
    bad_rss_cfg.write_text("resource_budgets:\n  max_process_rss_mb: -100.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_process_rss_mb must be positive"):
        AdaptiveRetrievalRouter(hybrid_retriever=mock_retriever, config_path=bad_rss_cfg)

    bad_lat_cfg = tmp_path / "bad_lat.yaml"
    bad_lat_cfg.write_text("resource_budgets:\n  default_latency_budget_ms: -5.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="default_latency_budget_ms must be positive"):
        AdaptiveRetrievalRouter(hybrid_retriever=mock_retriever, config_path=bad_lat_cfg)

    missing_key_cfg = tmp_path / "missing_key.yaml"
    # Overwrite strategy_defaults with an empty dict via yaml
    missing_key_cfg.write_text("strategy_defaults: {}\n", encoding="utf-8")
    with patch.object(AdaptiveRetrievalRouter, "DEFAULT_CONFIG", {"strategy_defaults": {}}):
        with pytest.raises(ValueError, match="Missing required configuration key"):
            AdaptiveRetrievalRouter(hybrid_retriever=mock_retriever, config_path=missing_key_cfg)


def test_punctuation_only_tokens(router: AdaptiveRetrievalRouter) -> None:
    features = router.extract_features("... ??? ,,,")
    assert features.technical_token_count == 0


def test_reranker_set_to_none_at_execution_time(
    mock_retriever: MockHybridRetriever,
    mock_reranker: MockReranker,
) -> None:
    router = AdaptiveRetrievalRouter(hybrid_retriever=mock_retriever, reranker=mock_reranker)
    query = "How does Apple Silicon MPS accelerate BGE embeddings compared to CPU execution?"

    # Manually remove reranker reference after nomination check
    router.reranker = None
    with patch.object(
        router,
        "decide_strategy",
        return_value=RoutingDecision(
            selected_strategy=RetrievalStrategy.HYBRID_RERANKED,
            initial_strategy=RetrievalStrategy.HYBRID_RERANKED,
            is_fallback=False,
            fallback_reason=None,
            reason="Forced hybrid reranked",
            query_features=router.extract_features(query),
            resource_snapshot=router.check_resources(),
        ),
    ):
        res = router.route_and_retrieve(query)
        assert mock_retriever.retrieve_called is True
        assert len(res.results) > 0


def test_reranker_with_zero_candidates(router: AdaptiveRetrievalRouter, mock_reranker: MockReranker) -> None:
    query = "How does Apple Silicon MPS accelerate BGE embeddings compared to CPU execution?"
    # Mock retrieve to return empty candidate list
    with patch.object(router.hybrid_retriever, "retrieve", return_value=[]):
        res = router.route_and_retrieve(query)
        assert res.strategy == RetrievalStrategy.HYBRID_RERANKED
        assert res.results == []
        assert res.count == 0
        assert mock_reranker.rerank_called is False


def test_virtual_memory_psutil_exception(router: AdaptiveRetrievalRouter) -> None:
    with patch("psutil.virtual_memory", side_effect=RuntimeError("vm error")):
        snapshot = router.check_resources()
        assert snapshot.available_memory_mb is None


def test_routed_result_explicit_rerank_execution_flags(mock_retriever: MockHybridRetriever) -> None:
    """Explicit reranking_requested/reranking_executed flags reflect actual execution cleanly."""
    complex_q = "How does IndexFlatIP similarity scoring differ from bm25_rank weighting in AEG-RAG?"

    # 1. Unloaded reranker under allow_reranker_cold_start=False -> requested=True, executed=False
    cold_reranker = MockReranker(is_loaded=False)
    router_cold = AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        reranker=cold_reranker,
    )
    router_cold.allow_reranker_cold_start = False
    res_cold = router_cold.route_and_retrieve(complex_q)
    assert res_cold.strategy == RetrievalStrategy.HYBRID
    assert res_cold.decision.initial_strategy == RetrievalStrategy.HYBRID_RERANKED
    assert res_cold.decision.skipped_due_to_cold_start is True
    assert res_cold.reranking_requested is True
    assert res_cold.reranking_executed is False
    assert cold_reranker.rerank_called is False

    # 2. Loaded reranker -> requested=True, executed=True
    warm_reranker = MockReranker(is_loaded=True)
    router_warm = AdaptiveRetrievalRouter(
        hybrid_retriever=mock_retriever,
        reranker=warm_reranker,
    )
    router_warm.allow_reranker_cold_start = False
    res_warm = router_warm.route_and_retrieve(complex_q)
    assert res_warm.strategy == RetrievalStrategy.HYBRID_RERANKED
    assert res_warm.reranking_requested is True
    assert res_warm.reranking_executed is True
    assert warm_reranker.rerank_called is True

    # 3. Dynamic reranker=None fallback or empty candidate pool -> executed=False
    with patch.object(router_warm.hybrid_retriever, "retrieve", return_value=[]):
        res_empty = router_warm.route_and_retrieve(complex_q)
        assert res_empty.reranking_requested is True
        assert res_empty.reranking_executed is False
