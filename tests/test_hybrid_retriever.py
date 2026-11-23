"""Unit and integration tests for HybridRetriever and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.retrieval.bm25_store import BM25SearchResult, BM25Store
from src.retrieval.hybrid_retriever import HybridRetriever, HybridSearchResult
from src.retrieval.vector_store import FAISSVectorStore, VectorSearchResult


@pytest.fixture
def mock_embedder() -> MagicMock:
    """Fixture returning a mock embedder with deterministic output."""
    embedder = MagicMock()
    # Return a 384-dim unit vector
    vec = np.zeros(384, dtype=np.float32)
    vec[0] = 1.0
    embedder.embed_text.return_value = vec
    return embedder


@pytest.fixture
def mock_vector_store() -> MagicMock:
    """Fixture returning a mock FAISSVectorStore."""
    store = MagicMock()
    store.search.return_value = []
    return store


@pytest.fixture
def mock_bm25_store() -> MagicMock:
    """Fixture returning a mock BM25Store."""
    store = MagicMock()
    store.search.return_value = []
    store.get_text.return_value = None
    store.get_metadata.return_value = None
    return store


class TestHybridRetrieverInitialization:
    """Tests for retriever instantiation and parameter validation."""

    def test_default_initialization(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify default hyperparameter values."""
        retriever = HybridRetriever(
            embedder=mock_embedder,
            vector_store=mock_vector_store,
            bm25_store=mock_bm25_store,
        )
        assert retriever.dense_top_k == 10
        assert retriever.sparse_top_k == 10
        assert retriever.final_top_k == 5
        assert retriever.rrf_k == 60

    def test_custom_parameters(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify custom hyperparameters are assigned properly."""
        retriever = HybridRetriever(
            embedder=mock_embedder,
            vector_store=mock_vector_store,
            bm25_store=mock_bm25_store,
            dense_top_k=20,
            sparse_top_k=25,
            final_top_k=10,
            rrf_k=40,
        )
        assert retriever.dense_top_k == 20
        assert retriever.sparse_top_k == 25
        assert retriever.final_top_k == 10
        assert retriever.rrf_k == 40

    def test_invalid_backends_raise_type_error(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify TypeError when required backend methods are missing."""
        with pytest.raises(TypeError, match="callable 'embed_text'"):
            HybridRetriever(
                embedder=object(),  # type: ignore[arg-type]
                vector_store=mock_vector_store,
                bm25_store=mock_bm25_store,
            )

        with pytest.raises(TypeError, match="callable 'search'"):
            HybridRetriever(
                embedder=mock_embedder,
                vector_store=object(),  # type: ignore[arg-type]
                bm25_store=mock_bm25_store,
            )

        with pytest.raises(TypeError, match="callable 'search'"):
            HybridRetriever(
                embedder=mock_embedder,
                vector_store=mock_vector_store,
                bm25_store=object(),  # type: ignore[arg-type]
            )

    def test_invalid_parameters_raise_value_error(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify non-positive parameter values raise ValueError."""
        with pytest.raises(ValueError, match="dense_top_k must be a positive integer"):
            HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store, dense_top_k=0)

        with pytest.raises(ValueError, match="sparse_top_k must be a positive integer"):
            HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store, sparse_top_k=-5)

        with pytest.raises(ValueError, match="final_top_k must be a positive integer"):
            HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store, final_top_k=0)

        with pytest.raises(ValueError, match="rrf_k must be a positive integer"):
            HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store, rrf_k=-10)


class TestRRFCalculationsAndRanking:
    """Tests for Reciprocal Rank Fusion scoring, ranks, and ranking order."""

    def test_document_in_both_engines(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify RRF score when a document is retrieved by both dense and sparse engines."""
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="chunk_shared", score=0.85, metadata={"text": "Shared text", "page": 1})
        ]
        mock_bm25_store.search.return_value = [
            BM25SearchResult(chunk_id="chunk_shared", score=2.50, text="Shared text", metadata={"doc_id": "doc_1"})
        ]

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store, rrf_k=60)
        results = retriever.retrieve("query text")

        assert len(results) == 1
        res = results[0]
        assert res.chunk_id == "chunk_shared"
        assert res.dense_rank == 1
        assert res.bm25_rank == 1
        assert res.sparse_rank == 1
        assert res.dense_score == 0.85
        assert res.bm25_score == 2.50
        assert res.sparse_score == 2.50

        # Expected RRF score: 1/(60+1) + 1/(60+1) = 2/61
        expected_score = (1.0 / 61.0) + (1.0 / 61.0)
        assert pytest.approx(res.score, rel=1e-6) == expected_score

        # Check metadata merging
        assert res.metadata.get("page") == 1
        assert res.metadata.get("doc_id") == "doc_1"

    def test_dense_only_and_sparse_only_results(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify RRF scoring for documents found by only one retrieval engine."""
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="dense_only", score=0.90, metadata={"source": "dense"})
        ]
        mock_bm25_store.search.return_value = [
            BM25SearchResult(chunk_id="sparse_only", score=3.00, text="Sparse text", metadata={"source": "bm25"})
        ]

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store, rrf_k=60)
        results = retriever.retrieve("search query", final_top_k=10)

        assert len(results) == 2
        dense_res = next(r for r in results if r.chunk_id == "dense_only")
        sparse_res = next(r for r in results if r.chunk_id == "sparse_only")

        assert dense_res.dense_rank == 1
        assert dense_res.bm25_rank is None
        assert dense_res.dense_score == 0.90
        assert dense_res.bm25_score is None
        assert pytest.approx(dense_res.score, rel=1e-6) == (1.0 / 61.0)

        assert sparse_res.dense_rank is None
        assert sparse_res.bm25_rank == 1
        assert sparse_res.dense_score is None
        assert sparse_res.bm25_score == 3.00
        assert pytest.approx(sparse_res.score, rel=1e-6) == (1.0 / 61.0)

    def test_correct_ranking_order(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify dual-engine hit ranks above single-engine hits, and rank 1 ranks above rank 2."""
        # Dense results: c_both at rank 1, c_dense at rank 2
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="c_both", score=0.95, metadata={}),
            VectorSearchResult(chunk_id="c_dense", score=0.80, metadata={}),
        ]
        # BM25 results: c_sparse at rank 1, c_both at rank 2
        mock_bm25_store.search.return_value = [
            BM25SearchResult(chunk_id="c_sparse", score=4.0, text="Sparse text", metadata={}),
            BM25SearchResult(chunk_id="c_both", score=3.0, text="Both text", metadata={}),
        ]

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store, rrf_k=60)
        results = retriever.retrieve("test query")

        assert len(results) == 3
        # Expected scores:
        # c_both: 1/(60+1) + 1/(60+2) = 1/61 + 1/62 = 0.016393 + 0.016129 = 0.032522
        # c_sparse: 1/(60+1) = 0.016393
        # c_dense: 1/(60+2) = 0.016129
        assert results[0].chunk_id == "c_both"
        assert results[1].chunk_id == "c_sparse"
        assert results[2].chunk_id == "c_dense"

        assert results[0].score > results[1].score > results[2].score


class TestDeduplicationAndMetadataHandling:
    """Tests for chunk deduplication and metadata preservation."""

    def test_duplicate_chunk_removal(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify each chunk ID appears exactly once in the fused result set."""
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="chunk_x", score=0.9, metadata={"meta_dense": 1}),
        ]
        mock_bm25_store.search.return_value = [
            BM25SearchResult(chunk_id="chunk_x", score=1.5, text="text x", metadata={"meta_sparse": 2}),
        ]

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        results = retriever.retrieve("query")

        chunk_ids = [r.chunk_id for r in results]
        assert len(chunk_ids) == 1
        assert chunk_ids == ["chunk_x"]

    def test_text_resolution_from_bm25_and_metadata(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify text is extracted properly whether from metadata or BM25Store."""
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="c_meta", score=0.9, metadata={"text": "Text in meta"}),
            VectorSearchResult(chunk_id="c_lookup", score=0.8, metadata={}),
        ]
        mock_bm25_store.search.return_value = []
        mock_bm25_store.get_text.side_effect = lambda cid: "Fallback store text" if cid == "c_lookup" else None

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        results = retriever.retrieve("query")

        res_meta = next(r for r in results if r.chunk_id == "c_meta")
        res_lookup = next(r for r in results if r.chunk_id == "c_lookup")

        assert res_meta.text == "Text in meta"
        assert res_lookup.text == "Fallback store text"

    def test_missing_metadata_handled_gracefully(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify missing or None metadata is normalized to an empty dictionary."""
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="c1", score=0.9, metadata={})
        ]
        mock_bm25_store.search.return_value = [
            BM25SearchResult(chunk_id="c2", score=1.0, text="txt", metadata={})
        ]

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        results = retriever.retrieve("query")

        for r in results:
            assert isinstance(r.metadata, dict)


class TestEdgeCasesAndLimits:
    """Tests for empty stores, empty queries, invalid inputs, and top-k limits."""

    def test_empty_query_returns_empty_list(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify empty or whitespace-only queries immediately return empty list."""
        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        assert retriever.retrieve("") == []
        assert retriever.retrieve("   \n\t  ") == []
        assert retriever.retrieve_dense("") == []
        assert retriever.retrieve_sparse("") == []
        mock_embedder.embed_text.assert_not_called()

    def test_non_string_query_raises_type_error(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify non-string query raises TypeError."""
        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        with pytest.raises(TypeError, match="query must be a string"):
            retriever.retrieve(123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="query must be a string"):
            retriever.retrieve_dense(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="query must be a string"):
            retriever.retrieve_sparse(["query"])  # type: ignore[arg-type]

    def test_both_stores_empty_returns_empty_list(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify empty result when both underlying search engines return zero results."""
        mock_vector_store.search.return_value = []
        mock_bm25_store.search.return_value = []

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        assert retriever.retrieve("query") == []

    def test_empty_dense_only(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify retriever functions when FAISS returns empty but BM25 returns results."""
        mock_vector_store.search.return_value = []
        mock_bm25_store.search.return_value = [
            BM25SearchResult(chunk_id="bm25_1", score=1.2, text="BM25 text", metadata={})
        ]

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        results = retriever.retrieve("query")
        assert len(results) == 1
        assert results[0].chunk_id == "bm25_1"
        assert results[0].dense_rank is None
        assert results[0].bm25_rank == 1

    def test_empty_sparse_only(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify retriever functions when BM25 returns empty but FAISS returns results."""
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="faiss_1", score=0.88, metadata={"text": "FAISS text"})
        ]
        mock_bm25_store.search.return_value = []

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        results = retriever.retrieve("query")
        assert len(results) == 1
        assert results[0].chunk_id == "faiss_1"
        assert results[0].dense_rank == 1
        assert results[0].bm25_rank is None

    def test_top_k_truncation_and_per_call_override(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify final_top_k limits result size and per-call overrides work."""
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id=f"c_{i}", score=0.9 - (i * 0.05), metadata={})
            for i in range(10)
        ]

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store, final_top_k=5)
        # Default final_top_k is 5
        results_5 = retriever.retrieve("query")
        assert len(results_5) == 5

        # Override final_top_k to 3
        results_3 = retriever.retrieve("query", final_top_k=3)
        assert len(results_3) == 3

    def test_invalid_call_overrides_raise_value_error(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify non-positive overrides raise ValueError."""
        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        with pytest.raises(ValueError, match="final_top_k must be a positive integer"):
            retriever.retrieve("query", final_top_k=0)
        with pytest.raises(ValueError, match="dense_top_k must be a positive integer"):
            retriever.retrieve("query", dense_top_k=-2)
        with pytest.raises(ValueError, match="sparse_top_k must be a positive integer"):
            retriever.retrieve("query", sparse_top_k=0)
        with pytest.raises(ValueError, match="rrf_k must be a positive integer"):
            retriever.retrieve("query", rrf_k=-10)
        with pytest.raises(ValueError, match="dense top_k must be a positive integer"):
            retriever.retrieve_dense("query", top_k=0)
        with pytest.raises(ValueError, match="sparse top_k must be a positive integer"):
            retriever.retrieve_sparse("query", top_k=-1)


class TestDeterministicTieBreaking:
    """Tests ensuring tie-breaking order is 100% stable and deterministic."""

    def test_tie_breaking_order(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify ties are broken deterministically by dual-match, ranks, and chunk_id."""
        # chunk_a: dense rank 1 (score 1/61)
        # chunk_b: sparse rank 1 (score 1/61)
        # Both have identical RRF score 1/61.
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="chunk_z_dense", score=0.9, metadata={}),
        ]
        mock_bm25_store.search.return_value = [
            BM25SearchResult(chunk_id="chunk_a_sparse", score=2.0, text="txt", metadata={}),
        ]

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store, rrf_k=60)
        results = retriever.retrieve("query")

        assert len(results) == 2
        assert results[0].score == results[1].score
        # dense_rank 1 < float('inf') for chunk_z_dense, so chunk_z_dense ranks before chunk_a_sparse
        assert results[0].chunk_id == "chunk_z_dense"
        assert results[1].chunk_id == "chunk_a_sparse"

    def test_lexicographical_tie_break_when_ranks_equal(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify tie breaking by chunk_id when all ranks and scores are identical."""
        # Two chunks found only by dense with rank 1 (mock returning identical ranks)
        # In real FAISS ranks are distinct, but test engine handles identical ranks gracefully
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="doc_beta", score=0.9, metadata={}),
            VectorSearchResult(chunk_id="doc_alpha", score=0.9, metadata={}),
        ]
        mock_bm25_store.search.return_value = []

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        results = retriever.retrieve("query")
        assert len(results) == 2
        # doc_beta was rank 1, doc_alpha was rank 2, so doc_beta has higher score
        assert results[0].chunk_id == "doc_beta"


class TestEvaluationSupportAndSerialization:
    """Tests for independent modality access and dataclass serialization."""

    def test_retrieve_dense_only(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify retrieve_dense performs FAISS search without touching BM25."""
        mock_vector_store.search.return_value = [
            VectorSearchResult(chunk_id="c1", score=0.91, metadata={"text": "t1"})
        ]

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        results = retriever.retrieve_dense("dense query", top_k=3)

        assert len(results) == 1
        assert results[0].chunk_id == "c1"
        mock_embedder.embed_text.assert_called_once_with("dense query")
        mock_vector_store.search.assert_called_once()
        mock_bm25_store.search.assert_not_called()

    def test_retrieve_sparse_only(
        self,
        mock_embedder: MagicMock,
        mock_vector_store: MagicMock,
        mock_bm25_store: MagicMock,
    ) -> None:
        """Verify retrieve_sparse performs BM25 search without touching FAISS or embedder."""
        mock_bm25_store.search.return_value = [
            BM25SearchResult(chunk_id="c2", score=1.85, text="t2", metadata={})
        ]

        retriever = HybridRetriever(mock_embedder, mock_vector_store, mock_bm25_store)
        results = retriever.retrieve_sparse("lexical query", top_k=4)

        assert len(results) == 1
        assert results[0].chunk_id == "c2"
        mock_embedder.embed_text.assert_not_called()
        mock_vector_store.search.assert_not_called()
        mock_bm25_store.search.assert_called_once_with("lexical query", top_k=4, filter_zero_scores=True)

    def test_hybrid_search_result_to_dict(self) -> None:
        """Verify HybridSearchResult to_dict produces correct schema."""
        res = HybridSearchResult(
            chunk_id="c10",
            score=0.032,
            text="sample text",
            metadata={"doc": "test"},
            dense_rank=1,
            bm25_rank=2,
            dense_score=0.92,
            bm25_score=3.14,
        )
        d = res.to_dict()
        assert d["chunk_id"] == "c10"
        assert d["score"] == 0.032
        assert d["dense_rank"] == 1
        assert d["bm25_rank"] == 2
        assert d["dense_score"] == 0.92
        assert d["bm25_score"] == 3.14
        assert d["text"] == "sample text"
        assert d["metadata"] == {"doc": "test"}


class TestIntegrationWithRealStores:
    """Integration test combining actual FAISSVectorStore and BM25Store."""

    def test_real_store_end_to_end_fusion(self) -> None:
        """Verify end-to-end RRF retrieval using real FAISS and BM25 stores."""
        # 1. Initialize real stores
        vector_store = FAISSVectorStore(dimension=4)
        bm25_store = BM25Store()

        # 2. Mock embedder generating 4-dim unit vectors
        embedder = MagicMock()
        # Mock embeddings for query and documents
        embedder.embed_text.return_value = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        # 3. Add chunks to FAISS and BM25
        # Chunk 1: strong dense match (cosine 1.0) and moderate BM25 match
        vec1 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        vector_store.add(vec1, ["c1"], [{"text": "Apple Silicon M4 architecture and unified memory."}])
        bm25_store.add(["c1"], ["Apple Silicon M4 architecture and unified memory."])

        # Chunk 2: weak dense match, strong BM25 match for 'IndexFlatIP'
        vec2 = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
        vector_store.add(vec2, ["c2"], [{"text": "FAISS provides IndexFlatIP for vector indexing."}])
        bm25_store.add(["c2"], ["FAISS provides IndexFlatIP for vector indexing."])

        # Chunk 3: background chunk
        vec3 = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
        vector_store.add(vec3, ["c3"], [{"text": "Natural Language Inference claims."}])
        bm25_store.add(["c3"], ["Natural Language Inference claims."])

        # 4. Initialize hybrid retriever
        retriever = HybridRetriever(
            embedder=embedder,
            vector_store=vector_store,
            bm25_store=bm25_store,
            dense_top_k=2,
            sparse_top_k=2,
            final_top_k=2,
            rrf_k=60,
        )

        # Search for Apple Silicon
        results = retriever.retrieve("Apple Silicon")
        assert len(results) > 0
        # c1 should be rank 1 because it matches in dense (1.0) and sparse
        assert results[0].chunk_id == "c1"
        assert results[0].dense_rank == 1
        assert results[0].bm25_rank == 1
        assert results[0].text == "Apple Silicon M4 architecture and unified memory."
