"""Unit tests for CrossEncoderReranker with mocked model components."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from src.retrieval.hybrid_retriever import HybridRetriever, HybridSearchResult
from src.retrieval.reranker import CrossEncoderReranker, RerankedResult


def _make_candidate(
    chunk_id: str,
    text: str,
    score: float = 0.03,
    metadata: dict | None = None,
    dense_rank: int | None = 1,
    bm25_rank: int | None = 2,
    dense_score: float | None = 0.85,
    bm25_score: float | None = 2.4,
) -> HybridSearchResult:
    """Helper creating a sample HybridSearchResult candidate."""
    return HybridSearchResult(
        chunk_id=chunk_id,
        score=score,
        text=text,
        metadata=metadata if metadata is not None else {"source": "unit_test"},
        dense_rank=dense_rank,
        bm25_rank=bm25_rank,
        dense_score=dense_score,
        bm25_score=bm25_score,
    )


class TestRerankerInitializationAndConfig:
    """Tests for CrossEncoderReranker initialization and defaults."""

    def test_default_initialization(self) -> None:
        """Verify default configuration and lazy-loading state."""
        reranker = CrossEncoderReranker()
        assert reranker.model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert reranker.batch_size == 16
        assert reranker.max_length == 512
        assert isinstance(reranker.device, torch.device)
        assert reranker.is_loaded is False
        assert reranker._model is None
        assert reranker._tokenizer is None

    def test_custom_initialization(self) -> None:
        """Verify custom hyperparameters are properly assigned."""
        reranker = CrossEncoderReranker(
            model_name="custom/model-path",
            batch_size=8,
            max_length=256,
            device="cpu",
        )
        assert reranker.model_name == "custom/model-path"
        assert reranker.batch_size == 8
        assert reranker.max_length == 256
        assert reranker.device == torch.device("cpu")

    def test_invalid_parameters_raise_errors(self) -> None:
        """Verify TypeError and ValueError on invalid initialization arguments."""
        with pytest.raises(TypeError, match="model_name must be a non-empty string"):
            CrossEncoderReranker(model_name="")
        with pytest.raises(TypeError, match="model_name must be a non-empty string"):
            CrossEncoderReranker(model_name=123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="batch_size must be a positive integer"):
            CrossEncoderReranker(batch_size=0)
        with pytest.raises(ValueError, match="batch_size must be a positive integer"):
            CrossEncoderReranker(batch_size=-4)
        with pytest.raises(ValueError, match="max_length must be a positive integer"):
            CrossEncoderReranker(max_length=0)


class TestRerankerLazyLoadingAndUnloading:
    """Tests for memory-conscious lazy loading and explicit model release."""

    @patch("sentence_transformers.CrossEncoder")
    def test_lazy_loading_triggered_on_access(self, mock_ce_cls: MagicMock) -> None:
        """Verify model weights are only loaded upon first model property access."""
        mock_ce_instance = MagicMock()
        mock_ce_instance.tokenizer = MagicMock()
        mock_ce_cls.return_value = mock_ce_instance

        reranker = CrossEncoderReranker(device="cpu")
        assert reranker.is_loaded is False
        mock_ce_cls.assert_not_called()

        # Access property
        m = reranker.model
        assert m == mock_ce_instance
        assert reranker.is_loaded is True
        mock_ce_cls.assert_called_once_with(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            max_length=512,
            device="cpu",
        )

        # Subsequent access does not reload
        m2 = reranker.model
        assert m2 == mock_ce_instance
        assert mock_ce_cls.call_count == 1

    @patch("sentence_transformers.CrossEncoder")
    def test_unload_model_releases_memory(self, mock_ce_cls: MagicMock) -> None:
        """Verify unload_model releases model and tokenizer references."""
        mock_ce_instance = MagicMock()
        mock_ce_cls.return_value = mock_ce_instance

        reranker = CrossEncoderReranker(device="cpu")
        _ = reranker.model
        assert reranker.is_loaded is True

        reranker.unload_model()
        assert reranker.is_loaded is False
        assert reranker._model is None
        assert reranker._tokenizer is None

    @patch("sentence_transformers.CrossEncoder", side_effect=Exception("Disk read error"))
    def test_model_loading_failure_raises_runtime_error(self, mock_ce_cls: MagicMock) -> None:
        """Verify RuntimeError is raised when underlying model loading fails."""
        reranker = CrossEncoderReranker(device="cpu")
        with pytest.raises(RuntimeError, match="Could not load CrossEncoder model"):
            _ = reranker.model

    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_tokenizer_lazy_loading_directly(self, mock_tok_fn: MagicMock) -> None:
        """Verify accessing tokenizer loads it via transformers when model is not yet loaded."""
        mock_tok_instance = MagicMock()
        mock_tok_fn.return_value = mock_tok_instance

        reranker = CrossEncoderReranker(device="cpu")
        assert reranker._tokenizer is None
        t = reranker.tokenizer
        assert t == mock_tok_instance
        mock_tok_fn.assert_called_once_with("cross-encoder/ms-marco-MiniLM-L-6-v2")

    @patch("transformers.AutoTokenizer.from_pretrained", side_effect=Exception("Tokenizer missing"))
    def test_tokenizer_loading_failure_raises(self, mock_tok_fn: MagicMock) -> None:
        """Verify RuntimeError when AutoTokenizer loading fails."""
        reranker = CrossEncoderReranker(device="cpu")
        with pytest.raises(RuntimeError, match="Could not load tokenizer"):
            _ = reranker.tokenizer

    def test_unload_model_with_mps_device(self) -> None:
        """Verify unload_model runs safely with an MPS target device."""
        reranker = CrossEncoderReranker(device="mps")
        reranker._model = MagicMock()
        reranker.unload_model()
        assert reranker.is_loaded is False


class TestRerankScoringAndRanking:
    """Tests for cross-encoder inference, ordering, and tie-breaking."""

    def test_empty_candidates_returns_empty_list(self) -> None:
        """Verify empty candidate list immediately returns empty list without inference."""
        reranker = CrossEncoderReranker(device="cpu")
        assert reranker.rerank("some query", []) == []

    def test_empty_or_whitespace_query_returns_empty_list(self) -> None:
        """Verify empty query returns empty list without calling model."""
        reranker = CrossEncoderReranker(device="cpu")
        cands = [_make_candidate("c1", "Sample text")]
        assert reranker.rerank("", cands) == []
        assert reranker.rerank("   \n\t  ", cands) == []

    def test_invalid_input_types_raise_type_error(self) -> None:
        """Verify TypeError on invalid query, candidates, or candidate items."""
        reranker = CrossEncoderReranker(device="cpu")
        with pytest.raises(TypeError, match="query must be a string"):
            reranker.rerank(1234, [])  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="candidates must be a list"):
            reranker.rerank("query", "not_a_list")  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="lacks required retrieval attributes"):
            reranker.rerank("query", ["invalid_string"])  # type: ignore[list-item]

    def test_invalid_top_k_raises_value_error(self) -> None:
        """Verify ValueError when non-positive top_k is passed."""
        reranker = CrossEncoderReranker(device="cpu")
        cands = [_make_candidate("c1", "text")]
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            reranker.rerank("query", cands, top_k=0)
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            reranker.rerank("query", cands, top_k=-2)

    def test_single_candidate_reranking(self) -> None:
        """Verify single candidate scoring and field mapping."""
        reranker = CrossEncoderReranker(device="cpu")
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([4.25], dtype=np.float32)
        reranker._model = mock_model

        cand = _make_candidate("c_single", "Single document text", score=0.016, metadata={"p": 1})
        results = reranker.rerank("test query", [cand])

        assert len(results) == 1
        res = results[0]
        assert res.chunk_id == "c_single"
        assert res.rerank_score == pytest.approx(4.25, rel=1e-5)
        assert res.score == pytest.approx(4.25, rel=1e-5)
        assert res.rrf_score == pytest.approx(0.016, rel=1e-5)
        assert res.text == "Single document text"
        assert res.metadata == {"p": 1}
        assert res.dense_rank == 1
        assert res.bm25_rank == 2

        mock_model.predict.assert_called_once_with(
            [("test query", "Single document text")],
            batch_size=16,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    def test_descending_rerank_order(self) -> None:
        """Verify candidates are sorted in descending order of cross-encoder relevance."""
        reranker = CrossEncoderReranker(device="cpu")
        mock_model = MagicMock()
        # Candidate 0 -> score 1.2, Candidate 1 -> score 8.5, Candidate 2 -> score 3.4
        mock_model.predict.return_value = np.array([1.2, 8.5, 3.4], dtype=np.float32)
        reranker._model = mock_model

        cands = [
            _make_candidate("c0", "Text 0", score=0.030),
            _make_candidate("c1", "Text 1", score=0.020),
            _make_candidate("c2", "Text 2", score=0.010),
        ]
        results = reranker.rerank("query", cands)

        assert len(results) == 3
        assert results[0].chunk_id == "c1"  # 8.5
        assert results[1].chunk_id == "c2"  # 3.4
        assert results[2].chunk_id == "c0"  # 1.2
        assert results[0].rerank_score > results[1].rerank_score > results[2].rerank_score

    def test_top_k_limits_result_count(self) -> None:
        """Verify top_k restricts the number of returned reranked results."""
        reranker = CrossEncoderReranker(device="cpu")
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        reranker._model = mock_model

        cands = [_make_candidate(f"c{i}", f"Text {i}") for i in range(4)]
        results = reranker.rerank("query", cands, top_k=2)

        assert len(results) == 2
        assert results[0].chunk_id == "c3"  # 4.0
        assert results[1].chunk_id == "c2"  # 3.0

    def test_deterministic_tie_breaking(self) -> None:
        """Verify ties in rerank score are broken deterministically by rrf_score then chunk_id."""
        reranker = CrossEncoderReranker(device="cpu")
        mock_model = MagicMock()
        # c_beta and c_alpha both score 5.0, but c_beta has higher RRF score
        mock_model.predict.return_value = np.array([5.0, 5.0, 5.0], dtype=np.float32)
        reranker._model = mock_model

        cands = [
            _make_candidate("c_lower_rrf", "Text", score=0.010),
            _make_candidate("c_higher_rrf_b", "Text", score=0.025),
            _make_candidate("c_higher_rrf_a", "Text", score=0.025),
        ]
        results = reranker.rerank("query", cands)

        assert len(results) == 3
        # Both higher RRF chunks rank above lower RRF chunk
        # Between c_higher_rrf_a and c_higher_rrf_b, chunk_id alphabetical decides
        assert results[0].chunk_id == "c_higher_rrf_a"
        assert results[1].chunk_id == "c_higher_rrf_b"
        assert results[2].chunk_id == "c_lower_rrf"

    def test_original_candidate_immutability(self) -> None:
        """Verify input candidate objects are never modified during reranking."""
        reranker = CrossEncoderReranker(device="cpu")
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([2.5], dtype=np.float32)
        reranker._model = mock_model

        original_cand = _make_candidate("c_orig", "Unchanged text", score=0.016, metadata={"key": "val"})
        orig_dict_before = original_cand.to_dict()

        results = reranker.rerank("query", [original_cand])
        assert len(results) == 1
        assert original_cand.to_dict() == orig_dict_before

    def test_prediction_failure_raises_runtime_error(self) -> None:
        """Verify RuntimeError is raised when model.predict encounters an exception."""
        reranker = CrossEncoderReranker(device="cpu")
        mock_model = MagicMock()
        mock_model.predict.side_effect = RuntimeError("CUDA/MPS out of memory")
        reranker._model = mock_model

        cands = [_make_candidate("c1", "text")]
        with pytest.raises(RuntimeError, match="CrossEncoder prediction failed"):
            reranker.rerank("query", cands)


class TestTokenAuditingAndResultDataclass:
    """Tests for token length auditing and RerankedResult helper methods."""

    def test_check_token_length(self) -> None:
        """Verify check_token_length encodes query-text pair and audits limits."""
        reranker = CrossEncoderReranker(max_length=10, device="cpu")
        mock_tokenizer = MagicMock()
        # Mock encoding returning 15 tokens (> 10)
        mock_tokenizer.encode.return_value = list(range(15))
        reranker._tokenizer = mock_tokenizer

        audit = reranker.check_token_length("What is M4?", "Apple Silicon M4 chip architecture.")
        assert audit.token_count == 15
        assert audit.max_seq_length == 10
        assert audit.exceeds_max is True
        assert audit.excess_tokens == 5

    def test_check_token_length_type_error(self) -> None:
        """Verify TypeError on non-string query or text in check_token_length."""
        reranker = CrossEncoderReranker(device="cpu")
        with pytest.raises(TypeError, match="Both query and text must be strings"):
            reranker.check_token_length(123, "text")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Both query and text must be strings"):
            reranker.check_token_length("query", None)  # type: ignore[arg-type]

    def test_reranked_result_to_dict_and_properties(self) -> None:
        """Verify RerankedResult dataclass serialization and property aliases."""
        res = RerankedResult(
            chunk_id="chk_1",
            rerank_score=3.85,
            rrf_score=0.032,
            text="some document content",
            metadata={"doc": "pdf"},
            dense_rank=1,
            bm25_rank=3,
            dense_score=0.91,
            bm25_score=2.1,
        )
        assert res.score == 3.85
        assert res.sparse_rank == 3
        assert res.sparse_score == 2.1

        d = res.to_dict()
        assert d["chunk_id"] == "chk_1"
        assert d["rerank_score"] == 3.85
        assert d["rrf_score"] == 0.032
        assert d["text"] == "some document content"
        assert d["dense_rank"] == 1
        assert d["bm25_rank"] == 3


class TestIntegrationWithHybridRetriever:
    """Tests verifying seamless orchestration between HybridRetriever and CrossEncoderReranker."""

    def test_hybrid_retriever_retrieve_and_rerank(self) -> None:
        """Verify HybridRetriever.retrieve_and_rerank orchestrates retrieval and reranking."""
        mock_embedder = MagicMock()
        mock_embedder.embed_text.return_value = np.zeros(4, dtype=np.float32)

        mock_vs = MagicMock()
        mock_vs.search.return_value = []

        mock_bm25 = MagicMock()
        mock_bm25.search.return_value = []

        hybrid = HybridRetriever(
            embedder=mock_embedder,
            vector_store=mock_vs,
            bm25_store=mock_bm25,
            final_top_k=5,
        )

        mock_reranker = MagicMock()
        expected_output = [
            RerankedResult(
                chunk_id="c_top",
                rerank_score=9.1,
                rrf_score=0.032,
                text="Top result",
                metadata={},
            )
        ]
        mock_reranker.rerank.return_value = expected_output

        # Mock hybrid.retrieve to return 2 sample candidates
        sample_cands = [
            _make_candidate("c1", "Candidate 1", score=0.03),
            _make_candidate("c2", "Candidate 2", score=0.02),
        ]
        with patch.object(hybrid, "retrieve", return_value=sample_cands) as mock_retrieve:
            results = hybrid.retrieve_and_rerank(
                query="Apple Silicon",
                reranker=mock_reranker,
                final_top_k=1,
                candidate_top_k=10,
            )

            mock_retrieve.assert_called_once_with(
                query="Apple Silicon",
                final_top_k=10,
                dense_top_k=None,
                sparse_top_k=None,
                rrf_k=None,
            )
            mock_reranker.rerank.assert_called_once_with(
                query="Apple Silicon",
                candidates=sample_cands,
                top_k=1,
            )
            assert results == expected_output

    def test_retrieve_and_rerank_invalid_reranker_raises(self) -> None:
        """Verify TypeError when invalid reranker is passed to retrieve_and_rerank."""
        hybrid = HybridRetriever(
            embedder=MagicMock(),
            vector_store=MagicMock(),
            bm25_store=MagicMock(),
        )
        with pytest.raises(TypeError, match="callable 'rerank'"):
            hybrid.retrieve_and_rerank("query", reranker="not_a_reranker")
