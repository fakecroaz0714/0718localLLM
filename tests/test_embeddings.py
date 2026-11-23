"""Unit tests for the BGE embedding module with Apple Silicon MPS support."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from src.retrieval.embeddings import (
    BGEEmbedder,
    TokenCheckResult,
    resolve_device,
)


class MockSentenceTransformer:
    """Mock SentenceTransformer generating deterministic float32 vectors without downloading weights."""

    def __init__(self, dim: int = 384, max_seq_length: int = 512) -> None:
        self._dim = dim
        self.max_seq_length = max_seq_length
        self.tokenizer = None

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        sentences: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        results = []
        for s in sentences:
            if not s or not s.strip():
                vec = np.zeros(self._dim, dtype=np.float32)
            else:
                seed = sum(ord(c) for c in s) % 100000
                rng = np.random.RandomState(seed)
                raw = rng.randn(self._dim).astype(np.float32)
                if normalize_embeddings:
                    norm = np.linalg.norm(raw)
                    vec = raw / (norm + 1e-12)
                else:
                    vec = raw
            results.append(vec)
        return np.array(results, dtype=np.float32)


class MockTokenizer:
    """Mock tokenizer returning token IDs without external downloads."""

    def __init__(self, token_multiplier: int = 1) -> None:
        self.token_multiplier = token_multiplier

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        words = text.split()
        tokens = [101]
        for w in words:
            for _ in range(self.token_multiplier):
                tokens.append(abs(hash(w)) % 30000)
        tokens.append(102)
        return tokens


@pytest.fixture
def mock_embedder() -> BGEEmbedder:
    """Provide a BGEEmbedder instance injected with mock model and tokenizer."""
    mock_model = MockSentenceTransformer(dim=384, max_seq_length=512)
    mock_tok = MockTokenizer()
    return BGEEmbedder(
        model_name="BAAI/bge-small-en-v1.5",
        device="cpu",
        normalize_embeddings=True,
        batch_size=16,
        model=mock_model,
        tokenizer=mock_tok,
    )


class TestDeviceResolution:
    """Tests for device selection and MPS-to-CPU fallback."""

    @patch("torch.backends.mps.is_available", return_value=True)
    def test_mps_selected_when_available(self, _mock_mps: MagicMock) -> None:
        """Verify 'mps' is automatically selected when available on Apple Silicon."""
        device = resolve_device(None)
        assert device == torch.device("mps")

    @patch("torch.backends.mps.is_available", return_value=False)
    def test_cpu_fallback_when_mps_unavailable(self, _mock_mps: MagicMock) -> None:
        """Verify graceful fallback to 'cpu' when MPS is unavailable."""
        device = resolve_device(None)
        assert device == torch.device("cpu")

    @patch("torch.backends.mps.is_available", return_value=False)
    def test_explicit_mps_request_falls_back_to_cpu(self, _mock_mps: MagicMock) -> None:
        """Verify requesting 'mps' when unsupported safely falls back to CPU."""
        device = resolve_device("mps")
        assert device == torch.device("cpu")

    def test_explicit_cpu_request_respected(self) -> None:
        """Verify requesting 'cpu' directly returns CPU device."""
        device = resolve_device("cpu")
        assert device == torch.device("cpu")


class TestEmbeddingOutputShapeAndType:
    """Tests for output vector dimensionality and float32 dtype."""

    def test_single_text_embedding_shape_and_dtype(self, mock_embedder: BGEEmbedder) -> None:
        """Verify single text embedding produces 1D float32 array of shape (384,)."""
        vec = mock_embedder.embed_text("AEG-RAG Apple Silicon retrieval test.")
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (384,)
        assert vec.dtype == np.float32

    def test_batch_embedding_shape_and_dtype(self, mock_embedder: BGEEmbedder) -> None:
        """Verify batch embedding produces 2D float32 array of shape (N, 384)."""
        texts = [
            "Dense retrieval with BGE-small.",
            "Sparse retrieval with BM25Okapi.",
            "Cross-encoder reranking with MiniLM.",
        ]
        matrix = mock_embedder.embed_batch(texts)
        assert isinstance(matrix, np.ndarray)
        assert matrix.shape == (3, 384)
        assert matrix.dtype == np.float32

    def test_empty_batch_returns_empty_2d_array(self, mock_embedder: BGEEmbedder) -> None:
        """Verify empty batch produces shape (0, 384) float32 array."""
        matrix = mock_embedder.embed_batch([])
        assert isinstance(matrix, np.ndarray)
        assert matrix.shape == (0, 384)
        assert matrix.dtype == np.float32


class TestVectorNormalization:
    """Tests for L2 normalization and cosine similarity."""

    def test_normalized_vector_has_unit_norm(self, mock_embedder: BGEEmbedder) -> None:
        """Verify that L2 norm of normalized embedding equals 1.0."""
        vec = mock_embedder.embed_text("Normalization check for unit length.")
        norm = float(np.linalg.norm(vec))
        assert norm == pytest.approx(1.0, rel=1e-5)

    def test_normalized_batch_vectors_have_unit_norm(self, mock_embedder: BGEEmbedder) -> None:
        """Verify each row in normalized batch matrix has unit norm."""
        texts = ["Text Alpha", "Text Beta", "Text Gamma"]
        matrix = mock_embedder.embed_batch(texts)
        norms = np.linalg.norm(matrix, axis=1)
        for n in norms:
            assert float(n) == pytest.approx(1.0, rel=1e-5)

    def test_unnormalized_embeddings_allowed_when_configured(self) -> None:
        """Verify normalize_embeddings=False skips L2 normalization."""
        mock_model = MockSentenceTransformer(dim=384)
        mock_tok = MockTokenizer()
        embedder = BGEEmbedder(
            device="cpu",
            normalize_embeddings=False,
            model=mock_model,
            tokenizer=mock_tok,
        )
        vec = embedder.embed_text("Unnormalized vector test.")
        # Without normalization, random Gaussian in 384 dims has norm ~ sqrt(384) ≈ 19.6
        norm = float(np.linalg.norm(vec))
        assert abs(norm - 1.0) > 1.0


class TestEmptyAndInvalidInputs:
    """Tests handling empty strings, whitespace, and invalid data types."""

    def test_empty_string_returns_zero_vector(self, mock_embedder: BGEEmbedder) -> None:
        """Verify empty string returns a 384-d float32 zero vector."""
        vec = mock_embedder.embed_text("")
        assert vec.shape == (384,)
        assert vec.dtype == np.float32
        assert np.all(vec == 0.0)

    def test_whitespace_only_string_returns_zero_vector(self, mock_embedder: BGEEmbedder) -> None:
        """Verify whitespace string returns float32 zero vector."""
        vec = mock_embedder.embed_text("   \n\t  ")
        assert vec.shape == (384,)
        assert np.all(vec == 0.0)

    def test_batch_with_empty_strings_produces_zero_rows(self, mock_embedder: BGEEmbedder) -> None:
        """Verify empty items in a batch result in zero vectors for those specific rows."""
        texts = ["Valid text", "", "   "]
        matrix = mock_embedder.embed_batch(texts)
        assert matrix.shape == (3, 384)
        # Row 0 should be non-zero and unit norm
        assert float(np.linalg.norm(matrix[0])) == pytest.approx(1.0, rel=1e-5)
        # Row 1 and 2 should be zero
        assert np.all(matrix[1] == 0.0)
        assert np.all(matrix[2] == 0.0)

    def test_single_text_invalid_type_raises_type_error(self, mock_embedder: BGEEmbedder) -> None:
        """Verify non-string input raises TypeError."""
        for invalid in [None, 123, 45.6, ["string"], {"k": "v"}]:
            with pytest.raises(TypeError, match="Expected text to be a string"):
                mock_embedder.embed_text(invalid)  # type: ignore[arg-type]

    def test_batch_invalid_type_raises_type_error(self, mock_embedder: BGEEmbedder) -> None:
        """Verify non-list input or list containing non-string raises TypeError."""
        with pytest.raises(TypeError, match="Expected texts to be a list of strings"):
            mock_embedder.embed_batch("not a list")  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="Element at index 1 is not a string"):
            mock_embedder.embed_batch(["valid", 999])  # type: ignore[list-item]

    def test_invalid_batch_size_raises_value_error(self) -> None:
        """Verify batch_size <= 0 raises ValueError."""
        with pytest.raises(ValueError, match="batch_size must be a positive integer"):
            BGEEmbedder(batch_size=0)
        with pytest.raises(ValueError, match="batch_size must be a positive integer"):
            BGEEmbedder(batch_size=-10)


class TestTokenSequenceLengthAuditing:
    """Tests for token count inspection and sequence length warnings."""

    def test_short_text_within_limits(self, mock_embedder: BGEEmbedder) -> None:
        """Verify short text reports within limits."""
        res = mock_embedder.check_token_length("Short research sentence.")
        assert isinstance(res, TokenCheckResult)
        assert res.max_seq_length == 512
        assert res.exceeds_max is False
        assert res.excess_tokens == 0
        assert res.token_count > 0

    def test_long_text_exceeding_limits_reported(self) -> None:
        """Verify text exceeding 512 tokens reports exceeds_max=True with exact excess."""
        mock_model = MockSentenceTransformer(dim=384, max_seq_length=512)
        # Tokenizer creates 600 tokens
        mock_tok = MockTokenizer(token_multiplier=1)
        embedder = BGEEmbedder(model=mock_model, tokenizer=mock_tok, device="cpu")

        # 550 words -> 552 tokens (including CLS, SEP)
        long_text = " ".join([f"word{i}" for i in range(550)])
        res = embedder.check_token_length(long_text)

        assert res.exceeds_max is True
        assert res.token_count == 552
        assert res.excess_tokens == 40  # 552 - 512

    def test_check_token_length_invalid_type_raises(self, mock_embedder: BGEEmbedder) -> None:
        """Verify non-string input raises TypeError."""
        with pytest.raises(TypeError, match="Expected text to be a string"):
            mock_embedder.check_token_length(None)  # type: ignore[arg-type]


class TestModelLoadingFailureHandling:
    """Tests for error handling during model initialization."""

    @patch("sentence_transformers.SentenceTransformer", side_effect=Exception("Disk read error"))
    def test_sentence_transformer_load_failure_raises_runtime_error(self, _mock_st: MagicMock) -> None:
        """Verify RuntimeError is raised when model weights fail to load."""
        embedder = BGEEmbedder(device="cpu")
        with pytest.raises(RuntimeError, match="Could not load embedding model"):
            _ = embedder.model

    @patch("transformers.AutoTokenizer.from_pretrained", side_effect=Exception("Network error"))
    def test_tokenizer_load_failure_raises_runtime_error(self, _mock_tok: MagicMock) -> None:
        """Verify RuntimeError is raised when tokenizer fails to load."""
        # Model without tokenizer
        mock_model = MockSentenceTransformer(dim=384)
        embedder = BGEEmbedder(model=mock_model, device="cpu")
        with pytest.raises(RuntimeError, match="Could not load tokenizer"):
            _ = embedder.tokenizer
