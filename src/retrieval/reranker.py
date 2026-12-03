"""Cross-Encoder reranking module for AEG-RAG.

Implements deep semantic cross-attention over query-document pairs using
ms-marco-MiniLM-L-6-v2 on Apple Silicon (MPS/CPU), with resource-aware
lazy loading, batch inference, token truncation auditing, and deterministic tie-breaking.
"""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import torch

from src.retrieval.embeddings import TokenCheckResult, resolve_device
from src.retrieval.hybrid_retriever import HybridSearchResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RerankedResult:
    """Represents a candidate reranked by a cross-encoder model.

    Attributes:
        chunk_id: Unique identifier of the document chunk.
        rerank_score: Cross-encoder relevance logit/score.
        rrf_score: Original Reciprocal Rank Fusion score from hybrid retrieval.
        text: Text content of the document chunk.
        metadata: Associated source metadata dictionary.
        dense_rank: Original dense retrieval rank, if present.
        bm25_rank: Original sparse lexical retrieval rank, if present.
        dense_score: Original cosine similarity score, if present.
        bm25_score: Original BM25 score, if present.
    """

    chunk_id: str
    rerank_score: float
    rrf_score: float
    text: str
    metadata: dict[str, Any]
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None

    @property
    def score(self) -> float:
        """Uniform alias for rerank_score."""
        return self.rerank_score

    @property
    def sparse_rank(self) -> Optional[int]:
        """Alias for bm25_rank."""
        return self.bm25_rank

    @property
    def sparse_score(self) -> Optional[float]:
        """Alias for bm25_score."""
        return self.bm25_score

    def to_dict(self) -> dict[str, Any]:
        """Convert reranked result to a dictionary representation."""
        return asdict(self)


class CrossEncoderReranker:
    """Production Cross-Encoder reranker using ms-marco-MiniLM-L-6-v2.

    Evaluates (query, text) joint attention representations, scoring relevance
    beyond bi-encoder inner product and lexical term matching.
    """

    DEFAULT_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    DEFAULT_MAX_LENGTH: int = 512
    DEFAULT_BATCH_SIZE: int = 16

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: Optional[str] = None,
    ) -> None:
        """Initialize the cross-encoder reranker with configuration.

        Weights are loaded lazily upon first inference request to conserve unified memory.

        Args:
            model_name: Hugging Face repository or local path for CrossEncoder.
            batch_size: Inference batch size (default: 16).
            max_length: Maximum combined sequence length in tokens (default: 512).
            device: Optional device override ('mps', 'cpu'). Auto-resolves by default.

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If batch_size or max_length is non-positive.
        """
        if not isinstance(model_name, str) or not model_name.strip():
            raise TypeError("model_name must be a non-empty string.")
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}")
        if not isinstance(max_length, int) or max_length <= 0:
            raise ValueError(f"max_length must be a positive integer, got {max_length}")

        self.model_name = model_name.strip()
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = resolve_device(device)

        self._model: Optional[Any] = None
        self._tokenizer: Optional[Any] = None
        self.model_load_latency_ms: float = 0.0

    @property
    def is_loaded(self) -> bool:
        """Return True if model weights are currently resident in memory."""
        return self._model is not None

    @property
    def model(self) -> Any:
        """Lazily load and return the CrossEncoder instance."""
        if self._model is None:
            self._load_model()
        return self._model

    @property
    def tokenizer(self) -> Any:
        """Lazily load and return the model tokenizer instance."""
        if self._tokenizer is None:
            if self._model is not None and hasattr(self._model, "tokenizer"):
                self._tokenizer = self._model.tokenizer
            else:
                self._load_tokenizer()
        return self._tokenizer

    def _load_model(self) -> None:
        """Instantiate CrossEncoder on the configured target device."""
        logger.info(f"Loading CrossEncoder model '{self.model_name}' on device '{self.device}'...")
        start_time = time.perf_counter()
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
                device=str(self.device),
            )
            if hasattr(self._model, "tokenizer"):
                self._tokenizer = self._model.tokenizer
            duration = time.perf_counter() - start_time
            self.model_load_latency_ms = duration * 1000.0
            logger.info(f"Successfully loaded '{self.model_name}' in {duration * 1000:.2f}ms.")
        except Exception as exc:
            logger.error(f"Failed to load CrossEncoder model '{self.model_name}': {exc}")
            raise RuntimeError(f"Could not load CrossEncoder model '{self.model_name}': {exc}") from exc

    def ensure_loaded(self) -> float:
        """Explicitly load the CrossEncoder model into memory if not already resident.

        Returns:
            Model load duration in milliseconds (0.0 if already resident).
        """
        if self.is_loaded:
            return 0.0
        self._load_model()
        return self.model_load_latency_ms

    def _load_tokenizer(self) -> None:
        """Lazily load Hugging Face tokenizer instance for token length audits."""
        try:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        except Exception as exc:
            logger.error(f"Failed to load tokenizer for '{self.model_name}': {exc}")
            raise RuntimeError(f"Could not load tokenizer for '{self.model_name}': {exc}") from exc

    def check_token_length(self, query: str, text: str) -> TokenCheckResult:
        """Audit token count of (query, text) pair against model's sequence capacity.

        Args:
            query: User query string.
            text: Document chunk text string.

        Returns:
            TokenCheckResult with token count and excess status.
        """
        if not isinstance(query, str) or not isinstance(text, str):
            raise TypeError("Both query and text must be strings for token auditing.")

        tokens = self.tokenizer.encode(query, text, add_special_tokens=True)
        count = len(tokens)
        exceeds = count > self.max_length
        excess = max(0, count - self.max_length)

        if exceeds:
            logger.debug(
                f"Pair exceeds sequence limit: {count} > {self.max_length} tokens ({excess} truncated)."
            )

        return TokenCheckResult(
            token_count=count,
            max_seq_length=self.max_length,
            exceeds_max=exceeds,
            excess_tokens=excess,
        )

    def unload_model(self) -> None:
        """Release model weight references and reclaim freed allocator caches.

        Note: Clearing cached accelerator buffers (``empty_cache()``) does not unload
        live referenced Python objects; references must be dropped first.
        """
        if self._model is not None or self._tokenizer is not None:
            logger.info(f"Releasing CrossEncoder model '{self.model_name}' from unified memory...")
            self._model = None
            self._tokenizer = None
            self.model_load_latency_ms = 0.0
            gc.collect()

            if self.device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                try:
                    torch.mps.empty_cache()
                except Exception:
                    pass
            elif self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

            logger.info("CrossEncoder model successfully released.")
        else:
            self.model_load_latency_ms = 0.0

    def rerank(
        self,
        query: str,
        candidates: list[HybridSearchResult],
        top_k: Optional[int] = None,
    ) -> list[RerankedResult]:
        """Rerank candidate chunks by cross-encoder joint relevance score.

        Args:
            query: User search query string.
            candidates: List of candidate results from HybridRetriever.
            top_k: Optional maximum number of reranked candidates to return.

        Returns:
            List of RerankedResult objects sorted in descending order of relevance.

        Raises:
            TypeError: If query or candidates have invalid types.
            ValueError: If top_k is non-positive.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")
        if not query.strip():
            logger.debug("Received empty or whitespace query; returning empty result list.")
            return []

        if not isinstance(candidates, list):
            raise TypeError(f"candidates must be a list, got {type(candidates).__name__}")
        if len(candidates) == 0:
            return []

        if top_k is not None:
            if not isinstance(top_k, int) or top_k <= 0:
                raise ValueError(f"top_k must be a positive integer, got {top_k}")

        # Validate candidate elements without mutating them
        pairs: list[tuple[str, str]] = []
        for idx, cand in enumerate(candidates):
            if not hasattr(cand, "chunk_id") or not hasattr(cand, "text") or not hasattr(cand, "score"):
                raise TypeError(
                    f"Candidate at index {idx} lacks required retrieval attributes (chunk_id, text, score)."
                )
            text_val = str(cand.text) if cand.text is not None else ""
            pairs.append((query, text_val))

        # Perform batched inference
        start_time = time.perf_counter()
        try:
            raw_scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            logger.error(f"Inference failure during cross-encoder reranking: {exc}")
            raise RuntimeError(f"CrossEncoder prediction failed: {exc}") from exc

        duration = time.perf_counter() - start_time
        logger.debug(f"Reranked {len(candidates)} candidates in {duration * 1000:.2f}ms.")

        scores_arr = np.asarray(raw_scores, dtype=np.float32)
        if scores_arr.ndim == 0:
            scores_arr = np.array([float(scores_arr)], dtype=np.float32)

        # Assemble intermediate scored candidates
        scored_records: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            score_val = float(scores_arr[idx])
            scored_records.append(
                {
                    "candidate": cand,
                    "rerank_score": score_val,
                    "rrf_score": float(cand.score),
                    "chunk_id": str(cand.chunk_id),
                }
            )

        # Deterministic sorting:
        # 1. Descending cross-encoder relevance score
        # 2. Descending original RRF score (tie-breaker)
        # 3. Ascending chunk_id (lexicographical stable tie-breaker)
        sorted_records = sorted(
            scored_records,
            key=lambda item: (-item["rerank_score"], -item["rrf_score"], item["chunk_id"]),
        )

        limit = top_k if top_k is not None else len(sorted_records)

        results = [
            RerankedResult(
                chunk_id=item["candidate"].chunk_id,
                rerank_score=item["rerank_score"],
                rrf_score=item["rrf_score"],
                text=item["candidate"].text,
                metadata=dict(getattr(item["candidate"], "metadata", {}) or {}),
                dense_rank=getattr(item["candidate"], "dense_rank", None),
                bm25_rank=getattr(item["candidate"], "bm25_rank", None),
                dense_score=getattr(item["candidate"], "dense_score", None),
                bm25_score=getattr(item["candidate"], "bm25_score", None),
            )
            for item in sorted_records[:limit]
        ]

        return results
