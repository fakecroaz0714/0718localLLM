"""Hybrid retrieval module combining FAISS dense vector search and BM25 sparse lexical search.

Implements Reciprocal Rank Fusion (RRF) to combine semantic embedding retrieval and keyword
token retrieval into a unified document ranking with deterministic tie-breaking.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Optional

from src.retrieval.bm25_store import BM25SearchResult, BM25Store
from src.retrieval.embeddings import BGEEmbedder
from src.retrieval.vector_store import FAISSVectorStore, VectorSearchResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HybridSearchResult:
    """Represents a fused retrieval result from Reciprocal Rank Fusion.

    Attributes:
        chunk_id: Unique identifier of the retrieved document chunk.
        score: Reciprocal Rank Fusion (RRF) score.
        text: Text content of the retrieved chunk.
        metadata: Associated source metadata dictionary.
        dense_rank: 1-based rank in FAISS dense retrieval (None if absent).
        bm25_rank: 1-based rank in BM25 lexical retrieval (None if absent).
        dense_score: Original cosine similarity score from FAISS (None if absent).
        bm25_score: Original lexical score from BM25 (None if absent).
    """

    chunk_id: str
    score: float
    text: str
    metadata: dict[str, Any]
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None

    @property
    def sparse_rank(self) -> Optional[int]:
        """Alias for bm25_rank."""
        return self.bm25_rank

    @property
    def sparse_score(self) -> Optional[float]:
        """Alias for bm25_score."""
        return self.bm25_score

    def to_dict(self) -> dict[str, Any]:
        """Convert hybrid search result to a dictionary representation."""
        return asdict(self)


class HybridRetriever:
    """Production hybrid retrieval engine combining FAISS dense search and BM25 lexical search.

    Uses Reciprocal Rank Fusion (RRF):
        RRF(d) = sum_{m in M} (1 / (k + rank_m(d)))
    where M is the set of retrieval systems, rank_m(d) is 1-based, and k defaults to 60.
    """

    def __init__(
        self,
        embedder: BGEEmbedder,
        vector_store: FAISSVectorStore,
        bm25_store: BM25Store,
        dense_top_k: int = 10,
        sparse_top_k: int = 10,
        final_top_k: int = 5,
        rrf_k: int = 60,
    ) -> None:
        """Initialize the hybrid retriever with dense and sparse backends.

        Args:
            embedder: BGE embedding generator instance.
            vector_store: FAISS vector store instance.
            bm25_store: BM25 lexical store instance.
            dense_top_k: Default number of candidates to retrieve from FAISS (default: 10).
            sparse_top_k: Default number of candidates to retrieve from BM25 (default: 10).
            final_top_k: Default number of fused candidates to return (default: 5).
            rrf_k: Reciprocal Rank Fusion smoothing constant (default: 60).

        Raises:
            TypeError: If stores or embedder are invalid types.
            ValueError: If top_k or rrf_k parameters are non-positive.
        """
        if not hasattr(embedder, "embed_text") or not callable(embedder.embed_text):
            raise TypeError("embedder must provide a callable 'embed_text' method.")
        if not hasattr(vector_store, "search") or not callable(vector_store.search):
            raise TypeError("vector_store must provide a callable 'search' method.")
        if not hasattr(bm25_store, "search") or not callable(bm25_store.search):
            raise TypeError("bm25_store must provide a callable 'search' method.")

        for name, val in [
            ("dense_top_k", dense_top_k),
            ("sparse_top_k", sparse_top_k),
            ("final_top_k", final_top_k),
            ("rrf_k", rrf_k),
        ]:
            if not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val}")

        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.final_top_k = final_top_k
        self.rrf_k = rrf_k

    def retrieve_dense(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[VectorSearchResult]:
        """Perform FAISS-only dense retrieval for a query string.

        Args:
            query: User search query string.
            top_k: Optional override for candidate count (defaults to self.dense_top_k).

        Returns:
            List of VectorSearchResult objects from FAISS.

        Raises:
            TypeError: If query is not a string.
            ValueError: If top_k is non-positive.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")
        if not query.strip():
            return []

        k = top_k if top_k is not None else self.dense_top_k
        if not isinstance(k, int) or k <= 0:
            raise ValueError(f"dense top_k must be a positive integer, got {k}")

        query_vec = self.embedder.embed_text(query)
        return self.vector_store.search(query_vec, top_k=k)

    def retrieve_sparse(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[BM25SearchResult]:
        """Perform BM25-only sparse lexical retrieval for a query string.

        Args:
            query: User search query string.
            top_k: Optional override for candidate count (defaults to self.sparse_top_k).

        Returns:
            List of BM25SearchResult objects from BM25.

        Raises:
            TypeError: If query is not a string.
            ValueError: If top_k is non-positive.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")
        if not query.strip():
            return []

        k = top_k if top_k is not None else self.sparse_top_k
        if not isinstance(k, int) or k <= 0:
            raise ValueError(f"sparse top_k must be a positive integer, got {k}")

        return self.bm25_store.search(query, top_k=k, filter_zero_scores=True)

    def retrieve(
        self,
        query: str,
        final_top_k: Optional[int] = None,
        dense_top_k: Optional[int] = None,
        sparse_top_k: Optional[int] = None,
        rrf_k: Optional[int] = None,
    ) -> list[HybridSearchResult]:
        """Retrieve and fuse candidates using Reciprocal Rank Fusion (RRF).

        Args:
            query: User search query string.
            final_top_k: Maximum number of fused results to return.
            dense_top_k: Number of dense candidates to pull from FAISS.
            sparse_top_k: Number of lexical candidates to pull from BM25.
            rrf_k: Smoothing constant k for RRF formula sum(1 / (k + rank)).

        Returns:
            List of HybridSearchResult objects sorted by descending RRF score.

        Raises:
            TypeError: If query is not a string.
            ValueError: If any top_k or rrf_k argument is non-positive.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")
        if not query.strip():
            return []

        k_dense = dense_top_k if dense_top_k is not None else self.dense_top_k
        k_sparse = sparse_top_k if sparse_top_k is not None else self.sparse_top_k
        k_final = final_top_k if final_top_k is not None else self.final_top_k
        c_rrf = rrf_k if rrf_k is not None else self.rrf_k

        for name, val in [
            ("dense_top_k", k_dense),
            ("sparse_top_k", k_sparse),
            ("final_top_k", k_final),
            ("rrf_k", c_rrf),
        ]:
            if not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val}")

        # 1. Retrieve candidates independently
        dense_results = self.retrieve_dense(query, top_k=k_dense)
        sparse_results = self.retrieve_sparse(query, top_k=k_sparse)

        if not dense_results and not sparse_results:
            logger.debug("Both dense and sparse retrieval returned zero results.")
            return []

        # 2. Reciprocal Rank Fusion mapping
        fused: dict[str, dict[str, Any]] = {}

        # Process dense results (1-based ranking)
        for rank_idx, d_res in enumerate(dense_results, start=1):
            cid = d_res.chunk_id
            rrf_contribution = 1.0 / (c_rrf + rank_idx)
            text_val = (
                d_res.metadata.get("text", "")
                or (self.bm25_store.get_text(cid) or "")
            )
            fused[cid] = {
                "chunk_id": cid,
                "score": rrf_contribution,
                "dense_rank": rank_idx,
                "sparse_rank": None,
                "dense_score": d_res.score,
                "sparse_score": None,
                "text": text_val,
                "metadata": dict(d_res.metadata or {}),
            }

        # Process sparse results (1-based ranking)
        for rank_idx, s_res in enumerate(sparse_results, start=1):
            cid = s_res.chunk_id
            rrf_contribution = 1.0 / (c_rrf + rank_idx)

            if cid in fused:
                fused[cid]["score"] += rrf_contribution
                fused[cid]["sparse_rank"] = rank_idx
                fused[cid]["sparse_score"] = s_res.score
                if not fused[cid]["text"] and s_res.text:
                    fused[cid]["text"] = s_res.text
                # Merge any metadata fields from BM25 not already present
                for k, v in (s_res.metadata or {}).items():
                    if k not in fused[cid]["metadata"]:
                        fused[cid]["metadata"][k] = v
            else:
                text_val = s_res.text or (self.bm25_store.get_text(cid) or "")
                fused[cid] = {
                    "chunk_id": cid,
                    "score": rrf_contribution,
                    "dense_rank": None,
                    "sparse_rank": rank_idx,
                    "dense_score": None,
                    "sparse_score": s_res.score,
                    "text": text_val,
                    "metadata": dict(s_res.metadata or {}),
                }

        # 3. Deterministic sort:
        #    Primary: descending RRF score
        #    Secondary: dual-match preference (matches in both systems rank above single-system matches)
        #    Tertiary: best dense rank
        #    Quaternary: best sparse rank
        #    Quinary: chunk_id alphabetical ascending
        sorted_candidates = sorted(
            fused.values(),
            key=lambda item: (
                -item["score"],
                0 if (item["dense_rank"] is not None and item["sparse_rank"] is not None) else 1,
                item["dense_rank"] if item["dense_rank"] is not None else float("inf"),
                item["sparse_rank"] if item["sparse_rank"] is not None else float("inf"),
                item["chunk_id"],
            ),
        )

        # 4. Truncate to final_top_k and wrap into HybridSearchResult
        results = [
            HybridSearchResult(
                chunk_id=item["chunk_id"],
                score=float(item["score"]),
                text=item["text"],
                metadata=item["metadata"],
                dense_rank=item["dense_rank"],
                bm25_rank=item["sparse_rank"],
                dense_score=item["dense_score"],
                bm25_score=item["sparse_score"],
            )
            for item in sorted_candidates[:k_final]
        ]

        logger.debug(
            f"Hybrid retrieval finished: {len(dense_results)} dense, {len(sparse_results)} sparse "
            f"-> {len(results)} fused results."
        )
        return results

    def retrieve_and_rerank(
        self,
        query: str,
        reranker: Any,
        final_top_k: Optional[int] = None,
        candidate_top_k: Optional[int] = None,
        dense_top_k: Optional[int] = None,
        sparse_top_k: Optional[int] = None,
        rrf_k: Optional[int] = None,
    ) -> list[Any]:
        """Perform hybrid RRF retrieval followed by cross-encoder reranking.

        Args:
            query: User search query string.
            reranker: CrossEncoderReranker instance with a callable 'rerank' method.
            final_top_k: Maximum number of final reranked results to return.
            candidate_top_k: Number of hybrid candidates to feed into the reranker.
            dense_top_k: Dense retrieval candidate limit override.
            sparse_top_k: Sparse retrieval candidate limit override.
            rrf_k: RRF smoothing constant override.

        Returns:
            List of RerankedResult objects sorted by cross-encoder relevance.

        Raises:
            TypeError: If reranker lacks a callable 'rerank' method.
        """
        if not hasattr(reranker, "rerank") or not callable(reranker.rerank):
            raise TypeError("reranker must provide a callable 'rerank' method.")

        cand_k = candidate_top_k if candidate_top_k is not None else self.final_top_k
        candidates = self.retrieve(
            query=query,
            final_top_k=cand_k,
            dense_top_k=dense_top_k,
            sparse_top_k=sparse_top_k,
            rrf_k=rrf_k,
        )

        return reranker.rerank(query=query, candidates=candidates, top_k=final_top_k)
