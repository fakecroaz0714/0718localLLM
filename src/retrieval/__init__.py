"""Retrieval modules: dense FAISS, sparse BM25, hybrid fusion, reranking, and adaptive routing."""

from src.retrieval.bm25_store import (
    BM25SearchResult,
    BM25Store,
    technical_tokenize,
)
from src.retrieval.embeddings import (
    BGEEmbedder,
    TokenCheckResult,
    resolve_device,
)
from src.retrieval.hybrid_retriever import (
    HybridRetriever,
    HybridSearchResult,
)
from src.retrieval.reranker import (
    CrossEncoderReranker,
    RerankedResult,
)
from src.retrieval.router import (
    AdaptiveRetrievalRouter,
    QueryFeatures,
    ResourceSnapshot,
    RetrievalStrategy,
    RoutedRetrievalResult,
    RoutingDecision,
)
from src.retrieval.vector_store import (
    FAISSVectorStore,
    VectorSearchResult,
)

__all__ = [
    "BGEEmbedder",
    "TokenCheckResult",
    "resolve_device",
    "FAISSVectorStore",
    "VectorSearchResult",
    "BM25Store",
    "BM25SearchResult",
    "technical_tokenize",
    "HybridRetriever",
    "HybridSearchResult",
    "CrossEncoderReranker",
    "RerankedResult",
    "AdaptiveRetrievalRouter",
    "RetrievalStrategy",
    "RoutingDecision",
    "RoutedRetrievalResult",
    "QueryFeatures",
    "ResourceSnapshot",
]
