"""Adaptive Retrieval Router module for AEG-RAG.

Selects an appropriate retrieval strategy (DENSE_ONLY, SPARSE_ONLY, HYBRID, HYBRID_RERANKED)
for each query using transparent, deterministic query feature extraction and lightweight
system resource constraints on Apple Silicon.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import logging
from pathlib import Path
import re
import time
from typing import Any, Optional, Union

import psutil
import yaml

from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class RetrievalStrategy(str, Enum):
    """Supported retrieval strategies for adaptive query routing."""

    DENSE_ONLY = "dense_only"
    SPARSE_ONLY = "sparse_only"
    HYBRID = "hybrid"
    HYBRID_RERANKED = "hybrid_reranked"


@dataclass(frozen=True)
class QueryFeatures:
    """Deterministic structural and lexical features extracted from a query string.

    Attributes:
        raw_query: Original query string.
        char_length: Total character length of the query.
        token_count: Count of whitespace-delimited words.
        technical_token_count: Count of detected technical terms, identifiers, or codes.
        has_code_syntax: True if programming syntax symbols or extensions are present.
        has_version_number: True if version numbers or numeric specs are present.
        has_question_pattern: True if interrogative words or question marks are present.
        exact_term_ratio: Proportion of technical tokens relative to total tokens.
        is_exact_lookup: Heuristic indication that the query favors sparse lexical search.
        is_conceptual: Heuristic indication that the query favors dense semantic search.
    """

    raw_query: str
    char_length: int
    token_count: int
    technical_token_count: int
    has_code_syntax: bool
    has_version_number: bool
    has_question_pattern: bool
    exact_term_ratio: float
    is_exact_lookup: bool
    is_conceptual: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert query features to a dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class ResourceSnapshot:
    """Lightweight snapshot of system and process resource metrics.

    Attributes:
        process_rss_mb: Current process Resident Set Size in megabytes.
        available_memory_mb: System available physical memory in megabytes (if accessible).
        reranker_is_loaded: True if cross-encoder weights are resident in memory.
    """

    process_rss_mb: float
    available_memory_mb: Optional[float] = None
    reranker_is_loaded: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert resource snapshot to a dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class RoutingDecision:
    """Encapsulates the decision made by the adaptive router.

    Attributes:
        selected_strategy: The retrieval strategy selected for execution.
        initial_strategy: Strategy initially nominated prior to resource budget checks.
        is_fallback: True if the selected strategy was downgraded due to resource constraints.
        fallback_reason: Explanation of the downgrade condition, if applicable.
        reason: Human-readable rationale for the routing decision.
        query_features: Feature extraction record for the query.
        resource_snapshot: Resource state record captured during routing.
    """

    selected_strategy: RetrievalStrategy
    initial_strategy: RetrievalStrategy
    is_fallback: bool
    fallback_reason: Optional[str]
    reason: str
    query_features: QueryFeatures
    resource_snapshot: ResourceSnapshot

    @property
    def skipped_due_to_cold_start(self) -> bool:
        """Return True if reranking was skipped specifically to avoid a cold start."""
        return bool(self.fallback_reason and "cold-start loading is disabled" in self.fallback_reason)

    def to_dict(self) -> dict[str, Any]:
        """Convert routing decision to a dictionary representation."""
        return {
            "selected_strategy": self.selected_strategy.value,
            "initial_strategy": self.initial_strategy.value,
            "is_fallback": self.is_fallback,
            "fallback_reason": self.fallback_reason,
            "skipped_due_to_cold_start": self.skipped_due_to_cold_start,
            "reason": self.reason,
            "query_features": self.query_features.to_dict(),
            "resource_snapshot": self.resource_snapshot.to_dict(),
        }


@dataclass(frozen=True)
class RoutedRetrievalResult:
    """Complete structured output from routed query execution.

    Attributes:
        query: User search query string.
        strategy: RetrievalStrategy executed.
        decision: RoutingDecision details.
        results: List of retrieved candidates (VectorSearchResult, BM25SearchResult,
                 HybridSearchResult, or RerankedResult).
        retrieval_latency_ms: Time spent in candidate retrieval in milliseconds.
        rerank_latency_ms: Time spent in cross-encoder reranking in milliseconds.
        total_latency_ms: Total end-to-end routing and retrieval latency in milliseconds.
        model_load_latency_ms: Time spent cold-loading model weights in milliseconds (0.0 if already loaded).
        reranking_requested: True when initial routing nominated HYBRID_RERANKED.
        reranking_executed: True only when cross-encoder rerank() actually ran on candidates.
    """

    query: str
    strategy: RetrievalStrategy
    decision: RoutingDecision
    results: list[Any]
    retrieval_latency_ms: float
    rerank_latency_ms: float
    total_latency_ms: float
    model_load_latency_ms: float = 0.0
    reranking_requested: bool = False
    reranking_executed: bool = False

    @property
    def count(self) -> int:
        """Return the count of retrieved results."""
        return len(self.results)

    def to_dict(self) -> dict[str, Any]:
        """Convert routed retrieval result to a dictionary representation."""
        serialized_results = []
        for r in self.results:
            if hasattr(r, "to_dict") and callable(r.to_dict):
                serialized_results.append(r.to_dict())
            else:
                serialized_results.append(str(r))

        return {
            "query": self.query,
            "strategy": self.strategy.value,
            "decision": self.decision.to_dict(),
            "results": serialized_results,
            "retrieval_latency_ms": self.retrieval_latency_ms,
            "rerank_latency_ms": self.rerank_latency_ms,
            "model_load_latency_ms": self.model_load_latency_ms,
            "reranking_requested": self.reranking_requested,
            "reranking_executed": self.reranking_executed,
            "total_latency_ms": self.total_latency_ms,
            "count": self.count,
        }


class AdaptiveRetrievalRouter:
    """Production rule-based Adaptive Retrieval Router for Apple Silicon.

    Analyzes incoming user queries deterministically using lexical and structural features,
    audits process memory and latency budgets via psutil, and routes execution to
    DENSE_ONLY, SPARSE_ONLY, HYBRID, or HYBRID_RERANKED retrieval.
    """

    # Regex patterns for deterministic feature extraction
    _RE_VERSION = re.compile(r"\b(v?\d+(\.\d+)+[a-z0-9\-]*|\bv\d+\b)\b", re.IGNORECASE)
    _RE_CAMEL_CASE = re.compile(r"\b[a-z]+[A-Z][a-zA-Z0-9]*\b|\b[A-Z][a-z]+[A-Z][a-zA-Z0-9]*\b")
    _RE_FILE_EXT = re.compile(r"\b[\w\-]+\.(py|pdf|cpp|h|hpp|c|json|yaml|yml|txt|dylib|so|md|sh)\b", re.IGNORECASE)
    _RE_CODE_IDENTIFIER = re.compile(r"\b[a-zA-Z0-9]+_[a-zA-Z0-9_]+\b")
    _RE_CODE_SYNTAX = re.compile(r"(\(\)|\[\]|\{\}|->|::|==|!=|<=|>=|\+\+|--|//)")
    _RE_QUESTION_START = re.compile(
        r"^(what|how|why|explain|describe|summarize|compare|difference|"
        r"overview|when|where|who|which|can|does|is|are)\b",
        re.IGNORECASE,
    )

    # Known technical domain terms favoring exact/sparse match
    _KNOWN_TECHNICAL_TERMS = frozenset([
        "faiss", "bm25", "bge", "mps", "cpu", "cuda", "rss", "rrf", "openmp", "libomp",
        "onnx", "api", "pdf", "ram", "ssd", "m4", "m1", "m2", "m3", "c++", "c#", "python",
        "pytorch", "torch", "minilm", "cross-encoder", "indexflatip", "indexflatl2", "kmp_duplicate_lib_ok",
        "tiktoken", "pymupdf", "fitz", "rank-bm25", "sentence-transformers", "apple silicon",
    ])

    DEFAULT_CONFIG: dict[str, Any] = {
        "strategy_defaults": {
            "dense_top_k": 10,
            "sparse_top_k": 10,
            "hybrid_top_k": 5,
            "rerank_candidate_k": 10,
            "final_top_k": 5,
            "rrf_k": 60,
        },
        "feature_thresholds": {
            "exact_term_ratio_threshold": 0.5,
            "rerank_min_tokens": 6,
            "short_query_max_tokens": 3,
        },
        "resource_budgets": {
            "max_process_rss_mb": 2048.0,
            "default_latency_budget_ms": 250.0,
            "min_latency_budget_for_rerank_ms": 60.0,
            "allow_reranker_cold_start": False,
        },
        "policy_flags": {
            "prefer_hybrid_on_ambiguity": True,
        },
    }

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: Optional[CrossEncoderReranker] = None,
        config_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initialize the Adaptive Retrieval Router.

        Args:
            hybrid_retriever: HybridRetriever instance managing dense and sparse stores.
            reranker: Optional CrossEncoderReranker instance for deep scoring.
            config_path: Optional file path to a router YAML configuration file.

        Raises:
            TypeError: If hybrid_retriever or reranker instances are invalid.
            ValueError: If configuration values are out of bounds.
        """
        if not hasattr(hybrid_retriever, "retrieve") or not callable(hybrid_retriever.retrieve):
            raise TypeError(
                "hybrid_retriever must provide callable 'retrieve', 'retrieve_dense', and 'retrieve_sparse'"
            )

        if reranker is not None:
            if not hasattr(reranker, "rerank") or not callable(reranker.rerank):
                raise TypeError("reranker must provide a callable 'rerank' method.")

        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.config_path = Path(config_path) if config_path is not None else None
        self.config = self._load_configuration(self.config_path)

        # Unpack commonly accessed config settings
        strat_cfg = self.config["strategy_defaults"]
        self.dense_top_k: int = strat_cfg["dense_top_k"]
        self.sparse_top_k: int = strat_cfg["sparse_top_k"]
        self.hybrid_top_k: int = strat_cfg["hybrid_top_k"]
        self.rerank_candidate_k: int = strat_cfg["rerank_candidate_k"]
        self.final_top_k: int = strat_cfg["final_top_k"]
        self.rrf_k: int = strat_cfg["rrf_k"]

        feat_cfg = self.config["feature_thresholds"]
        self.exact_term_ratio_threshold: float = float(feat_cfg["exact_term_ratio_threshold"])
        self.rerank_min_tokens: int = int(feat_cfg["rerank_min_tokens"])
        self.short_query_max_tokens: int = int(feat_cfg["short_query_max_tokens"])

        res_cfg = self.config["resource_budgets"]
        self.max_process_rss_mb: float = float(res_cfg["max_process_rss_mb"])
        self.default_latency_budget_ms: float = float(res_cfg["default_latency_budget_ms"])
        self.min_latency_budget_for_rerank_ms: float = float(res_cfg["min_latency_budget_for_rerank_ms"])
        self.allow_reranker_cold_start: bool = bool(res_cfg["allow_reranker_cold_start"])

    def _load_configuration(self, path: Optional[Path]) -> dict[str, Any]:
        """Load and validate configuration from YAML file or fall back to defaults."""
        cfg = dict(self.DEFAULT_CONFIG)

        target_path = path
        if target_path is None:
            default_file = Path("configs/router_config.yaml")
            if default_file.exists():
                target_path = default_file

        if target_path is not None:
            if not target_path.exists():
                logger.warning(f"Config path '{target_path}' does not exist; using built-in defaults.")
                return cfg
            try:
                with open(target_path, "r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f)
                    if isinstance(loaded, dict):
                        # Merge nested dicts safely
                        for section in ["strategy_defaults", "feature_thresholds", "resource_budgets", "policy_flags"]:
                            if section in loaded and isinstance(loaded[section], dict):
                                cfg[section] = {**cfg[section], **loaded[section]}
                    else:
                        logger.warning(f"Config in '{target_path}' is not a dict; using defaults.")
            except Exception as exc:
                logger.error(f"Failed to parse config file '{target_path}': {exc}; using defaults.")

        # Validate bounds
        try:
            for k in ["dense_top_k", "sparse_top_k", "hybrid_top_k", "rerank_candidate_k", "final_top_k", "rrf_k"]:
                val = cfg["strategy_defaults"][k]
                if not isinstance(val, int) or val <= 0:
                    raise ValueError(f"strategy_defaults.{k} must be positive int, got {val}")

            for k in ["rerank_min_tokens", "short_query_max_tokens"]:
                val = cfg["feature_thresholds"][k]
                if not isinstance(val, int) or val <= 0:
                    raise ValueError(f"feature_thresholds.{k} must be positive int, got {val}")

            thresh = cfg["feature_thresholds"]["exact_term_ratio_threshold"]
            if not isinstance(thresh, (int, float)) or not (0.0 <= float(thresh) <= 1.0):
                raise ValueError(f"exact_term_ratio_threshold must be between 0.0 and 1.0, got {thresh}")

            rss_lim = cfg["resource_budgets"]["max_process_rss_mb"]
            if not isinstance(rss_lim, (int, float)) or float(rss_lim) <= 0.0:
                raise ValueError(f"max_process_rss_mb must be positive number, got {rss_lim}")

            lat_lim = cfg["resource_budgets"]["default_latency_budget_ms"]
            if not isinstance(lat_lim, (int, float)) or float(lat_lim) <= 0.0:
                raise ValueError(f"default_latency_budget_ms must be positive number, got {lat_lim}")
        except KeyError as ke:
            raise ValueError(f"Missing required configuration key: {ke}") from ke

        return cfg

    def check_resources(self) -> ResourceSnapshot:
        """Capture a lightweight snapshot of current process RSS and accelerator state.

        Takes < 0.05 ms using psutil process memory inspection.
        """
        rss_mb = 0.0
        try:
            proc = psutil.Process()
            rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
        except Exception as exc:
            logger.warning(f"Could not read process memory info via psutil: {exc}")

        avail_mb: Optional[float] = None
        try:
            avail_mb = psutil.virtual_memory().available / (1024.0 * 1024.0)
        except Exception:
            pass

        reranker_loaded = False
        if self.reranker is not None and hasattr(self.reranker, "is_loaded"):
            reranker_loaded = bool(self.reranker.is_loaded)

        return ResourceSnapshot(
            process_rss_mb=rss_mb,
            available_memory_mb=avail_mb,
            reranker_is_loaded=reranker_loaded,
        )

    def extract_features(self, query: str) -> QueryFeatures:
        """Extract deterministic lexical and structural features from a query string.

        Args:
            query: User search query string.

        Returns:
            QueryFeatures dataclass instance.

        Raises:
            TypeError: If query is not a string.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")

        stripped = query.strip()
        char_len = len(stripped)
        if char_len == 0:
            return QueryFeatures(
                raw_query=query,
                char_length=0,
                token_count=0,
                technical_token_count=0,
                has_code_syntax=False,
                has_version_number=False,
                has_question_pattern=False,
                exact_term_ratio=0.0,
                is_exact_lookup=False,
                is_conceptual=False,
            )

        # Word tokens (delimited by whitespace)
        words = stripped.split()
        word_count = len(words)

        # Feature detectors
        has_code_syntax = bool(self._RE_CODE_SYNTAX.search(stripped))
        has_version = bool(self._RE_VERSION.search(stripped))
        has_question = bool(self._RE_QUESTION_START.search(stripped)) or ("?" in stripped)

        # Count technical terms
        technical_matches = 0
        lowered_query = stripped.lower()

        # Check known multi-word phrases first
        for phrase in ["apple silicon", "kmp_duplicate_lib_ok", "cross-encoder"]:
            if phrase in lowered_query:
                technical_matches += 1

        for w in words:
            w_clean = w.strip(".,;:?!'\"()[]{}")
            w_lower = w_clean.lower()

            if not w_clean:
                continue

            is_tech = (
                w_lower in self._KNOWN_TECHNICAL_TERMS
                or bool(self._RE_VERSION.fullmatch(w_clean))
                or bool(self._RE_CAMEL_CASE.fullmatch(w_clean))
                or bool(self._RE_FILE_EXT.fullmatch(w_clean))
                or bool(self._RE_CODE_IDENTIFIER.fullmatch(w_clean))
            )
            if is_tech:
                technical_matches += 1

        exact_ratio = min(1.0, technical_matches / max(1, word_count))

        # Heuristic classifications
        is_exact = (
            (has_code_syntax or has_version or exact_ratio >= self.exact_term_ratio_threshold)
            and not has_question
        )

        is_conceptual = (
            has_question
            and technical_matches == 0
            and not has_code_syntax
            and not has_version
        )

        return QueryFeatures(
            raw_query=query,
            char_length=char_len,
            token_count=word_count,
            technical_token_count=technical_matches,
            has_code_syntax=has_code_syntax,
            has_version_number=has_version,
            has_question_pattern=has_question,
            exact_term_ratio=exact_ratio,
            is_exact_lookup=is_exact,
            is_conceptual=is_conceptual,
        )

    def decide_strategy(
        self,
        query: str,
        latency_budget_ms: Optional[float] = None,
    ) -> RoutingDecision:
        """Determine the retrieval strategy for a query and evaluate resource constraints.

        Args:
            query: User search query string.
            latency_budget_ms: Optional maximum latency budget in milliseconds.

        Returns:
            RoutingDecision specifying the strategy, fallback status, and reasons.
        """
        features = self.extract_features(query)
        resources = self.check_resources()

        # 1. Handle empty / blank queries
        if features.char_length == 0:
            return RoutingDecision(
                selected_strategy=RetrievalStrategy.SPARSE_ONLY,
                initial_strategy=RetrievalStrategy.SPARSE_ONLY,
                is_fallback=False,
                fallback_reason=None,
                reason="Empty query string; routed to sparse lexical search returning empty results.",
                query_features=features,
                resource_snapshot=resources,
            )

        # 2. Nominate initial strategy based on deterministic query features
        initial_strategy: RetrievalStrategy
        nomination_reason: str

        if features.is_exact_lookup:
            initial_strategy = RetrievalStrategy.SPARSE_ONLY
            nomination_reason = (
                "Exact identifier, version string, or code syntax detected without natural-language question pattern; "
                "routed to BM25 sparse lexical retrieval."
            )
        elif features.is_conceptual:
            initial_strategy = RetrievalStrategy.DENSE_ONLY
            nomination_reason = (
                "Conceptual natural-language question detected without exact technical identifiers; "
                "routed to FAISS dense semantic retrieval."
            )
        elif (
            features.token_count >= self.rerank_min_tokens
            and (features.technical_token_count > 0 or features.has_question_pattern)
            and self.reranker is not None
        ):
            initial_strategy = RetrievalStrategy.HYBRID_RERANKED
            nomination_reason = (
                f"Complex multi-token query ({features.token_count} tokens) combining contextual depth and technical "
                "terms; nominated for hybrid RRF retrieval with cross-encoder reranking."
            )
        else:
            initial_strategy = RetrievalStrategy.HYBRID
            nomination_reason = (
                "Mixed or moderate-complexity query combining technical tokens and semantic phrasing; "
                "routed to hybrid Reciprocal Rank Fusion (FAISS + BM25)."
            )

        # 3. Resource budget evaluation for reranking
        selected_strategy = initial_strategy
        is_fallback = False
        fallback_reason: Optional[str] = None
        final_reason = nomination_reason

        effective_latency_budget = (
            latency_budget_ms if latency_budget_ms is not None else self.default_latency_budget_ms
        )

        if initial_strategy == RetrievalStrategy.HYBRID_RERANKED:
            violations: list[str] = []

            # Check 1: Process RSS memory budget
            if resources.process_rss_mb > self.max_process_rss_mb:
                violations.append(
                    f"Process RSS ({resources.process_rss_mb:.1f} MB) exceeds configured memory budget "
                    f"({self.max_process_rss_mb:.1f} MB)"
                )

            # Check 2: Reranker residency and cold-start permission
            if not resources.reranker_is_loaded and not self.allow_reranker_cold_start:
                violations.append(
                    "Cross-encoder reranker weights are not loaded in memory and cold-start loading is disabled"
                )

            # Check 3: Latency budget constraint
            if effective_latency_budget < self.min_latency_budget_for_rerank_ms:
                violations.append(
                    f"Effective latency budget ({effective_latency_budget:.1f} ms) is less than minimum required for "
                    f"cross-encoder reranking ({self.min_latency_budget_for_rerank_ms:.1f} ms)"
                )

            if violations:
                is_fallback = True
                selected_strategy = RetrievalStrategy.HYBRID
                fallback_reason = "; ".join(violations) + "; downgraded to hybrid retrieval without reranking."
                final_reason = f"{nomination_reason} [FALLBACK: {fallback_reason}]"

        return RoutingDecision(
            selected_strategy=selected_strategy,
            initial_strategy=initial_strategy,
            is_fallback=is_fallback,
            fallback_reason=fallback_reason,
            reason=final_reason,
            query_features=features,
            resource_snapshot=resources,
        )

    def route_and_retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        latency_budget_ms: Optional[float] = None,
    ) -> RoutedRetrievalResult:
        """Route query to the appropriate retrieval backend and return structured results.

        Preserves original metadata, chunk IDs, and backend-specific scoring details.

        Args:
            query: User search query string.
            top_k: Optional maximum number of final results to return.
            latency_budget_ms: Optional latency budget constraint in milliseconds.

        Returns:
            RoutedRetrievalResult containing retrieved items, strategy metadata, and latencies.

        Raises:
            TypeError: If query is not a string.
            ValueError: If top_k or latency_budget_ms are non-positive.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")

        if top_k is not None:
            if not isinstance(top_k, int) or top_k <= 0:
                raise ValueError(f"top_k must be a positive integer, got {top_k}")

        if latency_budget_ms is not None:
            if not isinstance(latency_budget_ms, (int, float)) or float(latency_budget_ms) <= 0.0:
                raise ValueError(f"latency_budget_ms must be a positive number, got {latency_budget_ms}")

        t_start = time.perf_counter()
        decision = self.decide_strategy(query, latency_budget_ms=latency_budget_ms)

        # Handle empty queries cleanly without backend dispatch
        if decision.query_features.char_length == 0:
            elapsed = (time.perf_counter() - t_start) * 1000.0
            return RoutedRetrievalResult(
                query=query,
                strategy=decision.selected_strategy,
                decision=decision,
                results=[],
                retrieval_latency_ms=0.0,
                rerank_latency_ms=0.0,
                model_load_latency_ms=0.0,
                total_latency_ms=elapsed,
            )

        strategy = decision.selected_strategy
        reranking_requested = decision.initial_strategy == RetrievalStrategy.HYBRID_RERANKED
        reranking_executed = False
        retrieval_latency_ms = 0.0
        rerank_latency_ms = 0.0
        model_load_latency_ms = 0.0
        results: list[Any] = []

        if strategy == RetrievalStrategy.DENSE_ONLY:
            k = top_k if top_k is not None else self.dense_top_k
            t0 = time.perf_counter()
            results = self.hybrid_retriever.retrieve_dense(query, top_k=k)
            retrieval_latency_ms = (time.perf_counter() - t0) * 1000.0

        elif strategy == RetrievalStrategy.SPARSE_ONLY:
            k = top_k if top_k is not None else self.sparse_top_k
            t0 = time.perf_counter()
            results = self.hybrid_retriever.retrieve_sparse(query, top_k=k)
            retrieval_latency_ms = (time.perf_counter() - t0) * 1000.0

        elif strategy == RetrievalStrategy.HYBRID:
            k = top_k if top_k is not None else self.hybrid_top_k
            t0 = time.perf_counter()
            results = self.hybrid_retriever.retrieve(
                query,
                final_top_k=k,
                dense_top_k=self.dense_top_k,
                sparse_top_k=self.sparse_top_k,
                rrf_k=self.rrf_k,
            )
            retrieval_latency_ms = (time.perf_counter() - t0) * 1000.0

        elif strategy == RetrievalStrategy.HYBRID_RERANKED:
            # If reranker is unexpectedly None at execution time, fallback dynamically
            if self.reranker is None:
                logger.warning("Strategy was HYBRID_RERANKED but no reranker is configured; executing HYBRID.")
                strategy = RetrievalStrategy.HYBRID
                fallback_msg = "Reranker component unavailable at execution time; downgraded to hybrid."
                decision = RoutingDecision(
                    selected_strategy=RetrievalStrategy.HYBRID,
                    initial_strategy=decision.initial_strategy,
                    is_fallback=True,
                    fallback_reason=fallback_msg,
                    reason=f"{decision.reason} [FALLBACK: {fallback_msg}]",
                    query_features=decision.query_features,
                    resource_snapshot=decision.resource_snapshot,
                )
                k = top_k if top_k is not None else self.hybrid_top_k
                t0 = time.perf_counter()
                results = self.hybrid_retriever.retrieve(query, final_top_k=k)
                retrieval_latency_ms = (time.perf_counter() - t0) * 1000.0
            else:
                # If reranker is unloaded (cold-start explicitly allowed), measure loading separately
                if hasattr(self.reranker, "is_loaded") and not self.reranker.is_loaded:
                    t_load_0 = time.perf_counter()
                    _ = getattr(self.reranker, "model", None)
                    model_load_latency_ms = (time.perf_counter() - t_load_0) * 1000.0

                k_final = top_k if top_k is not None else self.final_top_k
                cand_k = max(k_final, self.rerank_candidate_k)

                # Measure retrieval candidate extraction
                t0 = time.perf_counter()
                candidates = self.hybrid_retriever.retrieve(
                    query,
                    final_top_k=cand_k,
                    dense_top_k=self.dense_top_k,
                    sparse_top_k=self.sparse_top_k,
                    rrf_k=self.rrf_k,
                )
                t1 = time.perf_counter()
                retrieval_latency_ms = (t1 - t0) * 1000.0

                # Measure pure reranking inference
                if candidates:
                    t2 = time.perf_counter()
                    results = self.reranker.rerank(query=query, candidates=candidates, top_k=k_final)
                    rerank_latency_ms = (time.perf_counter() - t2) * 1000.0
                    reranking_executed = True
                else:
                    results = []
                    rerank_latency_ms = 0.0

        total_latency_ms = (time.perf_counter() - t_start) * 1000.0

        logger.debug(
            f"Adaptive routing executed: strategy='{strategy.value}', results={len(results)}, "
            f"retrieval={retrieval_latency_ms:.2f}ms, rerank={rerank_latency_ms:.2f}ms, "
            f"model_load={model_load_latency_ms:.2f}ms, total={total_latency_ms:.2f}ms"
        )

        return RoutedRetrievalResult(
            query=query,
            strategy=strategy,
            decision=decision,
            results=results,
            retrieval_latency_ms=retrieval_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
            model_load_latency_ms=model_load_latency_ms,
            reranking_requested=reranking_requested,
            reranking_executed=reranking_executed,
            total_latency_ms=total_latency_ms,
        )
