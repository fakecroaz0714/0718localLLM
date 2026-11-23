"""Evaluation script for AEG-RAG Adaptive Retrieval Router.

Evaluates and compares five retrieval modes on an identical test corpus and query set:
1. Dense-only (FAISS IndexFlatIP)
2. Sparse-only (BM25Okapi)
3. Hybrid (Reciprocal Rank Fusion k=60)
4. Hybrid + Reranking (Cross-Encoder ms-marco-MiniLM-L-6-v2)
5. Adaptive Routing (Rule-based strategy selection with resource awareness)

Features true subprocess memory isolation: each strategy executes in a fresh
subprocess to prevent cumulative resident memory pollution and measure true
cold-start versus warm RSS profiles.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

# Ensure project root is in sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# Enforce offline cache usage
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from src.retrieval.bm25_store import BM25Store  # noqa: E402
from src.retrieval.embeddings import BGEEmbedder  # noqa: E402
from src.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from src.retrieval.reranker import CrossEncoderReranker  # noqa: E402
from src.retrieval.router import (  # noqa: E402
    AdaptiveRetrievalRouter,
    RetrievalStrategy,
)
from src.retrieval.vector_store import FAISSVectorStore  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger("evaluate_router")

JSON_START_MARKER = "__BENCHMARK_JSON_START__"
JSON_END_MARKER = "__BENCHMARK_JSON_END__"


# ---------------------------------------------------------------------------
# Synthetic Benchmark Corpus (Pipeline Validation Only)
# ---------------------------------------------------------------------------

SAMPLE_CORPUS = [
    {
        "chunk_id": "chunk_faiss_01",
        "text": (
            "FAISS provides efficient similarity search over dense vector embeddings. "
            "IndexFlatIP performs exact brute-force inner product search over L2-normalized vectors, "
            "computing exact cosine similarities without quantization error."
        ),
        "metadata": {"doc": "faiss_guide.pdf", "page": 1, "topic": "vector_search"},
    },
    {
        "chunk_id": "chunk_bm25_02",
        "text": (
            "BM25Okapi is a probabilistic lexical ranking algorithm that scores documents based on "
            "term frequency (TF) and inverse document frequency (IDF). The technical tokenizer preserves "
            "acronyms, CamelCase identifiers, and version numbers like v1.5."
        ),
        "metadata": {"doc": "bm25_notes.pdf", "page": 2, "topic": "lexical_search"},
    },
    {
        "chunk_id": "chunk_apple_mps_03",
        "text": (
            "Apple Silicon Metal Performance Shaders (MPS) provide GPU acceleration for machine learning "
            "workloads on macOS. Unified memory allows CPU and GPU to access the same physical RAM without "
            "PCIe transfer overhead, benefiting batch transformer inference."
        ),
        "metadata": {"doc": "apple_silicon_perf.pdf", "page": 5, "topic": "hardware"},
    },
    {
        "chunk_id": "chunk_rrf_04",
        "text": (
            "Reciprocal Rank Fusion (RRF) combines ranked lists from dense vector search and sparse lexical "
            "retrieval using the formula RRF_score(d) = sum(1 / (k + rank(d))). It eliminates score scale "
            "mismatches between unbounded BM25 scores and cosine similarities."
        ),
        "metadata": {"doc": "hybrid_search.pdf", "page": 3, "topic": "hybrid_fusion"},
    },
    {
        "chunk_id": "chunk_cross_encoder_05",
        "text": (
            "Cross-Encoder models like ms-marco-MiniLM-L-6-v2 perform joint cross-attention over query and "
            "document pairs. While offering higher semantic precision than bi-encoders, they incur higher "
            "latency and compute costs, making selective reranking advantageous."
        ),
        "metadata": {"doc": "reranker_eval.pdf", "page": 8, "topic": "reranking"},
    },
    {
        "chunk_id": "chunk_python_openmp_06",
        "text": (
            "OpenMP runtime collisions occur when PyTorch and FAISS bundle separate dynamic libraries "
            "(libomp.dylib) on macOS. Unifying the runtime via a symlink avoids aborts without relying "
            "on unsafe KMP_DUPLICATE_LIB_OK environment overrides."
        ),
        "metadata": {"doc": "openmp_audit.pdf", "page": 4, "topic": "systems"},
    },
]

BENCHMARK_QUERIES = [
    {
        "query": "IndexFlatIP",
        "category": "Exact Technical Identifier",
        "ground_truth_chunks": ["chunk_faiss_01"],
    },
    {
        "query": "BM25Okapi v1.5",
        "category": "Exact Identifier + Version",
        "ground_truth_chunks": ["chunk_bm25_02"],
    },
    {
        "query": "What is the primary benefit of unified memory on Apple Silicon for ML inference?",
        "category": "Conceptual Question",
        "ground_truth_chunks": ["chunk_apple_mps_03"],
    },
    {
        "query": "Explain how cosine similarity search works over dense embeddings",
        "category": "Conceptual Explanation",
        "ground_truth_chunks": ["chunk_faiss_01"],
    },
    {
        "query": "How does FAISS IndexFlatIP perform inner product search?",
        "category": "Mixed Query (Technical + Question)",
        "ground_truth_chunks": ["chunk_faiss_01"],
    },
    {
        "query": "Compare BM25 lexical ranking and Reciprocal Rank Fusion",
        "category": "Mixed Technical Query",
        "ground_truth_chunks": ["chunk_bm25_02", "chunk_rrf_04"],
    },
    {
        "query": (
            "Detailed comparison of Apple Metal Performance Shaders and CPU execution "
            "for cross encoder reranking"
        ),
        "category": "Complex Multi-Token Query",
        "ground_truth_chunks": ["chunk_apple_mps_03", "chunk_cross_encoder_05"],
    },
    {
        "query": (
            "How does Reciprocal Rank Fusion solve the score scale mismatch between "
            "dense vector search and BM25?"
        ),
        "category": "Complex Multi-Token Question",
        "ground_truth_chunks": ["chunk_rrf_04", "chunk_bm25_02"],
    },
]


# ---------------------------------------------------------------------------
# Retrieval Quality Metrics (Recall@k, MRR@k, nDCG@k)
# ---------------------------------------------------------------------------

def calculate_recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Calculate Recall@k for retrieved candidate IDs."""
    if not relevant_ids:
        return 0.0
    top_k_ids = set(retrieved_ids[:k])
    hits = len(top_k_ids.intersection(relevant_ids))
    return hits / float(len(relevant_ids))


def calculate_mrr_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Calculate Mean Reciprocal Rank (MRR@k) for retrieved candidate IDs."""
    if not relevant_ids:
        return 0.0
    rel_set = set(relevant_ids)
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in rel_set:
            return 1.0 / float(rank)
    return 0.0


def calculate_ndcg_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Calculate normalized Discounted Cumulative Gain (nDCG@k) with binary relevance."""
    if not relevant_ids:
        return 0.0
    rel_set = set(relevant_ids)
    dcg = 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        rel = 1.0 if cid in rel_set else 0.0
        dcg += rel / math.log2(rank + 1.0)

    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(len(relevant_ids), k) + 1))
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


# ---------------------------------------------------------------------------
# Dataset Loader Interface
# ---------------------------------------------------------------------------

def load_evaluation_dataset(dataset_path: Optional[str]) -> tuple[list[dict], list[dict], bool]:
    """Load evaluation corpus and queries from a custom file or fall back to synthetic data.

    Returns:
        tuple of (corpus_chunks, query_items, is_synthetic_validation)
    """
    if dataset_path is not None:
        p = Path(dataset_path)
        if not p.exists():
            raise FileNotFoundError(f"Specified dataset path does not exist: {dataset_path}")

        with open(p, "r", encoding="utf-8") as f:
            if p.suffix == ".jsonl":
                lines = [json.loads(line) for line in f if line.strip()]
                # Assuming JSONL contains queries with ground truth
                return SAMPLE_CORPUS, lines, False
            else:
                data = json.load(f)
                corpus = data.get("corpus", SAMPLE_CORPUS)
                queries = data.get("queries", BENCHMARK_QUERIES)
                return corpus, queries, False

    return SAMPLE_CORPUS, BENCHMARK_QUERIES, True


# ---------------------------------------------------------------------------
# Isolated Subprocess Worker Implementation
# ---------------------------------------------------------------------------

def run_isolated_worker(
    strategy_id: str,
    top_k: int,
    iterations: int,
    dataset_path: Optional[str],
) -> None:
    """Execute a single strategy inside a dedicated subprocess with clean memory."""
    proc = psutil.Process()
    initial_rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    corpus, queries, is_synthetic = load_evaluation_dataset(dataset_path)

    # 1. Setup indices and models according to strategy requirements
    t_load_start = time.perf_counter()

    embedder: Optional[BGEEmbedder] = None
    vec_store: Optional[FAISSVectorStore] = None
    bm25_store: Optional[BM25Store] = None
    hybrid_retriever: Optional[HybridRetriever] = None
    reranker: Optional[CrossEncoderReranker] = None
    router: Optional[AdaptiveRetrievalRouter] = None

    texts = [item["text"] for item in corpus]
    chunk_ids = [item["chunk_id"] for item in corpus]
    metadata_list = [dict(item.get("metadata", {})) for item in corpus]
    for idx, item in enumerate(corpus):
        metadata_list[idx]["text"] = item["text"]

    if strategy_id == "sparse_only":
        # Pure lexical: zero neural weights loaded!
        bm25_store = BM25Store()
        bm25_store.add(chunk_ids=chunk_ids, texts=texts, metadata=metadata_list)
        model_load_time_ms = (time.perf_counter() - t_load_start) * 1000.0

    elif strategy_id == "dense_only":
        embedder = BGEEmbedder()
        vec_store = FAISSVectorStore(dimension=embedder.embedding_dim)
        vectors = embedder.embed_batch(texts)
        vec_store.add(embeddings=vectors, chunk_ids=chunk_ids, metadata=metadata_list)
        bm25_store = BM25Store()  # empty stub for interface consistency
        hybrid_retriever = HybridRetriever(
            embedder=embedder,
            vector_store=vec_store,
            bm25_store=bm25_store,
            dense_top_k=top_k,
            sparse_top_k=top_k,
            final_top_k=top_k,
        )
        model_load_time_ms = (time.perf_counter() - t_load_start) * 1000.0

    elif strategy_id in ("hybrid", "hybrid_reranked", "adaptive"):
        embedder = BGEEmbedder()
        vec_store = FAISSVectorStore(dimension=embedder.embedding_dim)
        vectors = embedder.embed_batch(texts)
        vec_store.add(embeddings=vectors, chunk_ids=chunk_ids, metadata=metadata_list)

        bm25_store = BM25Store()
        bm25_store.add(chunk_ids=chunk_ids, texts=texts, metadata=metadata_list)

        hybrid_retriever = HybridRetriever(
            embedder=embedder,
            vector_store=vec_store,
            bm25_store=bm25_store,
            dense_top_k=top_k * 2,
            sparse_top_k=top_k * 2,
            final_top_k=top_k,
        )

        if strategy_id == "hybrid_reranked":
            reranker = CrossEncoderReranker()
            _ = reranker.model  # Preload weights to measure explicit resident footprint
            model_load_time_ms = (time.perf_counter() - t_load_start) * 1000.0
        elif strategy_id == "adaptive":
            reranker = CrossEncoderReranker()  # Unloaded by default
            router = AdaptiveRetrievalRouter(
                hybrid_retriever=hybrid_retriever,
                reranker=reranker,
                config_path="configs/router_config.yaml",
            )
            model_load_time_ms = (time.perf_counter() - t_load_start) * 1000.0
        else:
            model_load_time_ms = (time.perf_counter() - t_load_start) * 1000.0

    rss_after_load_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    peak_rss_mb = rss_after_load_mb

    # 2. Execute query evaluation
    latencies: list[float] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    adaptive_counts: dict[str, int] = {s.value: 0 for s in RetrievalStrategy}

    for q_item in queries:
        query = q_item["query"]
        relevant_chunks = q_item.get("ground_truth_chunks", [])

        for _ in range(iterations):
            t0 = time.perf_counter()
            retrieved_chunks: list[str] = []

            if strategy_id == "sparse_only":
                assert bm25_store is not None
                res = bm25_store.search(query, top_k=top_k, filter_zero_scores=True)
                retrieved_chunks = [r.chunk_id for r in res]
            elif strategy_id == "dense_only":
                assert hybrid_retriever is not None
                res_d = hybrid_retriever.retrieve_dense(query, top_k=top_k)
                retrieved_chunks = [r.chunk_id for r in res_d]
            elif strategy_id == "hybrid":
                assert hybrid_retriever is not None
                res_h = hybrid_retriever.retrieve(query, final_top_k=top_k)
                retrieved_chunks = [r.chunk_id for r in res_h]
            elif strategy_id == "hybrid_reranked":
                assert hybrid_retriever is not None and reranker is not None
                cands = hybrid_retriever.retrieve(query, final_top_k=top_k * 2)
                res_r = reranker.rerank(query, cands, top_k=top_k)
                retrieved_chunks = [r.chunk_id for r in res_r]
            elif strategy_id == "adaptive":
                assert router is not None
                res_a = router.route_and_retrieve(query, top_k=top_k)
                retrieved_chunks = [r.chunk_id for r in res_a.results]
                adaptive_counts[res_a.strategy.value] += 1

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            # Track peak memory during execution
            current_rss = proc.memory_info().rss / (1024.0 * 1024.0)
            if current_rss > peak_rss_mb:
                peak_rss_mb = current_rss

            if relevant_chunks:
                recalls.append(calculate_recall_at_k(retrieved_chunks, relevant_chunks, top_k))
                mrrs.append(calculate_mrr_at_k(retrieved_chunks, relevant_chunks, top_k))
                ndcgs.append(calculate_ndcg_at_k(retrieved_chunks, relevant_chunks, top_k))

    is_reranker_loaded = False
    if reranker is not None and hasattr(reranker, "is_loaded"):
        is_reranker_loaded = bool(reranker.is_loaded)

    output_payload = {
        "strategy_id": strategy_id,
        "initial_rss_mb": initial_rss_mb,
        "rss_after_load_mb": rss_after_load_mb,
        "peak_rss_mb": peak_rss_mb,
        "model_load_time_ms": model_load_time_ms,
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "is_reranker_loaded": is_reranker_loaded,
        "recall_at_k": float(np.mean(recalls)) if recalls else 0.0,
        "mrr_at_k": float(np.mean(mrrs)) if mrrs else 0.0,
        "ndcg_at_k": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "adaptive_counts": adaptive_counts,
        "is_synthetic": is_synthetic,
    }

    # Emit JSON payload cleanly
    sys.stdout.write(f"\n{JSON_START_MARKER}\n")
    sys.stdout.write(json.dumps(output_payload))
    sys.stdout.write(f"\n{JSON_END_MARKER}\n")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Orchestrator Benchmark Harness
# ---------------------------------------------------------------------------

def run_isolated_benchmark(
    top_k: int = 5,
    iterations: int = 3,
    dataset_path: Optional[str] = None,
) -> None:
    """Launch each retrieval strategy in a fresh subprocess and aggregate isolated results."""
    corpus, queries, is_synthetic = load_evaluation_dataset(dataset_path)

    print("=" * 96)
    print("AEG-RAG Phase 5.1 — Isolated Subprocess Retrieval & Resource Benchmark")
    print("=" * 96)
    print("Platform: Apple Silicon (MacBook Air M4, 16 GB Unified Memory)")
    print(f"Corpus size: {len(corpus)} chunks | Benchmark queries: {len(queries)}")
    print(f"Configured top_k: {top_k} | Iterations per query: {iterations}")
    print("Subprocess memory isolation: ENABLED (Fresh process per strategy)")
    if is_synthetic:
        print("\n" + "!" * 96)
        print("[PIPELINE VALIDATION ONLY] Evaluation Dataset: Synthetic test corpus and validation queries.")
        print("Recall@5, MRR@5, and nDCG@5 represent pipeline verification, NOT real-world research evidence.")
        print("!" * 96)
    else:
        print(f"\n[EVALUATION DATASET] Loaded custom dataset: {dataset_path}")
    print("-" * 96)

    strategies_to_test = [
        ("Sparse-Only (BM25)", "sparse_only"),
        ("Dense-Only (FAISS)", "dense_only"),
        ("Hybrid (RRF)", "hybrid"),
        ("Hybrid + Reranking", "hybrid_reranked"),
        ("Adaptive Router", "adaptive"),
    ]

    benchmark_records: list[dict[str, Any]] = []

    for name, strat_id in strategies_to_test:
        print(f"Running isolated subprocess for {name:<22} ...", end="", flush=True)

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-mode", strat_id,
            "--top-k", str(top_k),
            "--iterations", str(iterations),
        ]
        if dataset_path is not None:
            cmd.extend(["--dataset", str(dataset_path)])

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f" FAILED (exit code {res.returncode})")
            print("STDERR:\n", res.stderr)
            continue

        # Extract JSON from stdout
        raw_stdout = res.stdout
        if JSON_START_MARKER in raw_stdout and JSON_END_MARKER in raw_stdout:
            json_part = raw_stdout.split(JSON_START_MARKER)[1].split(JSON_END_MARKER)[0].strip()
            data = json.loads(json_part)
            data["display_name"] = name
            benchmark_records.append(data)
            print(" DONE")
        else:
            print(" FAILED (could not parse worker JSON output)")
            print("STDOUT:\n", raw_stdout)

    # Print comparative results table
    print("\n" + "=" * 108)
    print("ISOLATED RESOURCE CONSUMPTION & LATENCY BENCHMARK TABLE")
    print("=" * 108)
    header = (
        f"{'Strategy':<22} | {'Init RSS':<8} | {'Load RSS':<8} | {'Peak RSS':<8} | "
        f"{'Load(ms)':<8} | {'Inf Mean':<8} | {'Inf P95':<8} | {'Reranker?':<9} | {'Pipeline Rec@5':<14}"
    )
    print(header)
    print("-" * 108)
    for row in benchmark_records:
        loaded_str = "Loaded" if row["is_reranker_loaded"] else "Unloaded"
        print(
            f"{row['display_name']:<22} | "
            f"{row['initial_rss_mb']:>7.1f}M | "
            f"{row['rss_after_load_mb']:>7.1f}M | "
            f"{row['peak_rss_mb']:>7.1f}M | "
            f"{row['model_load_time_ms']:>8.1f} | "
            f"{row['mean_latency_ms']:>8.2f} | "
            f"{row['p95_latency_ms']:>8.2f} | "
            f"{loaded_str:<9} | "
            f"{row['recall_at_k']:>14.3f}"
        )
    print("=" * 108)

    # Strategy breakdown for Adaptive Router
    adaptive_entry = next((r for r in benchmark_records if r["strategy_id"] == "adaptive"), None)
    if adaptive_entry:
        print("\nADAPTIVE ROUTER STRATEGY SELECTION BREAKDOWN:")
        counts = adaptive_entry.get("adaptive_counts", {})
        total_calls = sum(counts.values())
        for s_name, s_count in counts.items():
            pct = (s_count / total_calls * 100.0) if total_calls > 0 else 0.0
            print(f"  - {s_name:<16}: {s_count:>3} calls ({pct:>5.1f}%)")

    # Methodological disclosure
    print("\n" + "#" * 96)
    print("RESEARCH INTEGRITY & METHODOLOGICAL DISCLOSURE:")
    print("1. Subprocess Isolation: Each strategy was executed in an independent Python process.")
    print("   Memory numbers reflect true baseline, post-load, and peak RSS without cumulative drift.")
    print("2. Cold-Start Policy: With allow_reranker_cold_start=false, the Adaptive Router skips")
    print("   the cross-encoder when unloaded, preserving accelerator memory and avoiding cold latency.")
    print("3. Pipeline Validation Caveat: Quality metrics (Recall@5) on synthetic queries demonstrate")
    print("   algorithmic plumbing only; real-world research evaluation requires the domain PDF dataset.")
    print("#" * 96 + "\n")


def main() -> None:
    """CLI entry point for evaluate_router.py."""
    parser = argparse.ArgumentParser(description="AEG-RAG Phase 5.1 Isolated Strategy Benchmark")
    parser.add_argument(
        "--worker-mode", type=str, default=None, help="Internal flag to run as a single-strategy worker"
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved results per query (default: 5)")
    parser.add_argument("--iterations", type=int, default=3, help="Measured repetitions per query (default: 3)")
    parser.add_argument("--dataset", type=str, default=None, help="Path to custom JSON or JSONL evaluation dataset")
    args = parser.parse_args()

    if args.worker_mode is not None:
        run_isolated_worker(
            strategy_id=args.worker_mode,
            top_k=args.top_k,
            iterations=args.iterations,
            dataset_path=args.dataset,
        )
    else:
        run_isolated_benchmark(
            top_k=args.top_k,
            iterations=args.iterations,
            dataset_path=args.dataset,
        )


if __name__ == "__main__":
    main()
