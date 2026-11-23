"""Real model smoke test for CrossEncoderReranker on Apple Silicon."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

from src.retrieval.hybrid_retriever import HybridSearchResult  # noqa: E402
from src.retrieval.reranker import CrossEncoderReranker  # noqa: E402


def get_process_memory_mb() -> float:
    """Return process resident set size (RSS) in megabytes."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def run_smoke_test() -> dict:
    print("=" * 70)
    print("AEG-RAG Phase 4E: Real CrossEncoder Model Smoke Test")
    print("=" * 70)
    print(f"Python: {sys.version.split()[0]}")
    print(f"Host PyTorch: {torch.__version__}")
    print(f"MPS Built: {torch.backends.mps.is_built()}")
    print(f"MPS Available: {torch.backends.mps.is_available()}")

    mem_baseline = get_process_memory_mb()
    print(f"Initial Memory RSS: {mem_baseline:.2f} MB")

    query = "How does Apple Silicon accelerate machine learning?"
    test_candidates = [
        HybridSearchResult(
            chunk_id="chunk_highly_relevant",
            score=0.032,
            text=(
                "Apple Silicon M-series chips include the Apple Neural Engine and unified memory. "
                "The Metal Performance Shaders (MPS) backend enables PyTorch and ML frameworks to "
                "accelerate tensor computations locally with high energy efficiency."
            ),
            metadata={"source": "apple_ml.pdf", "page": 3},
            dense_rank=1,
            bm25_rank=1,
            dense_score=0.88,
            bm25_score=3.5,
        ),
        HybridSearchResult(
            chunk_id="chunk_somewhat_relevant",
            score=0.016,
            text=(
                "FAISS provides efficient similarity search and clustering over dense vectors. "
                "It is commonly used for vector retrieval in RAG systems running on CPU."
            ),
            metadata={"source": "faiss_paper.pdf", "page": 1},
            dense_rank=2,
            bm25_rank=None,
            dense_score=0.72,
            bm25_score=None,
        ),
        HybridSearchResult(
            chunk_id="chunk_irrelevant",
            score=0.015,
            text=(
                "The French Revolution was a period of fundamental societal change in France "
                "that began with the Estates General of 1789 and ended with the coup of 18 Brumaire."
            ),
            metadata={"source": "history.pdf", "page": 12},
            dense_rank=None,
            bm25_rank=2,
            dense_score=None,
            bm25_score=1.1,
        ),
    ]

    # 1. Initialize Reranker
    model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker = CrossEncoderReranker(model_name=model_name, batch_size=16)
    target_device = str(reranker.device)
    print(f"Target compute device: '{target_device}'")

    # 2. Measure Model Loading Latency
    print(f"\nLoading '{model_name}'...")
    t_load_start = time.perf_counter()
    try:
        _ = reranker.model
        load_duration = time.perf_counter() - t_load_start
        print(f"Model loaded successfully in {load_duration:.3f}s")
    except Exception as exc:
        print(f"ERROR: Failed to load model on {target_device}: {exc}")
        if target_device == "mps":
            print("Attempting fallback to CPU...")
            reranker = CrossEncoderReranker(model_name=model_name, device="cpu")
            t_load_start = time.perf_counter()
            _ = reranker.model
            load_duration = time.perf_counter() - t_load_start
            target_device = "cpu (fallback)"
            print(f"CPU fallback loaded in {load_duration:.3f}s")
        else:
            raise

    mem_after_load = get_process_memory_mb()
    print(f"Memory RSS after model load: {mem_after_load:.2f} MB (Delta: +{mem_after_load - mem_baseline:.2f} MB)")

    # 3. Token Length Audit for Test Query and Candidates
    print("\n--- Token Length Auditing ---")
    for cand in test_candidates:
        audit = reranker.check_token_length(query, cand.text)
        print(
            f"Chunk '{cand.chunk_id}': {audit.token_count} tokens / max {audit.max_seq_length} "
            f"(exceeds: {audit.exceeds_max})"
        )

    # 4. Measure Inference Latency
    print(f"\n--- Running Cross-Encoder Inference (Batch size: {reranker.batch_size}) ---")
    t_inf_start = time.perf_counter()
    reranked_results = reranker.rerank(query, test_candidates, top_k=3)
    inference_duration = time.perf_counter() - t_inf_start

    print(f"Inference latency for {len(test_candidates)} candidates: {inference_duration * 1000:.2f}ms")
    print(f"Average latency per pair: {(inference_duration / len(test_candidates)) * 1000:.2f}ms")

    mem_after_inf = get_process_memory_mb()
    print(f"Memory RSS after inference: {mem_after_inf:.2f} MB")

    # 5. Numerical and Ranking Verification
    print("\n--- Reranked Candidate Results ---")
    finite_scores = True
    scores = []
    for rank_idx, res in enumerate(reranked_results, start=1):
        is_finite = bool(np.isfinite(res.rerank_score))
        if not is_finite:
            finite_scores = False
        scores.append(res.rerank_score)
        print(
            f"  Rank {rank_idx}: [{res.chunk_id}] "
            f"CrossEncoder Score: {res.rerank_score:+.4f} | RRF Score: {res.rrf_score:.4f}"
        )

    # Check descending order
    descending = all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    print(f"Scores strictly finite: {finite_scores}")
    print(f"Descending score order: {descending}")

    # Verify that highly relevant chunk ranked first
    correct_top = reranked_results[0].chunk_id == "chunk_highly_relevant"
    print(f"Top-1 is highly relevant chunk: {correct_top}")

    # 6. Test Model Unload / Memory Recovery
    reranker.unload_model()
    mem_after_unload = get_process_memory_mb()
    print(f"Memory RSS after model release: {mem_after_unload:.2f} MB")

    telemetry = {
        "model_name": model_name,
        "selected_device": target_device,
        "load_time_seconds": round(load_duration, 4),
        "inference_time_ms": round(inference_duration * 1000, 2),
        "avg_time_per_pair_ms": round((inference_duration / len(test_candidates)) * 1000, 2),
        "candidate_count": len(test_candidates),
        "scores": [round(s, 4) for s in scores],
        "all_scores_finite": finite_scores,
        "descending_order": descending,
        "correct_top_rank": correct_top,
        "baseline_rss_mb": round(mem_baseline, 2),
        "loaded_rss_mb": round(mem_after_load, 2),
        "post_inference_rss_mb": round(mem_after_inf, 2),
        "post_unload_rss_mb": round(mem_after_unload, 2),
    }

    print("\n" + json.dumps(telemetry, indent=2))
    assert finite_scores, "Non-finite scores encountered!"
    assert descending, "Reranked results not in descending order!"
    assert correct_top, "Highly relevant chunk did not rank first!"
    print("\n--> SMOKE TEST COMPLETED SUCCESSFULLY!")
    return telemetry


if __name__ == "__main__":
    run_smoke_test()
