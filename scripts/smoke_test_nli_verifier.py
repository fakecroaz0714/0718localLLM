"""AEG-RAG Phase 7B.3 — Real-Model Smoke Test for Claim-Level NLI Verifier.

Executes standalone smoke tests against the locally cached cross-encoder/nli-distilroberta-base
on Apple Silicon MPS (or CPU fallback), verifying:
1. Dynamic label mapping resolution from model configuration.
2. Cold load latency and resident memory footprint (process RSS observations).
3. Entailment (SUPPORTED), Contradiction (CONTRADICTED), Neutral (NOT_ENOUGH_INFO).
4. Multi-chunk conflicting evidence detection (CONFLICTING_EVIDENCE).
5. Alignment short-circuiting without neural inference.
6. Token budget exceeded rejection (TOKEN_BUDGET_EXCEEDED) without silent truncation.
7. Model unloading and process RSS reduction.

NOTE ON BENCHMARKING AND MEMORY:
- Latency metrics reported here are observational smoke-test readings from single invocations,
  not statistically controlled performance benchmarks. Controlled repeated benchmarks are deferred
  to Phase 8.
- Memory measurements report process Resident Set Size (RSS). Process RSS alone cannot distinguish
  between allocator caching (pymalloc / PyTorch caching allocator), retained runtime allocations
  (shared dynamic libraries, module symbols), and memory leaks.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import psutil
import torch

from src.verification.claim_extractor import AtomicClaim
from src.verification.models import (
    ClaimVerificationVerdict,
    EvidenceAlignment,
    EvidenceAlignmentStatus,
    EvidenceCandidate,
)
from src.verification.nli_verifier import NLIVerifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("smoke_test_nli")


def get_process_rss_mb() -> float:
    """Capture current process resident set size in megabytes."""
    return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)


def run_smoke_test() -> dict[str, Any]:
    """Execute smoke tests on real NLI weights and collect metrics."""
    logger.info("Initializing NLIVerifier smoke test...")
    mem_start = get_process_rss_mb()

    # Determine device
    device_to_use = "mps" if torch.backends.mps.is_available() else "cpu"
    logger.info(f"Using compute device: {device_to_use} (MPS available: {torch.backends.mps.is_available()})")

    verifier = NLIVerifier(
        model_name="cross-encoder/nli-distilroberta-base",
        device=device_to_use,
        batch_size=4,
        entailment_threshold=0.70,
        contradiction_threshold=0.70,
    )

    # 1. Timed Cold Load
    t0_load = time.perf_counter()
    verifier.ensure_loaded()
    load_latency_ms = round((time.perf_counter() - t0_load) * 1000.0, 2)
    mem_after_load = get_process_rss_mb()

    logger.info(
        f"Model loaded in {load_latency_ms} ms. "
        f"RSS: {mem_after_load} MB (Delta: +{round(mem_after_load - mem_start, 2)} MB)"
    )
    logger.info(f"Dynamic label mapping: {verifier.label_mapping}")

    # Test cases
    cases = [
        {
            "id": "case_1_entailment",
            "description": "Clear Entailment -> SUPPORTED",
            "claim": AtomicClaim(
                claim_id="clm_1",
                text="FAISS supports dense vector similarity search.",
                source_citations=["S1"],
                sentence_index=0,
                claim_index=0,
                is_verifiable=True,
                extraction_method="atomic_sentence",
                original_sentence="FAISS supports dense vector similarity search [S1].",
            ),
            "alignment": EvidenceAlignment(
                claim_id="clm_1",
                claim_text="FAISS supports dense vector similarity search.",
                status=EvidenceAlignmentStatus.MATCHED,
                candidates=[
                    EvidenceCandidate(
                        chunk_id="chunk_faiss_1",
                        text=(
                            "FAISS provides efficient similarity search and clustering of dense "
                            "vector embeddings on multi-core CPU and GPU systems with high throughput."
                        ),
                        source_id="S1",
                        retrieval_rank=1,
                    )
                ],
                alignment_method="explicit_citation",
                reason="Aligned via citation [S1].",
            ),
            "expected_verdict": ClaimVerificationVerdict.SUPPORTED,
        },
        {
            "id": "case_2_contradiction",
            "description": "Clear Contradiction -> CONTRADICTED",
            "claim": AtomicClaim(
                claim_id="clm_2",
                text="BM25 is a dense neural embedding model that relies on transformer attention.",
                source_citations=["S2"],
                sentence_index=0,
                claim_index=0,
                is_verifiable=True,
                extraction_method="atomic_sentence",
                original_sentence="BM25 is a dense neural embedding model that relies on transformer attention [S2].",
            ),
            "alignment": EvidenceAlignment(
                claim_id="clm_2",
                claim_text="BM25 is a dense neural embedding model that relies on transformer attention.",
                status=EvidenceAlignmentStatus.MATCHED,
                candidates=[
                    EvidenceCandidate(
                        chunk_id="chunk_bm25_1",
                        text=(
                            "BM25 is a sparse lexical ranking algorithm based on inverted term frequencies "
                            "and document lengths, using probabilistic keyword matching without neural networks."
                        ),
                        source_id="S2",
                        retrieval_rank=1,
                    )
                ],
                alignment_method="explicit_citation",
                reason="Aligned via citation [S2].",
            ),
            "expected_verdict": ClaimVerificationVerdict.CONTRADICTED,
        },
        {
            "id": "case_3_neutral",
            "description": "Neutral / Insufficient Evidence -> NOT_ENOUGH_INFO",
            "claim": AtomicClaim(
                claim_id="clm_3",
                text="BGE-small was trained on a proprietary database licensed from Microsoft.",
                source_citations=["S3"],
                sentence_index=0,
                claim_index=0,
                is_verifiable=True,
                extraction_method="atomic_sentence",
                original_sentence="BGE-small was trained on a proprietary database licensed from Microsoft [S3].",
            ),
            "alignment": EvidenceAlignment(
                claim_id="clm_3",
                claim_text="BGE-small was trained on a proprietary database licensed from Microsoft.",
                status=EvidenceAlignmentStatus.MATCHED,
                candidates=[
                    EvidenceCandidate(
                        chunk_id="chunk_bge_1",
                        text=(
                            "BGE-small-en-v1.5 maps text passages to 384-dimensional dense vectors "
                            "optimized for inner product similarity search."
                        ),
                        source_id="S3",
                        retrieval_rank=1,
                    )
                ],
                alignment_method="explicit_citation",
                reason="Aligned via citation [S3].",
            ),
            "expected_verdict": ClaimVerificationVerdict.NOT_ENOUGH_INFO,
        },
        {
            "id": "case_4_multi_chunk_conflict",
            "description": "Multi-Chunk Conflict (Chunk A entails, Chunk B refutes) -> CONFLICTING_EVIDENCE",
            "claim": AtomicClaim(
                claim_id="clm_4",
                text="FAISS IndexFlatIP computes exact vector inner product similarity.",
                source_citations=["S4", "S5"],
                sentence_index=0,
                claim_index=0,
                is_verifiable=True,
                extraction_method="atomic_sentence",
                original_sentence="FAISS IndexFlatIP computes exact vector inner product similarity [S4, S5].",
            ),
            "alignment": EvidenceAlignment(
                claim_id="clm_4",
                claim_text="FAISS IndexFlatIP computes exact vector inner product similarity.",
                status=EvidenceAlignmentStatus.MATCHED,
                candidates=[
                    EvidenceCandidate(
                        chunk_id="chunk_exact_entail",
                        text=(
                            "FAISS IndexFlatIP computes exact vector inner product "
                            "similarity between dense embeddings."
                        ),
                        source_id="S4",
                        retrieval_rank=1,
                    ),
                    EvidenceCandidate(
                        chunk_id="chunk_exact_contra",
                        text=(
                            "FAISS IndexFlatIP cannot compute exact inner products "
                            "and only performs approximate quantization."
                        ),
                        source_id="S5",
                        retrieval_rank=2,
                    ),
                ],
                alignment_method="explicit_citation",
                reason="Aligned via citations [S4, S5].",
            ),
            "expected_verdict": ClaimVerificationVerdict.CONFLICTING_EVIDENCE,
        },
        {
            "id": "case_5_short_circuit_no_evidence",
            "description": "Empty Local Evidence Pool -> Short-Circuit NOT_ENOUGH_INFO",
            "claim": AtomicClaim(
                claim_id="clm_5",
                text="Quantum annealing accelerates combinatorial optimization.",
                source_citations=[],
                sentence_index=0,
                claim_index=0,
                is_verifiable=True,
                extraction_method="atomic_sentence",
                original_sentence="Quantum annealing accelerates combinatorial optimization.",
            ),
            "alignment": EvidenceAlignment(
                claim_id="clm_5",
                claim_text="Quantum annealing accelerates combinatorial optimization.",
                status=EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE,
                candidates=[],
                reason="No matching evidence chunks exist within the supplied local retrieval pool.",
            ),
            "expected_verdict": ClaimVerificationVerdict.NOT_ENOUGH_INFO,
        },
        # Case 6: Token Budget Exceeded (Rejected without silent truncation)
        {
            "id": "case_6_token_budget_exceeded",
            "description": "Evidence candidate exceeding 512 token budget is rejected with TOKEN_BUDGET_EXCEEDED",
            "claim": AtomicClaim(
                claim_id="clm_6",
                text="The system architecture requires extensive context processing.",
                source_citations=["S1"],
                sentence_index=0,
                claim_index=0,
                is_verifiable=True,
                extraction_method="atomic_sentence",
                original_sentence="The system architecture requires extensive context processing [S1].",
            ),
            "alignment": EvidenceAlignment(
                claim_id="clm_6",
                claim_text="The system architecture requires extensive context processing.",
                status=EvidenceAlignmentStatus.MATCHED,
                candidates=[
                    EvidenceCandidate(
                        chunk_id="chunk_overlength",
                        text="dense neural representations and vector indexing " * 120,
                        source_id="S1",
                    ),
                ],
            ),
            "expected_verdict": ClaimVerificationVerdict.TOKEN_BUDGET_EXCEEDED,
        },
    ]

    case_results = []
    mem_peak = mem_after_load

    for case in cases:
        t0_inf = time.perf_counter()
        res = verifier.verify_claim(case["claim"], case["alignment"])
        inf_duration_ms = round((time.perf_counter() - t0_inf) * 1000.0, 2)
        curr_mem = get_process_rss_mb()
        mem_peak = max(mem_peak, curr_mem)

        match = res.verdict == case["expected_verdict"]
        probs_dict = res.probabilities.to_dict() if res.probabilities else None

        logger.info(
            f"[{case['id']}] Expected: {case['expected_verdict'].value} | "
            f"Actual: {res.verdict.value} | Confidence: {res.confidence} | "
            f"Latency: {inf_duration_ms} ms | Match: {match}"
        )

        case_results.append({
            "test_id": case["id"],
            "description": case["description"],
            "claim_text": case["claim"].text,
            "expected_verdict": case["expected_verdict"].value,
            "actual_verdict": res.verdict.value,
            "confidence": res.confidence,
            "is_short_circuited": res.is_short_circuited,
            "inference_latency_ms": inf_duration_ms,
            "probabilities": probs_dict,
            "reason": res.reason,
            "passed": match,
        })

    label_mapping = dict(verifier.label_mapping)

    # Unload model and measure memory release
    verifier.unload_model()
    mem_post_unload = get_process_rss_mb()
    logger.info(f"Model unloaded. Final process RSS: {mem_post_unload} MB.")

    summary = {
        "model_name": verifier.model_name,
        "device": verifier.device_name,
        "load_latency_ms": load_latency_ms,
        "memory_subsystem_mb": {
            "initial_process_rss_mb": mem_start,
            "post_load_process_rss_mb": mem_after_load,
            "load_rss_delta_mb": round(mem_after_load - mem_start, 2),
            "peak_inference_process_rss_mb": mem_peak,
            "post_unload_process_rss_mb": mem_post_unload,
        },
        "label_mapping": label_mapping,
        "total_test_cases": len(cases),
        "passed_test_cases": sum(1 for c in case_results if c["passed"]),
        "results": case_results,
    }

    return summary


if __name__ == "__main__":
    summary_data = run_smoke_test()
    print("\n" + "=" * 70)
    print("PHASE 7B.3 REAL-MODEL SMOKE TEST SUMMARY")
    print("=" * 70)
    print(json.dumps(summary_data, indent=2))
