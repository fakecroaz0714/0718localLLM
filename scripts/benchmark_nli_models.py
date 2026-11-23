"""AEG-RAG Phase 7B.1 — Standalone Cross-Encoder NLI Model Benchmark.

Evaluates cross-encoder/nli-deberta-v3-small vs cross-encoder/nli-distilroberta-base
on Apple Silicon M4 under isolated subprocess conditions, measuring:
1. Dynamic label mapping resolution (contradiction, entailment, neutral).
2. Disk cache footprint vs loaded resident unified memory.
3. Cold model loading latency (CPU and MPS).
4. Inference latency across batch sizes 1, 4, 8, 16 (median, mean, p95).
5. Detailed memory lifecycle (initial RSS, post-load, peak inference, post-unload).
6. NLI classification correctness on a representative smoke-test suite.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np
import psutil
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("benchmark_nli")

# Models to benchmark
BENCHMARK_MODELS = [
    "cross-encoder/nli-deberta-v3-small",
    "cross-encoder/nli-distilroberta-base",
]

# Evaluation devices to benchmark
EVAL_DEVICES = ["cpu", "mps"]

# Batch sizes to benchmark
BATCH_SIZES = [1, 4, 8, 16]

# Representative smoke test dataset covering diverse RAG verification phenomena
# Premise = Retrieved Evidence, Hypothesis = Extracted Claim
SMOKE_TEST_CASES = [
    {
        "test_id": "smoke_01_clear_entailment",
        "category": "Clear Entailment",
        "premise": (
            "FAISS provides efficient similarity search and clustering of dense vector "
            "embeddings on multi-core systems with high throughput."
        ),
        "hypothesis": "FAISS supports dense vector similarity search.",
        "expected_label": "entailment",
    },
    {
        "test_id": "smoke_02_clear_contradiction",
        "category": "Clear Contradiction",
        "premise": (
            "BM25 is a sparse lexical ranking algorithm based on inverted term frequencies "
            "and document lengths."
        ),
        "hypothesis": "BM25 is a dense neural embedding model that relies on transformer attention.",
        "expected_label": "contradiction",
    },
    {
        "test_id": "smoke_03_neutral",
        "category": "Neutral / Unstated",
        "premise": (
            "BGE-small-en-v1.5 maps text passages to 384-dimensional dense vectors "
            "optimized for cosine similarity."
        ),
        "hypothesis": "BGE-small was trained on a private proprietary database licensed from Microsoft.",
        "expected_label": "neutral",
    },
    {
        "test_id": "smoke_04_numerical_mismatch",
        "category": "Numerical Mismatch",
        "premise": (
            "The hybrid retrieval router achieves an average end-to-end latency of "
            "42.5 milliseconds on Apple Silicon."
        ),
        "hypothesis": (
            "The hybrid retrieval router achieves an average end-to-end latency of "
            "12.0 milliseconds on Apple Silicon."
        ),
        "expected_label": "contradiction",
    },
    {
        "test_id": "smoke_05_negation",
        "category": "Negation",
        "premise": (
            "Apple Silicon unified memory architecture eliminates explicit PCIe data copies "
            "between the CPU and the GPU."
        ),
        "hypothesis": "Apple Silicon unified memory requires explicit PCIe data copying between the CPU and GPU.",
        "expected_label": "contradiction",
    },
    {
        "test_id": "smoke_06_technical_terminology",
        "category": "Technical Terminology",
        "premise": (
            "IndexFlatIP performs exact brute-force inner product calculation across all "
            "stored vectors without vector quantization."
        ),
        "hypothesis": "IndexFlatIP does not apply vector quantization to stored embeddings.",
        "expected_label": "entailment",
    },
    {
        "test_id": "smoke_07_joint_support",
        "category": "Multi-Chunk Joint Support",
        "premise": (
            "FAISS IndexFlatIP computes exact inner products. When vectors are L2-normalized, "
            "the inner product is mathematically identical to cosine similarity."
        ),
        "hypothesis": "FAISS IndexFlatIP computes cosine similarity when input vectors are L2-normalized.",
        "expected_label": "entailment",
    },
]

# 16 distinct domain premise-hypothesis pairs for batched throughput and latency benchmarking
BATCH_BENCHMARK_PAIRS = [
    (
        "FAISS IndexFlatIP executes exact inner product calculations without vector quantization.",
        "IndexFlatIP performs exact brute-force vector search.",
    ),
    (
        "BM25 calculates lexical relevance scores using inverse document frequency and length normalization.",
        "BM25 relies on lexical term frequencies rather than dense embeddings.",
    ),
    (
        "BGE-small maps queries and text chunks to 384-dimensional vector embeddings.",
        "BGE-small outputs 384-dimensional dense vectors.",
    ),
    (
        "Apple Silicon unified memory enables CPU and GPU cores to access a shared physical pool of LPDDR5.",
        "Unified memory eliminates discrete PCIe data transfer between processor cores.",
    ),
    (
        "Cross-Encoder reranking evaluates joint self-attention across the query and candidate chunk.",
        "Cross-encoders score relevance via concatenated token sequence cross-attention.",
    ),
    (
        "SentencePiece tokenizers operate directly on raw character streams without whitespace pre-tokenization.",
        "SentencePiece does not require language-specific pre-tokenization rules.",
    ),
    (
        "The Reciprocal Rank Fusion algorithm combines ordinal ranks from dense and sparse retrieval.",
        "RRF combines dense and sparse ranks without score calibration.",
    ),
    (
        "PyTorch MPS backend translates tensor operations into Apple Metal GPU compute kernels.",
        "Metal Performance Shaders provide GPU acceleration on macOS.",
    ),
    (
        "IndexIVFFlat partitions the vector space into Voronoi cells using k-means clustering.",
        "IndexIVFFlat implements inverted file indexing for approximate search.",
    ),
    (
        "DeBERTa disentangles content representations from relative position matrices.",
        "DeBERTa uses separate vectors for word content and relative position.",
    ),
    (
        "Document ingestion chunks academic PDFs with 512-token bounded windows and 100-token overlaps.",
        "The chunker partitions text with an overlap to preserve boundary context.",
    ),
    (
        "The prompt builder wraps external PDF text snippets inside untrusted evidence blocks.",
        "Retrieved PDF text is safely enclosed within evidence tags to prevent instruction injection.",
    ),
    (
        "Token truncation occurs when generated answers exceed the configured maximum token budget.",
        "A response is marked truncated if generation ends due to the token limit.",
    ),
    (
        "The adaptive router monitors process resident set size to prevent memory exhaustion.",
        "The router checks process memory usage before initiating model-heavy reranking.",
    ),
    (
        "Ollama serves local quantized GGUF models on Apple Silicon via a local HTTP endpoint.",
        "Ollama executes LLM inference locally on Apple Silicon hardware.",
    ),
    (
        "Cosine similarity measures the angular alignment between two normalized dense vectors.",
        "Normalizing vectors allows inner product search to compute cosine similarity.",
    ),
]


def get_memory_snapshot() -> dict[str, float]:
    """Capture process RSS and system available physical memory in megabytes."""
    proc = psutil.Process()
    mem_info = proc.memory_info()
    vm = psutil.virtual_memory()
    return {
        "process_rss_mb": round(mem_info.rss / (1024.0 * 1024.0), 2),
        "available_memory_mb": round(vm.available / (1024.0 * 1024.0), 2),
        "total_memory_mb": round(vm.total / (1024.0 * 1024.0), 2),
    }


def get_model_cache_disk_size(model_name: str) -> dict[str, Any]:
    """Determine downloaded model file names and disk space in Hugging Face cache."""
    hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
    folder_prefix = f"models--{model_name.replace('/', '--')}"
    model_dir = hf_hub_cache / folder_prefix

    if not model_dir.exists():
        return {
            "cache_dir": str(model_dir),
            "exists": False,
            "total_bytes": 0,
            "total_mb": 0.0,
            "files": [],
        }

    total_bytes = 0
    file_list = []
    # Inspect snapshots or blobs to find real model weight files
    snapshots_dir = model_dir / "snapshots"
    target_scan_dir = snapshots_dir if snapshots_dir.exists() else model_dir

    for p in target_scan_dir.rglob("*"):
        if p.is_file() and not p.is_symlink():
            sz = p.stat().st_size
            total_bytes += sz
            file_list.append({"name": p.name, "size_bytes": sz, "size_mb": round(sz / (1024.0 * 1024.0), 2)})
        elif p.is_symlink() and p.exists():
            # If symlink points to blobs
            real_file = p.resolve()
            sz = real_file.stat().st_size
            file_list.append({
                "name": p.name,
                "points_to": real_file.name,
                "size_bytes": sz,
                "size_mb": round(sz / (1024.0 * 1024.0), 2),
            })

    # Also compute size of blobs directory if present
    blobs_dir = model_dir / "blobs"
    blob_bytes = sum(b.stat().st_size for b in blobs_dir.iterdir() if b.is_file()) if blobs_dir.exists() else 0
    actual_total_bytes = blob_bytes if blob_bytes > 0 else total_bytes

    return {
        "cache_dir": str(model_dir),
        "exists": True,
        "total_bytes": actual_total_bytes,
        "total_mb": round(actual_total_bytes / (1024.0 * 1024.0), 2),
        "files": file_list,
    }


# ---------------------------------------------------------------------------
# Worker Subprocess Execution
# ---------------------------------------------------------------------------


def run_worker_benchmark(model_name: str, device_name: str, output_path: str) -> None:
    """Run isolated benchmark for one (model, device) condition in its own process."""
    result: dict[str, Any] = {
        "model_name": model_name,
        "device": device_name,
        "status": "in_progress",
        "error": None,
    }

    try:
        # Step 1: Pre-load memory baseline
        mem_initial = get_memory_snapshot()
        result["memory_initial"] = mem_initial

        # Resolve compute device
        if device_name == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS device requested but torch.backends.mps.is_available() is False.")
            target_device = torch.device("mps")
        elif device_name == "cpu":
            target_device = torch.device("cpu")
        else:
            raise ValueError(f"Unsupported device: {device_name}")

        result["resolved_device"] = str(target_device)
        result["dtype"] = "torch.float32"

        # Step 2: Timed model loading
        t_load_start = time.perf_counter()

        # Load tokenizer first
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Load config and inspect architecture
        config = AutoConfig.from_pretrained(model_name)
        result["config"] = {
            "model_type": getattr(config, "model_type", "unknown"),
            "architectures": getattr(config, "architectures", []),
            "max_position_embeddings": getattr(config, "max_position_embeddings", None),
            "num_labels": getattr(config, "num_labels", None),
            "hidden_size": getattr(config, "hidden_size", None),
            "num_hidden_layers": getattr(config, "num_hidden_layers", None),
        }

        # Load model weights (forcing float32 baseline)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model = model.to(dtype=torch.float32)
        model = model.to(target_device)
        model.eval()

        if target_device.type == "mps":
            torch.mps.synchronize()

        load_duration_ms = (time.perf_counter() - t_load_start) * 1000.0
        result["load_duration_ms"] = round(load_duration_ms, 2)

        # Step 3: Dynamic Label Mapping
        id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        label2id = {str(k).lower(): int(v) for k, v in model.config.label2id.items()}
        result["id2label"] = id2label
        result["label2id"] = label2id

        # Verify essential NLI categories exist
        for cat in ["contradiction", "entailment", "neutral"]:
            if cat not in label2id:
                raise ValueError(f"Model config missing required label '{cat}': found {label2id}")

        # Step 4: Post-load memory snapshot
        mem_after_load = get_memory_snapshot()
        result["memory_after_load"] = mem_after_load
        result["load_rss_delta_mb"] = round(
            mem_after_load["process_rss_mb"] - mem_initial["process_rss_mb"], 2
        )

        # Step 5: Hugging Face disk cache audit
        cache_info = get_model_cache_disk_size(model_name)
        result["disk_cache"] = cache_info

        # Step 6: NLI Correctness Smoke Test
        smoke_results = []
        peak_rss_mb = mem_after_load["process_rss_mb"]

        for item in SMOKE_TEST_CASES:
            premise = item["premise"]
            hypothesis = item["hypothesis"]

            # Tokenize single pair (Premise = Evidence, Hypothesis = Claim)
            inputs = tokenizer(
                premise,
                hypothesis,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            inputs = {k: v.to(target_device) for k, v in inputs.items()}

            if target_device.type == "mps":
                torch.mps.synchronize()

            t_inf_start = time.perf_counter()
            with torch.no_grad():
                outputs = model(**inputs)
            if target_device.type == "mps":
                torch.mps.synchronize()
            single_lat_ms = (time.perf_counter() - t_inf_start) * 1000.0

            logits = outputs.logits[0].detach().cpu()
            probs = torch.softmax(logits, dim=-1).numpy()

            # Dynamic prediction lookup
            pred_idx = int(np.argmax(probs))
            pred_label = id2label[pred_idx]

            # Probabilities per standard category
            c_idx = label2id["contradiction"]
            e_idx = label2id["entailment"]
            n_idx = label2id["neutral"]

            smoke_results.append({
                "test_id": item["test_id"],
                "category": item["category"],
                "premise": premise,
                "hypothesis": hypothesis,
                "expected_label": item["expected_label"],
                "predicted_label": pred_label,
                "is_match": (pred_label == item["expected_label"]),
                "contradiction_prob": round(float(probs[c_idx]), 4),
                "entailment_prob": round(float(probs[e_idx]), 4),
                "neutral_prob": round(float(probs[n_idx]), 4),
                "latency_ms": round(single_lat_ms, 2),
                "input_token_count": int(inputs["input_ids"].shape[1]),
            })

            curr_rss = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
            if curr_rss > peak_rss_mb:
                peak_rss_mb = curr_rss

        result["smoke_test_results"] = smoke_results
        result["smoke_accuracy"] = round(
            sum(1 for s in smoke_results if s["is_match"]) / len(smoke_results), 4
        )

        # Step 7: Batched Latency Benchmarking (Batch Sizes 1, 4, 8, 16)
        batch_benchmark_results = {}

        for b_size in BATCH_SIZES:
            pairs = BATCH_BENCHMARK_PAIRS[:b_size]
            premises = [p for p, _ in pairs]
            hypotheses = [h for _, h in pairs]

            batch_inputs = tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            batch_inputs = {k: v.to(target_device) for k, v in batch_inputs.items()}
            seq_len = int(batch_inputs["input_ids"].shape[1])

            # 3 Warm-up iterations (excluded from primary statistics)
            for _ in range(3):
                with torch.no_grad():
                    _ = model(**batch_inputs)
                if target_device.type == "mps":
                    torch.mps.synchronize()

            # 10 Measured iterations
            measured_latencies_ms: list[float] = []
            for _ in range(10):
                if target_device.type == "mps":
                    torch.mps.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    _ = model(**batch_inputs)
                if target_device.type == "mps":
                    torch.mps.synchronize()
                measured_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                curr_rss = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
                if curr_rss > peak_rss_mb:
                    peak_rss_mb = curr_rss

            batch_benchmark_results[f"batch_{b_size}"] = {
                "batch_size": b_size,
                "input_token_count": seq_len,
                "warmup_runs": 3,
                "measured_runs": len(measured_latencies_ms),
                "latencies_ms": [round(x, 2) for x in measured_latencies_ms],
                "min_ms": round(float(np.min(measured_latencies_ms)), 2),
                "max_ms": round(float(np.max(measured_latencies_ms)), 2),
                "mean_ms": round(float(np.mean(measured_latencies_ms)), 2),
                "median_ms": round(float(np.median(measured_latencies_ms)), 2),
                "p95_ms": round(float(np.percentile(measured_latencies_ms, 95)), 2),
                "per_sample_median_ms": round(float(np.median(measured_latencies_ms)) / b_size, 2),
            }

        result["batch_benchmarks"] = batch_benchmark_results
        result["peak_inference_rss_mb"] = round(peak_rss_mb, 2)

        # Step 8: Explicit Unloading Verification
        del model
        del tokenizer
        gc.collect()
        if target_device.type == "mps":
            torch.mps.empty_cache()

        mem_after_unload = get_memory_snapshot()
        result["memory_after_unload"] = mem_after_unload
        result["retained_rss_mb"] = round(
            mem_after_unload["process_rss_mb"] - mem_initial["process_rss_mb"], 2
        )
        result["status"] = "success"

    except Exception as exc:
        result["status"] = "failed"
        result["error_type"] = type(exc).__name__
        result["error_message"] = str(exc)
        result["traceback"] = traceback.format_exc()
        logger.error(f"Worker failure for {model_name} on {device_name}: {exc}")

    # Write results to output file
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


# ---------------------------------------------------------------------------
# Master Orchestrator
# ---------------------------------------------------------------------------


def run_orchestrated_benchmarks() -> dict[str, Any]:
    """Run all benchmark configurations in isolated subprocesses and aggregate results."""
    # Ensure clean environment without KMP_DUPLICATE_LIB_OK
    clean_env = {k: v for k, v in os.environ.items() if "KMP" not in k}
    assert "KMP_DUPLICATE_LIB_OK" not in clean_env

    # Detect SentencePiece
    try:
        import sentencepiece

        spm_version = sentencepiece.__version__
        spm_available = True
    except ImportError:
        spm_version = None
        spm_available = False

    output_dir = Path("data/evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = output_dir / "tmp_benchmark"
    temp_dir.mkdir(parents=True, exist_ok=True)

    master_results: dict[str, Any] = {
        "benchmark_metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "platform": {
                "os": platform.system(),
                "release": platform.release(),
                "architecture": platform.machine(),
                "processor": platform.processor(),
                "python_version": platform.python_version(),
            },
            "environment": {
                "torch_version": torch.__version__,
                "mps_built": torch.backends.mps.is_built(),
                "mps_available": torch.backends.mps.is_available(),
                "sentencepiece_available": spm_available,
                "sentencepiece_version": spm_version,
            },
        },
        "results": {},
    }

    print("\n" + "=" * 80)
    print("AEG-RAG Phase 7B.1: Standalone Cross-Encoder NLI Model Benchmark")
    print("=" * 80)
    print(f"System: {platform.system()} {platform.machine()} | Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__} | MPS Available: {torch.backends.mps.is_available()}")
    print(f"SentencePiece: {spm_version if spm_available else 'NOT INSTALLED'}")
    print("=" * 80 + "\n")

    for model_name in BENCHMARK_MODELS:
        master_results["results"][model_name] = {}

        for device_name in EVAL_DEVICES:
            print(f"[*] Benchmarking: {model_name} on {device_name.upper()}...")
            tmp_out = temp_dir / f"{model_name.replace('/', '_')}_{device_name}.json"

            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--model",
                model_name,
                "--device",
                device_name,
                "--output",
                str(tmp_out),
            ]

            t_sub_start = time.perf_counter()
            sub_res = subprocess.run(
                cmd,
                env=clean_env,
                capture_output=True,
                text=True,
            )
            sub_duration_s = time.perf_counter() - t_sub_start

            if tmp_out.exists():
                with open(tmp_out, "r", encoding="utf-8") as f:
                    worker_data = json.load(f)
                master_results["results"][model_name][device_name] = worker_data

                status = worker_data.get("status")
                if status == "success":
                    load_ms = worker_data.get("load_duration_ms")
                    b1_med = worker_data.get("batch_benchmarks", {}).get("batch_1", {}).get("median_ms")
                    b16_med = worker_data.get("batch_benchmarks", {}).get("batch_16", {}).get("median_ms")
                    smoke_acc = worker_data.get("smoke_accuracy")
                    print(
                        f"    --> SUCCESS ({sub_duration_s:.1f}s) | "
                        f"Load: {load_ms}ms | Latency (B1): {b1_med}ms | Latency (B16): {b16_med}ms | "
                        f"Smoke Acc: {smoke_acc * 100:.1f}%"
                    )
                else:
                    err_type = worker_data.get("error_type")
                    err_msg = worker_data.get("error_message")
                    print(f"    --> FAILED: {err_type}: {err_msg}")
            else:
                master_results["results"][model_name][device_name] = {
                    "status": "crash",
                    "returncode": sub_res.returncode,
                    "stdout": sub_res.stdout,
                    "stderr": sub_res.stderr,
                }
                print(f"    --> CRASH: Subprocess exited with code {sub_res.returncode}")
                if sub_res.stderr.strip():
                    print(f"        STDERR:\n{sub_res.stderr.strip()[:400]}")

    # Clean up temp files
    for p in temp_dir.glob("*.json"):
        p.unlink()
    temp_dir.rmdir()

    # Save final aggregated results
    final_json_path = output_dir / "nli_benchmark_results.json"
    with open(final_json_path, "w", encoding="utf-8") as f:
        json.dump(master_results, f, indent=2)

    print(f"\n[+] Machine-readable benchmark results exported to: {final_json_path}\n")
    return master_results


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AEG-RAG NLI Model Benchmarking Suite")
    parser.add_argument("--worker", action="store_true", help="Internal worker mode for isolated subprocess")
    parser.add_argument("--model", type=str, help="Hugging Face model repository ID")
    parser.add_argument("--device", type=str, choices=["cpu", "mps"], help="Compute target device")
    parser.add_argument("--output", type=str, help="Output JSON path for worker results")

    args = parser.parse_args()

    if args.worker:
        if not args.model or not args.device or not args.output:
            print("Worker mode requires --model, --device, and --output", file=sys.stderr)
            sys.exit(1)
        run_worker_benchmark(args.model, args.device, args.output)
    else:
        run_orchestrated_benchmarks()
