"""Smoke test for BGE-small embedding module on real model."""

import json
import time
import numpy as np
import torch

from src.retrieval.embeddings import BGEEmbedder

sentences = [
    "Retrieval augmented generation improves language model responses using external documents.",
    "FAISS provides efficient similarity search over dense vectors.",
    "Apple Metal Performance Shaders can accelerate machine learning on Apple Silicon.",
]

print("=== Starting Phase 4A Real BGE Model Smoke Test ===")
print("Host PyTorch version:", torch.__version__)
print("PyTorch MPS built:", torch.backends.mps.is_built())
print("PyTorch MPS available:", torch.backends.mps.is_available())

t0 = time.perf_counter()
embedder = BGEEmbedder(model_name="BAAI/bge-small-en-v1.5")
# Trigger lazy loading
_ = embedder.model
load_time = time.perf_counter() - t0

print(f"Model loaded successfully in {load_time:.3f}s")
print("Selected compute device:", embedder.device)
print("Reported embedding dimension:", embedder.embedding_dim)
print("Reported max sequence length:", embedder.max_seq_length)

# 1. Token length checks
token_results = []
for idx, s in enumerate(sentences):
    chk = embedder.check_token_length(s)
    token_results.append({
        "sentence": s,
        "token_count": chk.token_count,
        "max_seq_length": chk.max_seq_length,
        "exceeds_max": chk.exceeds_max,
        "excess_tokens": chk.excess_tokens,
    })
    print(f"Sentence {idx+1} tokens: {chk.token_count} (exceeds_max={chk.exceeds_max})")

# 2. Batch embedding inference
t_inf_start = time.perf_counter()
embeddings = embedder.embed_batch(sentences)
inf_time = time.perf_counter() - t_inf_start

print(f"Batch embedding generated in {inf_time * 1000:.2f}ms")
print("Output matrix shape:", embeddings.shape)
print("Output data type:", embeddings.dtype)

# 3. Validation checks
all_finite = bool(np.all(np.isfinite(embeddings)))
print("All values finite:", all_finite)

norms = [float(np.linalg.norm(vec)) for vec in embeddings]
print("L2 Norms:", norms)
norms_normalized = all(abs(n - 1.0) < 1e-4 for n in norms)
print("Embeddings L2 normalized (approx 1.0):", norms_normalized)

# 4. Pairwise Cosine Similarities (dot products)
sim_matrix = embeddings @ embeddings.T
print("Cosine Similarity Matrix:")
for i in range(len(sentences)):
    row = [f"{sim_matrix[i, j]:.4f}" for j in range(len(sentences))]
    print(f"  Sentence {i+1}: {row}")

results_summary = {
    "selected_device": str(embedder.device),
    "model_load_time_sec": round(load_time, 3),
    "inference_time_ms": round(inf_time * 1000, 2),
    "output_shape": list(embeddings.shape),
    "output_dtype": str(embeddings.dtype),
    "all_finite": all_finite,
    "l2_norms": [round(n, 6) for n in norms],
    "token_checks": token_results,
    "phase_4a_passed": bool(
        embeddings.shape == (3, 384)
        and embeddings.dtype == np.float32
        and all_finite
        and norms_normalized
    ),
}

print("\n=== SMOKE TEST SUMMARY JSON ===")
print(json.dumps(results_summary, indent=2))
