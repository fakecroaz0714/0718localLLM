"""Audit script testing OpenMP runtime loading across independent Python processes."""

from __future__ import annotations

import os
import subprocess
import sys


def run_scenario(name: str, code: str) -> None:
    print(f"\n{'='*70}")
    print(f"Scenario: {name}")
    print(f"{'='*70}")

    # Build clean environment without KMP_DUPLICATE_LIB_OK
    clean_env = {k: v for k, v in os.environ.items() if "KMP" not in k}
    assert "KMP_DUPLICATE_LIB_OK" not in clean_env

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=clean_env,
        capture_output=True,
        text=True,
    )

    print(f"Return code: {result.returncode}")
    if result.stdout.strip():
        print(f"STDOUT:\n{result.stdout.strip()}")
    if result.stderr.strip():
        print(f"STDERR:\n{result.stderr.strip()}")

    if result.returncode == 0:
        print("--> PASSED: No OpenMP runtime collision or abort!")
    else:
        print(f"--> FAILED with exit code {result.returncode}")
        sys.exit(1)


def main() -> None:
    # 1. FAISS alone
    code_faiss_alone = """
import os
import faiss
import numpy as np

assert 'KMP_DUPLICATE_LIB_OK' not in os.environ
index = faiss.IndexFlatIP(4)
index.add(np.ones((2, 4), dtype=np.float32))
d, i = index.search(np.ones((1, 4), dtype=np.float32), 1)
print(f"FAISS search executed successfully. Dist={d[0][0]}")
"""
    run_scenario("1. Import FAISS alone", code_faiss_alone)

    # 2. PyTorch alone
    code_torch_alone = """
import os
import torch

assert 'KMP_DUPLICATE_LIB_OK' not in os.environ
x = torch.ones(4) + torch.ones(4)
print(f"PyTorch executed successfully. Tensor={x.tolist()}")
"""
    run_scenario("2. Import PyTorch alone", code_torch_alone)

    # 3. PyTorch followed by FAISS
    code_torch_then_faiss = """
import os
import torch
import faiss
import numpy as np

assert 'KMP_DUPLICATE_LIB_OK' not in os.environ
x = torch.ones(4) + torch.ones(4)
index = faiss.IndexFlatIP(4)
index.add(np.ones((2, 4), dtype=np.float32))
d, i = index.search(np.ones((1, 4), dtype=np.float32), 1)
print(f"Torch then FAISS executed successfully. Torch={x[0].item()}, FAISS Dist={d[0][0]}")
"""
    run_scenario("3. Import PyTorch followed by FAISS", code_torch_then_faiss)

    # 4. FAISS followed by PyTorch
    code_faiss_then_torch = """
import os
import faiss
import numpy as np
import torch

assert 'KMP_DUPLICATE_LIB_OK' not in os.environ
index = faiss.IndexFlatIP(4)
index.add(np.ones((2, 4), dtype=np.float32))
d, i = index.search(np.ones((1, 4), dtype=np.float32), 1)
x = torch.ones(4) + torch.ones(4)
print(f"FAISS then Torch executed successfully. FAISS Dist={d[0][0]}, Torch={x[0].item()}")
"""
    run_scenario("4. Import FAISS followed by PyTorch", code_faiss_then_torch)

    # 5. Complete AEG-RAG retrieval package
    code_complete_package = """
import os
assert 'KMP_DUPLICATE_LIB_OK' not in os.environ

from src.retrieval import (
    BGEEmbedder,
    FAISSVectorStore,
    BM25Store,
    HybridRetriever,
    HybridSearchResult,
    VectorSearchResult,
    BM25SearchResult,
)
import numpy as np

print("All retrieval modules imported cleanly.")
vs = FAISSVectorStore(dimension=4)
vs.add(np.ones((1, 4), dtype=np.float32), ['c1'], [{'text': 'sample text'}])
res = vs.search(np.ones((1, 4), dtype=np.float32), top_k=1)
print(f"FAISSVectorStore search: {res[0].chunk_id}, score={res[0].score}")

bm = BM25Store()
bm.add(['c1'], ['sample text'])
bm_res = bm.search('sample', top_k=1)
print(f"BM25Store search: {bm_res[0].chunk_id}, score={bm_res[0].score:.4f}")
print("Complete AEG-RAG package verified successfully without KMP_DUPLICATE_LIB_OK!")
"""
    run_scenario("5. Complete AEG-RAG retrieval package", code_complete_package)


if __name__ == "__main__":
    main()
