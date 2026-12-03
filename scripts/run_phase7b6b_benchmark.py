#!/usr/bin/env python3
"""CLI benchmark execution runner for AEG-RAG Phase 7B.6B.

Executes reproducible evaluation across seven experimental configurations on the frozen
multi-domain evaluation dataset (49 questions, 3 answer-bearing domains).

Example:
    # Dry run test (first 2 questions, mocked models)
    python scripts/run_phase7b6b_benchmark.py --config full_aeg_rag --dry-run --limit 2

    # Benchmark full evaluation (requires approval)
    python scripts/run_phase7b6b_benchmark.py --config all
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import time
from typing import Any, Optional

# Make direct script execution resolve the project package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.evaluation import (
    BenchmarkConfiguration,
    BenchmarkExecutionEngine,
    BenchmarkRunner,
    ResidencyMode,
    collect_system_metadata,
    generate_master_report,
    parse_residency_mode,
    verify_benchmark_run_integrity,
    verify_frozen_dataset,
)
from src.generation.generator import GroundedGenerator
from src.generation.llm_client import OllamaClient, OllamaGenerationResponse
from src.ingestion.chunker import chunk_document
from src.ingestion.pdf_loader import PDFLoader
from src.retrieval.bm25_store import BM25Store
from src.retrieval.embeddings import BGEEmbedder
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.router import AdaptiveRetrievalRouter
from src.retrieval.vector_store import FAISSVectorStore
from src.verification.evidence_aligner import EvidenceAligner
from src.verification.nli_verifier import NLIVerifier
from src.verification.pipeline import ClaimVerificationPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("aeg_rag.phase7b6b_runner")


# -----------------------------------------------------------------------------
# Mock Implementations for Dry-Runs and Fast Unit Testing
# -----------------------------------------------------------------------------


class MockEmbedder:
    """Deterministic mock embedder generating stable vectors without loading neural weights."""

    model_name = "mock-bge-embedder"
    dimension = 384

    def __init__(self, dimension: int = 384, **_: Any) -> None:
        self.dimension = dimension

    def embed_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        vec[0] = 1.0
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed_text(t) for t in texts])


class MockLLMClient:
    """Deterministic mock LLM generating grounded answers with citations."""

    model_name = "mock-qwen3:4b"

    def __init__(self, **_: Any) -> None:
        self.base_url = "http://127.0.0.1:11434"

    def check_health(self) -> bool:
        return True

    def is_model_available(self) -> bool:
        return True

    def generate(self, prompt: str, system: Optional[str] = None, **_: Any) -> OllamaGenerationResponse:
        ans = (
            "Based on the provided documents, distributed consensus ensures agreement [S1]. "
            "A nonce is modified during mining to satisfy the difficulty target [S2]."
        )
        return OllamaGenerationResponse(
            response_text=ans,
            model_name=self.model_name,
            prompt_tokens=42,
            completion_tokens=28,
            total_duration_ms=15.0,
            load_duration_ms=0.0,
            eval_duration_ms=15.0,
            done=True,
        )


class MockTokenizer:
    """Mock Hugging Face tokenizer simulating DistilRoBERTa token counts without downloading weights."""

    def __init__(self, model_max_length: int = 512, token_multiplier: float = 1.0) -> None:
        self.model_max_length = model_max_length
        self.token_multiplier = token_multiplier

    def __call__(self, premise: str, hypothesis: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        words = premise.split() + hypothesis.split()
        token_count = int(len(words) * self.token_multiplier) + (4 if add_special_tokens else 0)
        return {"input_ids": list(range(token_count))}

    def encode(self, premise: str, hypothesis: str, add_special_tokens: bool = True) -> list[int]:
        return self(premise, hypothesis, add_special_tokens=add_special_tokens)["input_ids"]


class MockNLIVerifier:
    """Deterministic mock NLI verifier with stateful residency lifecycle for dry runs."""

    model_name = "mock-nli-distilroberta-base"

    def __init__(self, is_loaded: bool = True, **_: Any) -> None:
        self.device_name = "cpu"
        self._loaded = bool(is_loaded)
        self.model_load_latency_ms = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def is_model_loaded(self) -> bool:
        return self._loaded

    def ensure_loaded(self) -> None:
        self._loaded = True

    def unload_model(self) -> None:
        self._loaded = False
        self.model_load_latency_ms = 0.0

    def verify_all(self, pairs: list[tuple[Any, Any]]) -> list[Any]:
        from src.verification.models import ClaimVerificationResult, ClaimVerificationVerdict

        if not self._loaded:
            self.ensure_loaded()

        out: list[Any] = []
        for claim, alignment in pairs:
            verdict = (
                ClaimVerificationVerdict.SUPPORTED
                if claim.is_verifiable
                else ClaimVerificationVerdict.UNVERIFIABLE
            )
            out.append(
                ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    verdict=verdict,
                    confidence=0.92 if claim.is_verifiable else 0.0,
                    alignment_status=alignment.status,
                    alignment_method=alignment.alignment_method,
                    reason="mock dry-run verification",
                    source_citations=claim.source_citations,
                    is_short_circuited=not claim.is_verifiable,
                )
            )
        return out


class MockReranker:
    """Deterministic mock cross-encoder reranker with stateful residency lifecycle."""

    model_name = "mock-ms-marco-MiniLM-L-6-v2"

    def __init__(self, is_loaded: bool = False, device: str = "cpu") -> None:
        self.device = device
        self._loaded = bool(is_loaded)
        self.model_load_latency_ms = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model(self) -> Any:
        if not self._loaded:
            self.ensure_loaded()
        return self

    def ensure_loaded(self) -> float:
        self._loaded = True
        return 0.0

    def unload_model(self) -> None:
        self._loaded = False
        self.model_load_latency_ms = 0.0

    def rerank(self, query: str, candidates: list[Any], top_k: Optional[int] = None) -> list[Any]:
        if not self._loaded:
            self.ensure_loaded()
        limit = top_k if top_k is not None else len(candidates)
        return list(candidates[:limit])


# -----------------------------------------------------------------------------
# Corpus Indexing Setup
# -----------------------------------------------------------------------------


def build_corpus_retriever(
    pdf_paths: list[Path],
    embedder: Optional[Any] = None,
) -> tuple[HybridRetriever, list[Any]]:
    """Ingest PDFs, chunk documents, and index into FAISS and BM25 stores."""
    if embedder is None:
        embedder = BGEEmbedder()

    all_chunks: list[Any] = []
    loader = PDFLoader()

    for p in pdf_paths:
        if p.exists():
            doc = loader.load(p)
            chunks = chunk_document(doc)
            all_chunks.extend(chunks)
        else:
            logger.warning(f"Corpus PDF not found at {p}")

    if not all_chunks:
        raise RuntimeError("No chunks were generated from the provided corpus PDFs.")

    embeddings = embedder.embed_batch([c.text for c in all_chunks])
    dim = int(embeddings.shape[1])
    vector_store = FAISSVectorStore(dimension=dim)
    metadata = [
        {
            "filename": c.filename,
            "page_number": c.page_number,
            "chunk_index": c.chunk_index,
            "doc_hash": c.doc_hash,
            "text": c.text,
        }
        for c in all_chunks
    ]
    vector_store.add(embeddings, [c.chunk_id for c in all_chunks], metadata)

    bm25_store = BM25Store()
    bm25_store.add(
        [c.chunk_id for c in all_chunks],
        [c.text for c in all_chunks],
        metadata,
    )

    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
        dense_top_k=10,
        sparse_top_k=10,
        final_top_k=5,
        rrf_k=60,
    )
    return retriever, all_chunks


# -----------------------------------------------------------------------------
# Main Benchmark CLI
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AEG-RAG Phase 7B.6B Reproducible Evaluation Runner",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="all",
        choices=["all"] + [c.value for c in BenchmarkConfiguration],
        help="Configuration to evaluate, or 'all' for complete 7-configuration suite.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/evaluation/phase7b6_dataset_v2.json",
        help="Path to frozen evaluation dataset JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/evaluation/phase7b6b",
        help="Base directory for output evaluation runs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of questions to evaluate (for dry-runs / smoke testing).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Execute dry-run with mock models without downloading or running neural weights.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Custom run ID for output folder naming.",
    )
    parser.add_argument(
        "--residency-mode",
        type=str,
        default=ResidencyMode.ISOLATED_COLD.value,
        choices=[m.value for m in ResidencyMode],
        help="Model residency boundary policy across configurations (default: isolated_cold).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    dataset_path = root / args.dataset
    residency_mode = parse_residency_mode(args.residency_mode)

    logger.info("=== AEG-RAG Phase 7B.6B Evaluation Runner ===")
    logger.info(f"Target Configuration: {args.config}")
    logger.info(f"Dataset Path: {dataset_path}")
    logger.info(f"Residency Mode: {residency_mode.value}")
    logger.info(f"Dry Run Mode: {args.dry_run}")
    if args.limit:
        logger.info(f"Question Limit: {args.limit}")

    # 1. Strictly verify frozen dataset
    try:
        dataset = verify_frozen_dataset(dataset_path)
        logger.info("Dataset SHA-256 integrity verified successfully.")
    except Exception as exc:
        logger.error(f"Dataset integrity verification failed: {exc}")
        sys.exit(1)

    # 2. Build or mock pipeline components
    if args.dry_run:
        logger.info("Setting up mock execution components for dry run...")
        mock_embedder = MockEmbedder()
        # Create minimal synthetic chunks for indexing
        synthetic_chunks = [
            type("Chunk", (), {
                "chunk_id": f"chunk_{i}",
                "filename": "bct2marks.pdf",
                "page_number": 1,
                "chunk_index": i,
                "doc_hash": "hash_synth",
                "text": f"Synthetic text chunk {i} discussing consensus and nonce.",
            })()
            for i in range(5)
        ]
        dim = mock_embedder.dimension
        v_store = FAISSVectorStore(dimension=dim)
        embs = mock_embedder.embed_batch([c.text for c in synthetic_chunks])
        meta = [{"filename": c.filename, "page_number": c.page_number, "text": c.text} for c in synthetic_chunks]
        v_store.add(embs, [c.chunk_id for c in synthetic_chunks], meta)

        b_store = BM25Store()
        b_store.add([c.chunk_id for c in synthetic_chunks], [c.text for c in synthetic_chunks], meta)

        retriever = HybridRetriever(
            embedder=mock_embedder,
            vector_store=v_store,
            bm25_store=b_store,
            dense_top_k=5,
            sparse_top_k=5,
            final_top_k=5,
        )
        reranker = MockReranker(is_loaded=False)
        router = AdaptiveRetrievalRouter(retriever, reranker=reranker)
        router_no_rerank = AdaptiveRetrievalRouter(retriever, reranker=None)
        generator = GroundedGenerator(llm_client=MockLLMClient())
        mock_verifier = MockNLIVerifier(is_loaded=False)
        mock_tok = MockTokenizer(model_max_length=512)
        aligner_bundled = EvidenceAligner(tokenizer=mock_tok, enable_multi_entry_bundling=True)
        aligner_unbundled = EvidenceAligner(tokenizer=mock_tok, enable_multi_entry_bundling=False)
        verifier_pipe = ClaimVerificationPipeline(evidence_aligner=aligner_bundled, nli_verifier=mock_verifier)
        verifier_pipe_no_bundle = ClaimVerificationPipeline(
            evidence_aligner=aligner_unbundled,
            nli_verifier=mock_verifier,
        )
        verifier_pipe_no_nli = ClaimVerificationPipeline(
            evidence_aligner=aligner_bundled,
            enable_nli=False,
        )

    else:
        logger.info("Setting up production pipeline components across the 3 corpus PDFs...")
        corpus_pdfs = [
            root / "data/raw_documents/bct2marks.pdf",
            root / "data/raw_documents/keerthiEnglishclass.pdf",
            root / "data/raw_documents/llm book.pdf",
        ]
        retriever, _ = build_corpus_retriever(corpus_pdfs)

        # Cross-encoder reranker
        reranker = CrossEncoderReranker()
        router = AdaptiveRetrievalRouter(retriever, reranker=reranker)
        router_no_rerank = AdaptiveRetrievalRouter(retriever, reranker=None)

        generator = GroundedGenerator(llm_client=OllamaClient())
        nli_verifier = NLIVerifier()
        verifier_pipe = ClaimVerificationPipeline(
            nli_verifier=nli_verifier,
        )
        verifier_pipe_no_bundle = ClaimVerificationPipeline(
            evidence_aligner=EvidenceAligner(enable_multi_entry_bundling=False),
            nli_verifier=nli_verifier,
        )
        verifier_pipe_no_nli = ClaimVerificationPipeline(
            evidence_aligner=EvidenceAligner(enable_multi_entry_bundling=True),
            enable_nli=False,
        )

    engine = BenchmarkExecutionEngine(
        retriever=retriever,
        router=router,
        router_no_rerank=router_no_rerank,
        reranker=reranker,
        generator=generator,
        verifier_pipeline=verifier_pipe,
        verifier_pipeline_no_bundling=verifier_pipe_no_bundle,
        verifier_pipeline_no_nli=verifier_pipe_no_nli,
    )

    # 3. Setup output directory structure
    timestamp_prefix = time.strftime("%Y%m%d_%H%M%S")
    prefix = "dry_run" if args.dry_run else "real_run"
    if args.run_id:
        base_id = args.run_id
        if args.dry_run and not base_id.startswith("dry_run"):
            base_id = f"dry_run_{base_id}"
    else:
        base_id = f"{prefix}_{timestamp_prefix}"

    run_base_dir = root / args.output_dir / base_id
    run_base_dir.mkdir(parents=True, exist_ok=True)
    runner = BenchmarkRunner(engine=engine, output_base_dir=run_base_dir)

    # 4. Determine configs to execute in strict Section 4 order
    if args.config == "all":
        configs_to_run = [
            BenchmarkConfiguration.DENSE_BASELINE,
            BenchmarkConfiguration.HYBRID_RAG,
            BenchmarkConfiguration.FULL_AEG_RAG,
            BenchmarkConfiguration.ABLATION_NO_ROUTING,
            BenchmarkConfiguration.ABLATION_NO_RERANKING,
            BenchmarkConfiguration.ABLATION_NO_NLI,
            BenchmarkConfiguration.ABLATION_NO_EVIDENCE_BUNDLING,
        ]
    else:
        configs_to_run = [BenchmarkConfiguration(args.config)]

    logger.info(f"Configurations to evaluate ({len(configs_to_run)}): {[c.value for c in configs_to_run]}")
    logger.info(f"Run Output Base Directory: {run_base_dir}")

    master_summary: dict[str, Any] = {}

    for cfg in configs_to_run:
        logger.info(f"\n{'='*70}\nStarting Benchmark Configuration: {cfg.value}\n{'='*70}")
        summary = runner.run_configuration(
            config=cfg,
            dataset=dataset,
            run_id=cfg.value,
            limit=args.limit,
            is_dry_run=args.dry_run,
            residency_mode=residency_mode,
        )
        master_summary[cfg.value] = summary

    # 5. Verify integrity across runs
    run_paths = [run_base_dir / cfg.value for cfg in configs_to_run]
    verify_benchmark_run_integrity(run_paths)

    # 6. Generate master report if full suite was evaluated
    if len(configs_to_run) == len(BenchmarkConfiguration):
        logger.info("\nGenerating top-level synthesis report across all seven configurations...")
        meta = collect_system_metadata()
        meta["is_dry_run"] = args.dry_run
        meta["residency_mode"] = residency_mode.value
        generate_master_report(
            base_run_id=base_id,
            master_summary=master_summary,
            metadata=meta,
            run_base_dir=run_base_dir,
        )
        logger.info(f"Top-level master report successfully written to {run_base_dir / 'report.md'}")

    logger.info("\n=== Benchmark Runner Execution Finished Successfully ===")


if __name__ == "__main__":
    main()
