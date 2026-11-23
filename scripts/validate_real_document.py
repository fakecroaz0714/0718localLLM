"""Run the AEG-RAG backend against a local, text-based PDF.

Example:
    python scripts/validate_real_document.py document.pdf questions.json --output report.json

The questions file is a JSON array of strings. Model weights and Ollama are used
locally; the PDF and report remain on this machine.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from src.generation.generator import GroundedGenerator
from src.generation.llm_client import OllamaClient
from src.ingestion.chunker import chunk_document
from src.ingestion.pdf_loader import PDFLoader
from src.retrieval.bm25_store import BM25Store
from src.retrieval.embeddings import BGEEmbedder
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.router import AdaptiveRetrievalRouter
from src.retrieval.vector_store import FAISSVectorStore
from src.verification.evidence_aligner import EvidenceAligner
from src.verification.nli_verifier import NLIVerifier
from src.verification.pipeline import ClaimVerificationPipeline

logger = logging.getLogger("aeg_rag.validation")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    return value if isinstance(value, dict) else {}


def run_validation(pdf_path: Path, questions_path: Path, output_path: Path) -> dict[str, Any]:
    """Execute ingestion through claim verification and write a JSON report."""
    root = Path(__file__).resolve().parents[1]
    pdf_path = pdf_path.expanduser().resolve()
    questions_path = questions_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    is_invalid_list = not isinstance(questions, list) or not questions
    if is_invalid_list or any(not isinstance(q, str) or not q.strip() for q in questions):
        raise ValueError("questions file must be a non-empty JSON array of non-empty strings")

    document = PDFLoader().load(pdf_path)
    chunks = chunk_document(document)
    if not chunks:
        raise ValueError("PDF produced no text chunks; scanned/image-only PDFs need OCR, which is not implemented")

    embedder = BGEEmbedder()
    embeddings = embedder.embed_batch([chunk.text for chunk in chunks])
    vector_store = FAISSVectorStore(dimension=int(embeddings.shape[1]))
    metadata = [
        {
            "filename": chunk.filename,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "doc_hash": chunk.doc_hash,
            "text": chunk.text,
        }
        for chunk in chunks
    ]
    vector_store.add(embeddings, [chunk.chunk_id for chunk in chunks], metadata)
    bm25_store = BM25Store()
    bm25_store.add([chunk.chunk_id for chunk in chunks], [chunk.text for chunk in chunks], metadata)

    router_cfg = root / "configs/router_config.yaml"
    router_options = _load_yaml(router_cfg).get("strategy_defaults", {})
    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
        dense_top_k=router_options.get("dense_top_k", 10),
        sparse_top_k=router_options.get("sparse_top_k", 10),
        final_top_k=router_options.get("hybrid_top_k", 5),
        rrf_k=router_options.get("rrf_k", 60),
    )
    router = AdaptiveRetrievalRouter(retriever, config_path=router_cfg)

    generation_cfg = _load_yaml(root / "configs/generation_config.yaml")
    model_cfg = generation_cfg.get("model", {})
    api_cfg = generation_cfg.get("api", {})
    params = generation_cfg.get("generation_params", {})
    lifecycle = generation_cfg.get("lifecycle", {})
    llm = OllamaClient(
        model_name=model_cfg.get("name", "qwen3:4b"),
        base_url=api_cfg.get("base_url", "http://127.0.0.1:11434"),
        timeout_seconds=api_cfg.get("timeout_seconds", 60.0),
        temperature=params.get("temperature", 0.2),
        top_p=params.get("top_p", 0.9),
        max_tokens=params.get("max_tokens", 1024),
        context_window_tokens=params.get("context_window_tokens", 4096),
        keep_alive=lifecycle.get("keep_alive", "5m"),
    )
    if not llm.check_health():
        raise RuntimeError(f"Ollama is not reachable at {llm.base_url}")
    if not llm.is_model_available():
        raise RuntimeError(f"Ollama model {llm.model_name!r} is not available locally")
    generator = GroundedGenerator(llm, config_path=root / "configs/generation_config.yaml")

    verification_cfg = _load_yaml(root / "configs/verification_config.yaml")
    vmodel = verification_cfg.get("model", {})
    inference = verification_cfg.get("inference", {})
    thresholds = verification_cfg.get("thresholds", {})
    device = verification_cfg.get("device", {})
    verifier = NLIVerifier(
        model_name=vmodel.get("name", "cross-encoder/nli-distilroberta-base"),
        max_sequence_length=vmodel.get("max_sequence_length", 512),
        batch_size=inference.get("batch_size", 4),
        entailment_threshold=thresholds.get("entailment_threshold", 0.70),
        contradiction_threshold=thresholds.get("contradiction_threshold", 0.70),
        neutral_threshold=thresholds.get("neutral_threshold", 0.50),
        conflict_entailment_threshold=thresholds.get("conflict_entailment_threshold", 0.65),
        conflict_contradiction_threshold=thresholds.get("conflict_contradiction_threshold", 0.65),
        device="mps" if device.get("preferred") == "mps" else "cpu",
    )
    verification = ClaimVerificationPipeline(
        evidence_aligner=EvidenceAligner(
            model_name=vmodel.get("name", "cross-encoder/nli-distilroberta-base"),
            max_candidates_per_claim=inference.get("max_candidates_per_claim", 3),
        ),
        nli_verifier=verifier,
    )

    query_reports = []
    for question in questions:
        routed = router.route_and_retrieve(question)
        generated = generator.generate_response(question, routed)
        verified = verification.verify(generated, routed)
        query_reports.append({
            "question": question,
            "retrieval": {
                "strategy": routed.strategy.value,
                "latency_ms": routed.total_latency_ms,
                "results": [item.to_dict() if hasattr(item, "to_dict") else item for item in routed.results],
            },
            "verification": verified.to_dict(),
        })

    report = {
        "schema_version": "1.0",
        "run": {
            "document": document.filename,
            "source_path": str(pdf_path),
            "page_count": document.total_pages,
            "scanned_page_numbers": document.scanned_page_numbers,
            "chunk_count": len(chunks),
            "embedding_model": embedder.model_name,
            "generation_model": llm.model_name,
            "nli_model": verifier.model_name,
            "nli_threshold_status": thresholds.get("status", "unspecified"),
        },
        "queries": query_reports,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Path to a local PDF document")
    parser.add_argument("questions", type=Path, help="JSON file containing an array of questions")
    parser.add_argument("--output", type=Path, default=Path("data/evaluation/phase_7b5_report.json"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    report = run_validation(args.pdf, args.questions, args.output)
    summary_dict = {"output": str(args.output.resolve()), "queries": len(report["queries"]), "status": "complete"}
    print(json.dumps(summary_dict, indent=2))


if __name__ == "__main__":
    main()
