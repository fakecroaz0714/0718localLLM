"""Phase 7B.5.2 Validation: Answer-Bearing Document Ingestion, Retrieval, Generation, and Verification.

Evaluates the complete AEG-RAG pipeline against 'bct2marks.pdf' (35 Blockchain Q&A):
1. Ingestion of answer-bearing PDF (PyMuPDF)
2. Semantic Chunking and Provenance Tracking
3. Dense (BGE-small / FAISS) and Sparse (BM25) Indexing
4. Adaptive Router Strategy Nomination and Multi-stage Retrieval for Q1-Q8
5. Grounded Generation (Qwen3:4b via Ollama)
6. Atomic Claim Extraction & Provenance-Preserving Alignment
7. Claim-Level NLI Verification (cross-encoder/nli-distilroberta-base)
8. Calibrated Factual Verification vs Abstention Evaluation (Q1-Q6 answerable, Q7-Q8 unanswerable)

Outputs detailed validation report to data/evaluation/phase7b5_answerable_report.json.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time
from typing import Any, Optional

import psutil
import yaml

from src.generation.generator import GroundedGenerationResult, GroundedGenerator
from src.generation.llm_client import OllamaClient
from src.ingestion.chunker import chunk_document
from src.ingestion.pdf_loader import PDFLoader
from src.retrieval.bm25_store import BM25Store
from src.retrieval.embeddings import BGEEmbedder
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.router import AdaptiveRetrievalRouter
from src.retrieval.vector_store import FAISSVectorStore
from src.verification.claim_extractor import ClaimExtractor
from src.verification.evidence_aligner import EvidenceAligner
from src.verification.models import ClaimVerificationVerdict
from src.verification.nli_verifier import NLIVerifier
from src.verification.pipeline import ClaimVerificationPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("aeg_rag.phase7b5_answerable")


def _get_process_rss_mb() -> float:
    """Return current process resident set size in megabytes."""
    return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    return content if isinstance(content, dict) else {}


def run_phase7b5_answerable_validation(
    pdf_path: Path,
    questions_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Execute end-to-end Phase 7B.5.2 validation on answer-bearing PDF."""
    root = Path(__file__).resolve().parents[1]
    pdf_path = pdf_path.resolve()
    questions_path = questions_path.resolve()
    output_path = output_path.resolve()

    logger.info("================================================================================")
    logger.info("AEG-RAG Phase 7B.5.2 Validation: Answer-Bearing Document (bct2marks.pdf)")
    logger.info(f"PDF Source: {pdf_path}")
    logger.info(f"Questions:  {questions_path}")
    logger.info("================================================================================")

    initial_rss_mb = _get_process_rss_mb()
    peak_rss_mb = initial_rss_mb

    def update_peak_rss() -> None:
        nonlocal peak_rss_mb
        cur = _get_process_rss_mb()
        if cur > peak_rss_mb:
            peak_rss_mb = cur

    # -------------------------------------------------------------------------
    # 1. PDF Ingestion & Extraction Quality
    # -------------------------------------------------------------------------
    logger.info("Step 1: Ingesting and extracting text via PyMuPDF PDFLoader...")
    t0 = time.perf_counter()
    loader = PDFLoader()
    document = loader.load(pdf_path)
    t_ingest = time.perf_counter() - t0
    update_peak_rss()

    page_stats = []
    text_pages_list = [p for p in document.pages if not p.is_scanned]
    text_chars_sum = sum(p.char_count for p in text_pages_list)
    for page in document.pages:
        page_stats.append({
            "page_number": page.page_number,
            "char_count": page.char_count,
            "is_scanned": page.is_scanned,
            "snippet": page.text[:120].replace("\n", " ").strip(),
        })

    extraction_report = {
        "filename": document.filename,
        "total_pages": document.total_pages,
        "text_pages": len(text_pages_list),
        "total_characters": document.total_characters,
        "mean_chars_per_page": round(document.total_characters / max(1, document.total_pages), 1),
        "mean_chars_per_text_page": round(text_chars_sum / max(1, len(text_pages_list)), 1),
        "scanned_pages": document.scanned_page_numbers,
        "extraction_latency_ms": round(t_ingest * 1000, 2),
        "pages": page_stats,
    }
    logger.info(
        f"Ingestion complete: {document.total_pages} pages ({len(text_pages_list)} text pages), "
        f"{document.total_characters} chars in {t_ingest*1000:.1f}ms."
    )

    # -------------------------------------------------------------------------
    # 2. Chunking & Chunk Provenance
    # -------------------------------------------------------------------------
    logger.info("Step 2: Chunking document with semantic sliding window...")
    t0 = time.perf_counter()
    chunks = chunk_document(document)
    t_chunk = time.perf_counter() - t0
    update_peak_rss()

    token_counts = [chunk.token_count for chunk in chunks]
    chunk_report = {
        "total_chunks": len(chunks),
        "chunking_latency_ms": round(t_chunk * 1000, 2),
        "min_tokens": min(token_counts) if token_counts else 0,
        "max_tokens": max(token_counts) if token_counts else 0,
        "mean_tokens": round(sum(token_counts) / max(1, len(token_counts)), 1),
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "token_count": chunk.token_count,
                "char_length": len(chunk.text),
                "doc_hash": chunk.doc_hash,
                "preview": chunk.text[:150].replace("\n", " ").strip(),
            }
            for chunk in chunks
        ],
    }
    logger.info(
        f"Chunking complete: {len(chunks)} chunks created (mean tokens: {chunk_report['mean_tokens']}, "
        f"min: {chunk_report['min_tokens']}, max: {chunk_report['max_tokens']}) in {t_chunk*1000:.1f}ms."
    )

    # -------------------------------------------------------------------------
    # 3. Embedding and Indexing
    # -------------------------------------------------------------------------
    logger.info("Step 3: Generating dense embeddings (BGE-small) and building FAISS & BM25 indices...")
    rss_before_embed = _get_process_rss_mb()
    t0 = time.perf_counter()
    embedder = BGEEmbedder()
    chunk_texts = [c.text for c in chunks]
    chunk_ids = [c.chunk_id for c in chunks]
    embeddings = embedder.embed_batch(chunk_texts)
    t_embed = time.perf_counter() - t0
    rss_after_embed = _get_process_rss_mb()
    update_peak_rss()

    t_faiss_start = time.perf_counter()
    vector_store = FAISSVectorStore(dimension=int(embeddings.shape[1]))
    chunk_metadata = [
        {
            "filename": chunk.filename,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "doc_hash": chunk.doc_hash,
            "text": chunk.text,
        }
        for chunk in chunks
    ]
    vector_store.add(embeddings, chunk_ids, chunk_metadata)
    t_faiss = time.perf_counter() - t_faiss_start

    t_bm25_start = time.perf_counter()
    bm25_store = BM25Store()
    bm25_store.add(chunk_ids, chunk_texts, chunk_metadata)
    t_bm25 = time.perf_counter() - t_bm25_start
    update_peak_rss()

    indexing_report = {
        "embedding_model": embedder.model_name,
        "embedding_dim": int(embeddings.shape[1]),
        "device": str(embedder.device),
        "total_embeddings": len(embeddings),
        "embedding_latency_ms": round(t_embed * 1000, 2),
        "faiss_indexing_latency_ms": round(t_faiss * 1000, 2),
        "bm25_indexing_latency_ms": round(t_bm25 * 1000, 2),
        "faiss_total_vectors": vector_store.size,
        "bm25_total_docs": bm25_store.size,
        "rss_before_embed_mb": rss_before_embed,
        "rss_after_embed_mb": rss_after_embed,
        "embed_rss_delta_mb": round(rss_after_embed - rss_before_embed, 2),
    }
    logger.info(
        f"Indexing complete: {vector_store.size} vectors in FAISS ({embedder.embedding_dim}d, "
        f"{embedder.device}), {bm25_store.size} docs in BM25 in {(t_embed+t_faiss+t_bm25)*1000:.1f}ms."
    )

    # -------------------------------------------------------------------------
    # 4. Retrieval and Router Setup
    # -------------------------------------------------------------------------
    router_cfg_path = root / "configs/router_config.yaml"
    router_options = _load_yaml(router_cfg_path).get("strategy_defaults", {})
    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
        dense_top_k=router_options.get("dense_top_k", 10),
        sparse_top_k=router_options.get("sparse_top_k", 10),
        final_top_k=router_options.get("hybrid_top_k", 5),
        rrf_k=router_options.get("rrf_k", 60),
    )
    router = AdaptiveRetrievalRouter(retriever, config_path=router_cfg_path)

    # Load validation questions
    raw_questions = json.loads(questions_path.read_text(encoding="utf-8"))
    logger.info(f"Loaded {len(raw_questions)} evaluation questions from {questions_path.name}")

    # -------------------------------------------------------------------------
    # 5. Model Setup: NLI Verifier & Generator
    # -------------------------------------------------------------------------
    verification_cfg = _load_yaml(root / "configs/verification_config.yaml")
    vmodel = verification_cfg.get("model", {})
    inference = verification_cfg.get("inference", {})
    thresholds = verification_cfg.get("thresholds", {})
    device_cfg = verification_cfg.get("device", {})

    nli_verifier = NLIVerifier(
        model_name=vmodel.get("name", "cross-encoder/nli-distilroberta-base"),
        max_sequence_length=vmodel.get("max_sequence_length", 512),
        batch_size=inference.get("batch_size", 4),
        entailment_threshold=thresholds.get("entailment_threshold", 0.70),
        contradiction_threshold=thresholds.get("contradiction_threshold", 0.70),
        neutral_threshold=thresholds.get("neutral_threshold", 0.50),
        conflict_entailment_threshold=thresholds.get("conflict_entailment_threshold", 0.65),
        conflict_contradiction_threshold=thresholds.get("conflict_contradiction_threshold", 0.65),
        device="mps" if device_cfg.get("preferred") == "mps" else "cpu",
    )
    evidence_aligner = EvidenceAligner(
        model_name=vmodel.get("name", "cross-encoder/nli-distilroberta-base"),
        max_candidates_per_claim=inference.get("max_candidates_per_claim", 3),
    )
    claim_extractor = ClaimExtractor()
    pipeline = ClaimVerificationPipeline(
        claim_extractor=claim_extractor,
        evidence_aligner=evidence_aligner,
        nli_verifier=nli_verifier,
    )

    # Ollama generation setup
    generation_cfg = _load_yaml(root / "configs/generation_config.yaml")
    model_cfg = generation_cfg.get("model", {})
    api_cfg = generation_cfg.get("api", {})
    params = generation_cfg.get("generation_params", {})
    lifecycle = generation_cfg.get("lifecycle", {})
    llm = OllamaClient(
        model_name=model_cfg.get("name", "qwen3:4b"),
        base_url=api_cfg.get("base_url", "http://127.0.0.1:11434"),
        timeout_seconds=max(api_cfg.get("timeout_seconds", 60.0), 120.0),
        temperature=params.get("temperature", 0.2),
        top_p=params.get("top_p", 0.9),
        max_tokens=max(params.get("max_tokens", 1024), 2048),
        context_window_tokens=params.get("context_window_tokens", 4096),
        keep_alive=lifecycle.get("keep_alive", "5m"),
    )
    generator = GroundedGenerator(llm, config_path=root / "configs/generation_config.yaml")

    # -------------------------------------------------------------------------
    # 6. Step-by-Step Evaluation: Retrieval, Routing, Generation & Verification
    # -------------------------------------------------------------------------
    query_evaluations: list[dict[str, Any]] = []

    for item in raw_questions:
        q_id: str = item["question_id"]
        q_text: str = item["question"]
        expected_ans: str = item["expected_answerability"]
        expected_page: Optional[int] = item.get("expected_evidence_page")
        expected_passage: Optional[str] = item.get("expected_supporting_passage")
        category: str = item.get("evaluation_category", "general")

        logger.info(f"\n--- Evaluating {q_id}: '{q_text}' (expected: {expected_ans}) ---")

        # 6a. Retrieval Routing & Diagnostics
        t_route_start = time.perf_counter()
        features = router.extract_features(q_text)
        decision = router.decide_strategy(q_text)
        routed_result = router.route_and_retrieve(q_text)
        route_time_ms = (time.perf_counter() - t_route_start) * 1000
        update_peak_rss()

        dense_results = retriever.vector_store.search(embedder.embed_text(q_text), top_k=3)
        sparse_results = retriever.bm25_store.search(q_text, top_k=3)

        top_retrieved_chunk = routed_result.results[0] if routed_result.results else None
        top_retrieved_page = top_retrieved_chunk.metadata.get("page_number") if top_retrieved_chunk else None
        is_expected_page_retrieved = (
            (top_retrieved_page == expected_page)
            if expected_page is not None
            else None
        )

        retrieval_diagnostics = {
            "routed_strategy": routed_result.strategy.value,
            "router_decision_reason": decision.reason,
            "query_features": {
                "token_count": features.token_count,
                "technical_token_count": features.technical_token_count,
                "has_code_syntax": features.has_code_syntax,
                "has_version_number": features.has_version_number,
                "has_question_pattern": features.has_question_pattern,
                "exact_term_ratio": round(features.exact_term_ratio, 4),
                "is_exact_lookup": features.is_exact_lookup,
                "is_conceptual": features.is_conceptual,
            },
            "latency_ms": round(route_time_ms, 2),
            "top_retrieved_chunk_id": top_retrieved_chunk.chunk_id if top_retrieved_chunk else None,
            "top_retrieved_page": top_retrieved_page,
            "is_expected_page_retrieved": is_expected_page_retrieved,
            "dense_top_3": [
                {
                    "rank": i + 1,
                    "chunk_id": r.chunk_id,
                    "page_number": r.metadata.get("page_number"),
                    "score": round(r.score, 4),
                    "preview": r.metadata.get("text", "")[:120].replace("\n", " ").strip(),
                }
                for i, r in enumerate(dense_results)
            ],
            "bm25_top_3": [
                {
                    "rank": i + 1,
                    "chunk_id": r.chunk_id,
                    "page_number": r.metadata.get("page_number"),
                    "score": round(r.score, 4),
                    "preview": r.metadata.get("text", "")[:120].replace("\n", " ").strip(),
                }
                for i, r in enumerate(sparse_results)
            ],
            "hybrid_fused_top_3": [
                {
                    "rank": i + 1,
                    "chunk_id": r.chunk_id,
                    "page_number": r.metadata.get("page_number"),
                    "score": round(r.score, 4),
                    "preview": r.metadata.get("text", "")[:120].replace("\n", " ").strip(),
                }
                for i, r in enumerate(routed_result.results[:3])
            ],
        }

        # 6b. Grounded Generation
        t_gen_start = time.perf_counter()
        generated_result: GroundedGenerationResult = generator.generate_response(q_text, routed_result)
        gen_time_ms = (time.perf_counter() - t_gen_start) * 1000
        update_peak_rss()

        # 6c. Claim Extraction, Alignment, and NLI Verification
        t_verif_start = time.perf_counter()
        verification_result = pipeline.verify(generated_result, routed_result)
        verif_time_ms = (time.perf_counter() - t_verif_start) * 1000
        update_peak_rss()

        # Inspect individual claims
        claims_detail = []
        for c in verification_result.claims:
            top_cand = c.verification.primary_candidate
            cand_id = top_cand.candidate.chunk_id if top_cand else None
            cand_page = top_cand.candidate.page_number if top_cand else None
            is_loc = top_cand.candidate.metadata.get("is_localized") if top_cand else None
            cand_text = top_cand.candidate.text if top_cand else None

            # Get bundle text if bundle was created
            bundle_text = c.alignment.bundle.combined_text if c.alignment.bundle else None

            claims_detail.append({
                "claim_id": c.claim.claim_id,
                "text": c.claim.text,
                "is_verifiable": c.claim.is_verifiable,
                "extraction_method": c.claim.extraction_method,
                "citations": c.claim.source_citations,
                "alignment_status": c.alignment.status.value,
                "alignment_method": c.alignment.alignment_method,
                "aligned_candidate_ids": c.alignment.candidate_chunk_ids,
                "primary_candidate_chunk_id": cand_id,
                "primary_candidate_page": cand_page,
                "is_localized": is_loc,
                "primary_candidate_text_snippet": (
                    cand_text[:200].replace("\n", " ").strip() if cand_text else None
                ),
                "evidence_bundle_text_preview": (
                    bundle_text[:200].replace("\n", " ").strip() if bundle_text else None
                ),
                "verdict": c.verification.verdict.value,
                "confidence": round(c.verification.confidence, 4),
                "reason": c.verification.reason,
                "p_entailment": (
                    round(c.verification.probabilities.entailment, 4)
                    if c.verification.probabilities else None
                ),
                "p_neutral": (
                    round(c.verification.probabilities.neutral, 4)
                    if c.verification.probabilities else None
                ),
                "p_contradiction": (
                    round(c.verification.probabilities.contradiction, 4)
                    if c.verification.probabilities else None
                ),
            })

        e2e_report = {
            "generated_answer": generated_result.answer,
            "generation_latency_ms": round(gen_time_ms, 2),
            "verification_latency_ms": round(verif_time_ms, 2),
            "generation_done_reason": generated_result.done_reason,
            "is_truncated": generated_result.is_truncated,
            "warning_or_error": generated_result.warning_or_error,
            "has_insufficient_evidence": generated_result.has_insufficient_evidence,
            "sources_cited": [s.source_id for s in generated_result.sources],
            "verification_status": verification_result.status,
            "claim_count": len(verification_result.claims),
            "verdict_counts": verification_result.counts,
            "claims_detail": claims_detail,
        }
        logger.info(
            f"Result for {q_id}: Status='{verification_result.status}', "
            f"Verifiable Claims={len(verification_result.claims)}, "
            f"Verdicts={verification_result.counts}, GenLatency={gen_time_ms:.1f}ms"
        )

        query_evaluations.append({
            "question_id": q_id,
            "question": q_text,
            "category": category,
            "expected_answerability": expected_ans,
            "expected_evidence_page": expected_page,
            "expected_supporting_passage": expected_passage,
            "retrieval": retrieval_diagnostics,
            "end_to_end_pipeline": e2e_report,
        })

    # -------------------------------------------------------------------------
    # 7. Aggregate Summary & Findings
    # -------------------------------------------------------------------------
    total_verdicts: dict[str, int] = {v.value: 0 for v in ClaimVerificationVerdict}
    for q in query_evaluations:
        for v_name, count in q["end_to_end_pipeline"]["verdict_counts"].items():
            total_verdicts[v_name] += count

    answerable_queries = [q for q in query_evaluations if q["expected_answerability"] == "answerable"]
    unanswerable_queries = [q for q in query_evaluations if q["expected_answerability"] == "unsupported"]

    unanswerable_properly_refused = sum(
        1 for q in unanswerable_queries
        if (
            q["end_to_end_pipeline"]["has_insufficient_evidence"]
            or q["end_to_end_pipeline"]["verification_status"] == "no_verifiable_claims"
        )
    )

    final_report = {
        "metadata": {
            "phase": "7B.5.2",
            "document_name": document.filename,
            "document_path": str(pdf_path),
            "questions_evaluated": len(raw_questions),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "system_environment": {
                "hardware": "Apple Silicon M4 (16 GB unified memory)",
                "embedding_device": str(embedder.device),
                "nli_device": str(nli_verifier.device_name),
                "generation_model": llm.model_name,
                "nli_model": nli_verifier.model_name,
                "embedding_model": embedder.model_name,
            },
        },
        "performance_and_resources": {
            "initial_process_rss_mb": initial_rss_mb,
            "peak_process_rss_mb": peak_rss_mb,
            "nli_model_load_latency_ms": round(nli_verifier.model_load_latency_ms, 2),
            "nli_memory_snapshot": nli_verifier.last_memory_snapshot,
            "embedding_latency_ms": indexing_report["embedding_latency_ms"],
            "faiss_indexing_latency_ms": indexing_report["faiss_indexing_latency_ms"],
            "bm25_indexing_latency_ms": indexing_report["bm25_indexing_latency_ms"],
        },
        "ingestion": extraction_report,
        "chunking": chunk_report,
        "indexing": indexing_report,
        "questions_evaluation": query_evaluations,
        "aggregate_summary": {
            "total_questions": len(raw_questions),
            "answerable_count": len(answerable_queries),
            "unanswerable_count": len(unanswerable_queries),
            "unanswerable_properly_refused": unanswerable_properly_refused,
            "total_claims_extracted": sum(q["end_to_end_pipeline"]["claim_count"] for q in query_evaluations),
            "aggregate_verdict_counts": total_verdicts,
            "verification_status_counts": {
                "supported": sum(
                    1 for q in query_evaluations
                    if q["end_to_end_pipeline"]["verification_status"] == "supported"
                ),
                "needs_review": sum(
                    1 for q in query_evaluations
                    if q["end_to_end_pipeline"]["verification_status"] == "needs_review"
                ),
                "no_verifiable_claims": sum(
                    1 for q in query_evaluations
                    if q["end_to_end_pipeline"]["verification_status"] == "no_verifiable_claims"
                ),
            },
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"\nPhase 7B.5.2 Validation complete. Full report saved to: {output_path}")
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("data/raw_documents/bct2marks.pdf"),
        help="Path to the answer-bearing blockchain PDF document",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/evaluation/phase7b5_answerable_questions.json"),
        help="Path to the JSON array of validation questions",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/phase7b5_answerable_report.json"),
        help="Output path for the validation report JSON",
    )
    args = parser.parse_args()
    run_phase7b5_answerable_validation(args.pdf, args.questions, args.output)


if __name__ == "__main__":
    main()
