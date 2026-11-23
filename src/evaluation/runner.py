"""Reproducible evaluation runner for AEG-RAG Phase 7B.6B.

Coordinates fair, controlled benchmarking across seven configurations on the frozen
multi-domain evaluation dataset (Blockchain, English fluency, LLM textbook).
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Optional, Union

import psutil
import torch

from src.evaluation.configurations import (
    BenchmarkConfiguration,
    ConfigurationSpec,
    get_configuration_spec,
)
from src.evaluation.metrics import (
    QuestionEvaluationResult,
    ResourceMetrics,
    aggregate_benchmark_metrics,
    compute_generation_metrics,
    compute_retrieval_metrics,
    compute_verification_metrics,
)
from src.generation.generator import GroundedGenerationResult, GroundedGenerator
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.router import AdaptiveRetrievalRouter, RoutedRetrievalResult
from src.verification.evidence_aligner import EvidenceAligner
from src.verification.pipeline import AnswerVerificationResult, ClaimVerificationPipeline

logger = logging.getLogger(__name__)

# Strictly frozen dataset SHA-256 ground truth
FROZEN_DATASET_V2_SHA256: str = "1b725051038723289c4fa96eb6432553133a1c1b9a29623886e8b7ba055250e9"
FROZEN_DATASET_TOTAL_QUESTIONS: int = 49


# -----------------------------------------------------------------------------
# Dataset Integrity and Loading
# -----------------------------------------------------------------------------


def verify_frozen_dataset(dataset_path: Union[str, Path]) -> dict[str, Any]:
    """Verify the SHA-256 hash and structure of the frozen evaluation dataset.

    Args:
        dataset_path: Absolute or relative path to phase7b6_dataset_v2.json.

    Returns:
        Loaded dataset dictionary.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If SHA-256 hash mismatch or question count is invalid.
    """
    path = Path(dataset_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found at {path}")

    raw_bytes = path.read_bytes()
    computed_hash = hashlib.sha256(raw_bytes).hexdigest()

    if computed_hash != FROZEN_DATASET_V2_SHA256:
        raise ValueError(
            f"Dataset SHA-256 integrity check failed!\n"
            f"Expected: {FROZEN_DATASET_V2_SHA256}\n"
            f"Computed: {computed_hash}\n"
            f"The frozen ground truth dataset must not be modified."
        )

    data = json.loads(raw_bytes.decode("utf-8"))
    questions = data.get("questions", [])
    if len(questions) != FROZEN_DATASET_TOTAL_QUESTIONS:
        raise ValueError(
            f"Dataset must contain exactly {FROZEN_DATASET_TOTAL_QUESTIONS} questions, "
            f"found {len(questions)}."
        )

    return data


# -----------------------------------------------------------------------------
# System Metadata Collection
# -----------------------------------------------------------------------------


def collect_system_metadata() -> dict[str, Any]:
    """Gather hardware and runtime environment details on Apple Silicon."""
    mem = psutil.virtual_memory()

    git_commit = None
    git_dirty = False
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
        git_dirty = bool(status_out)
    except Exception:
        pass

    pkg_versions: dict[str, str] = {
        "torch": torch.__version__,
        "psutil": psutil.__version__,
    }
    for mod_name in ("transformers", "sentence_transformers", "faiss", "rank_bm25"):
        try:
            m = __import__(mod_name)
            pkg_versions[mod_name] = getattr(m, "__version__", "installed")
        except Exception:
            pkg_versions[mod_name] = "not_installed"

    meta = {
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "macos_version": platform.mac_ver()[0],
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "total_memory_gb": round(mem.total / (1024**3), 2),
        "available_memory_gb": round(mem.available / (1024**3), 2),
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_built": bool(torch.backends.mps.is_built()),
        "dataset_hash_verified": FROZEN_DATASET_V2_SHA256,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "models": {
            "llm_model": "qwen3:4b",
            "llm_backend": "Ollama local Metal",
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "nli_model": "cross-encoder/nli-distilroberta-base",
        },
        "package_versions": pkg_versions,
    }
    return meta


# -----------------------------------------------------------------------------
# Benchmark Execution Engine
# -----------------------------------------------------------------------------


class BenchmarkExecutionEngine:
    """Coordinates component dispatch and resource tracking for evaluation."""

    def __init__(
        self,
        retriever: HybridRetriever,
        router: AdaptiveRetrievalRouter,
        router_no_rerank: Optional[AdaptiveRetrievalRouter] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        generator: Optional[GroundedGenerator] = None,
        verifier_pipeline: Optional[ClaimVerificationPipeline] = None,
        verifier_pipeline_no_bundling: Optional[ClaimVerificationPipeline] = None,
        verifier_pipeline_no_nli: Optional[ClaimVerificationPipeline] = None,
    ) -> None:
        """Initialize benchmark execution engine with required pipeline components.

        Components can be injected directly to support unit tests and dry runs
        without loading heavy model weights.
        """
        self.retriever = retriever
        self.router = router
        self.router_no_rerank = router_no_rerank
        self.reranker = reranker
        self.generator = generator or GroundedGenerator()

        # Standard verifier with multi-entry bundling enabled
        self.verifier_pipeline = verifier_pipeline or ClaimVerificationPipeline()

        # Verifier with multi-entry bundling disabled for Configuration 7 ablation
        if verifier_pipeline_no_bundling is not None:
            self.verifier_pipeline_no_bundling = verifier_pipeline_no_bundling
        else:
            no_bundle_aligner = EvidenceAligner(enable_multi_entry_bundling=False)
            self.verifier_pipeline_no_bundling = ClaimVerificationPipeline(
                claim_extractor=self.verifier_pipeline.claim_extractor,
                evidence_aligner=no_bundle_aligner,
                nli_verifier=self.verifier_pipeline.nli_verifier,
            )

        # Verifier with NLI inference disabled for Configuration 6 ablation
        if verifier_pipeline_no_nli is not None:
            self.verifier_pipeline_no_nli = verifier_pipeline_no_nli
        else:
            self.verifier_pipeline_no_nli = ClaimVerificationPipeline(
                claim_extractor=self.verifier_pipeline.claim_extractor,
                evidence_aligner=self.verifier_pipeline.evidence_aligner,
                nli_verifier=None,
                enable_nli=False,
            )

    def _sync_device(self) -> None:
        """Synchronize MPS or CUDA execution if available for accurate timing."""
        if torch.backends.mps.is_available():
            torch.mps.synchronize()

    def evaluate_question(
        self,
        question_entry: dict[str, Any],
        config: Union[BenchmarkConfiguration, str],
    ) -> QuestionEvaluationResult:
        """Execute a single question through the designated configuration.

        Args:
            question_entry: Question dictionary from frozen dataset.
            config: BenchmarkConfiguration enum or string name.

        Returns:
            QuestionEvaluationResult containing all computed metrics.
        """
        spec = get_configuration_spec(config)
        qid = question_entry["question_id"]
        query = question_entry["question"]
        doc_filename = question_entry.get("document_filename", question_entry.get("document_id", ""))
        domain = question_entry.get("domain", "")
        if not domain:
            # Map known documents to domains
            if "bct2marks" in doc_filename:
                domain = "Blockchain"
            elif "keerthi" in doc_filename:
                domain = "English"
            elif "llm book" in doc_filename:
                domain = "LLM"
            else:
                domain = "General"

        q_type = question_entry.get("question_type", "unspecified")
        ans_exp = question_entry.get("expected_answerability", "answerable")
        sup_chunks = question_entry.get("supporting_chunk_ids", []) or []
        sup_pages = question_entry.get("supporting_pages", []) or []
        req_facts = question_entry.get("required_facts", []) or []

        # Initialize resource tracking
        process = psutil.Process()
        initial_rss = process.memory_info().rss / (1024 * 1024)
        peak_rss = initial_rss

        t_e2e_0 = time.perf_counter()
        retrieval_ms = 0.0
        rerank_ms = 0.0
        gen_ms = 0.0
        ver_ms = 0.0
        model_load_ms = 0.0

        retrieved_results: list[Any] = []
        gen_result: Optional[GroundedGenerationResult] = None
        ver_result: Optional[AnswerVerificationResult] = None
        status = "success"
        error_msg: Optional[str] = None

        try:
            # -------------------------------------------------------------
            # Stage 1: Retrieval & Reranking Dispatch
            # -------------------------------------------------------------
            self._sync_device()
            t_ret_0 = time.perf_counter()

            if spec.name == BenchmarkConfiguration.DENSE_BASELINE:
                retrieved_results = self.retriever.retrieve_dense(query, top_k=spec.default_top_k)
                self._sync_device()
                retrieval_ms = (time.perf_counter() - t_ret_0) * 1000.0
                retrieval_input: Union[list[Any], RoutedRetrievalResult] = retrieved_results

            elif spec.name == BenchmarkConfiguration.HYBRID_RAG:
                retrieved_results = self.retriever.retrieve(query, final_top_k=spec.default_top_k)
                self._sync_device()
                retrieval_ms = (time.perf_counter() - t_ret_0) * 1000.0
                retrieval_input = retrieved_results

            elif spec.name == BenchmarkConfiguration.ABLATION_NO_ROUTING:
                # Fixed hybrid retrieval followed unconditionally by cross-encoder reranking (fixed_hybrid_reranked).
                # Uses identical candidate pool depth and final top_k as full_aeg_rag when reranking.
                cand_k = max(spec.default_top_k, getattr(self.router, "rerank_candidate_k", 10))
                candidates = self.retriever.retrieve(query, final_top_k=cand_k)
                self._sync_device()
                retrieval_ms = (time.perf_counter() - t_ret_0) * 1000.0

                t_rerank_0 = time.perf_counter()
                if self.reranker is not None:
                    retrieved_results = self.reranker.rerank(query, candidates, top_k=spec.default_top_k)
                else:
                    retrieved_results = candidates[: spec.default_top_k]
                self._sync_device()
                rerank_ms = (time.perf_counter() - t_rerank_0) * 1000.0
                retrieval_input = retrieved_results

            elif spec.name == BenchmarkConfiguration.ABLATION_NO_RERANKING:
                # Adaptive routing with reranker disabled
                router_inst = self.router_no_rerank if self.router_no_rerank is not None else self.router
                routed: RoutedRetrievalResult = router_inst.route_and_retrieve(query, top_k=spec.default_top_k)
                self._sync_device()
                retrieval_ms = routed.retrieval_latency_ms
                rerank_ms = 0.0
                retrieved_results = routed.results
                retrieval_input = routed

            else:
                # Full AEG-RAG, Ablation No NLI, Ablation No Bundling
                routed = self.router.route_and_retrieve(query, top_k=spec.default_top_k)
                self._sync_device()
                retrieval_ms = routed.retrieval_latency_ms
                rerank_ms = routed.rerank_latency_ms
                model_load_ms = routed.model_load_latency_ms
                retrieved_results = routed.results
                retrieval_input = routed

            current_rss = process.memory_info().rss / (1024 * 1024)
            peak_rss = max(peak_rss, current_rss)

            # -------------------------------------------------------------
            # Stage 2: Generation Dispatch
            # -------------------------------------------------------------
            t_gen_0 = time.perf_counter()
            gen_result = self.generator.generate_response(query, retrieval_input)
            self._sync_device()
            gen_ms = (time.perf_counter() - t_gen_0) * 1000.0

            current_rss = process.memory_info().rss / (1024 * 1024)
            peak_rss = max(peak_rss, current_rss)

            # -------------------------------------------------------------
            # Stage 3: Verification Dispatch
            # -------------------------------------------------------------
            if spec.verification_enabled:
                t_ver_0 = time.perf_counter()
                if spec.name == BenchmarkConfiguration.ABLATION_NO_NLI:
                    ver_result = self.verifier_pipeline_no_nli.verify(gen_result, retrieval_input)
                elif spec.name == BenchmarkConfiguration.ABLATION_NO_EVIDENCE_BUNDLING:
                    ver_result = self.verifier_pipeline_no_bundling.verify(gen_result, retrieval_input)
                else:
                    ver_result = self.verifier_pipeline.verify(gen_result, retrieval_input)
                self._sync_device()
                ver_ms = (time.perf_counter() - t_ver_0) * 1000.0

                current_rss = process.memory_info().rss / (1024 * 1024)
                peak_rss = max(peak_rss, current_rss)
            else:
                ver_ms = 0.0
                ver_result = None

        except Exception as exc:
            logger.exception(f"Error evaluating question {qid} on {spec.name.value}: {exc}")
            status = "error"
            error_msg = str(exc)

        self._sync_device()
        e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0
        final_rss = process.memory_info().rss / (1024 * 1024)
        peak_rss = max(peak_rss, final_rss)
        avail_mem = psutil.virtual_memory().available / (1024 * 1024)

        # -----------------------------------------------------------------
        # Compute Stage Metrics
        # -----------------------------------------------------------------
        ret_metrics = compute_retrieval_metrics(
            retrieved_candidates=retrieved_results,
            supporting_chunk_ids=sup_chunks,
            supporting_pages=sup_pages,
            document_filename=doc_filename,
            expected_answerability=ans_exp,
        )

        gen_answer = gen_result.answer if gen_result is not None else ""
        sources = gen_result.sources if gen_result is not None else []
        has_insufficient = gen_result.has_insufficient_evidence if gen_result is not None else False
        p_tok = gen_result.prompt_tokens if gen_result is not None else None
        c_tok = gen_result.completion_tokens if gen_result is not None else None

        gen_metrics = compute_generation_metrics(
            generated_answer=gen_answer,
            required_facts=req_facts,
            expected_answerability=ans_exp,
            sources=sources,
            supporting_chunk_ids=sup_chunks,
            supporting_pages=sup_pages,
            has_insufficient_evidence=has_insufficient,
        )

        ver_metrics = compute_verification_metrics(
            verification_report=ver_result,
            expected_answerability=ans_exp,
            supporting_chunk_ids=sup_chunks,
        )

        throughput = (
            round((c_tok / (gen_ms / 1000.0)), 2)
            if c_tok is not None and gen_ms > 0.0
            else None
        )

        ext_ms = round(ver_result.extraction_latency_ms, 2) if ver_result is not None else None
        align_ms = round(ver_result.alignment_latency_ms, 2) if ver_result is not None else None
        nli_ms = round(ver_result.nli_latency_ms, 2) if ver_result is not None else None

        res_metrics = ResourceMetrics(
            end_to_end_latency_ms=round(e2e_ms, 2),
            retrieval_latency_ms=round(retrieval_ms, 2),
            rerank_latency_ms=round(rerank_ms, 2),
            generation_latency_ms=round(gen_ms, 2),
            verification_latency_ms=round(ver_ms, 2),
            model_load_latency_ms=round(model_load_ms, 2),
            initial_rss_mb=round(initial_rss, 2),
            final_rss_mb=round(final_rss, 2),
            peak_rss_mb=round(peak_rss, 2),
            rss_delta_mb=round(final_rss - initial_rss, 2),
            available_memory_mb=round(avail_mem, 2),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            generation_throughput_tok_per_sec=throughput,
            is_truncated=False,
            claim_extraction_latency_ms=ext_ms,
            evidence_alignment_latency_ms=align_ms,
            nli_inference_latency_ms=nli_ms,
        )

        return QuestionEvaluationResult(
            question_id=qid,
            domain=domain,
            document_filename=doc_filename,
            question_type=q_type,
            expected_answerability=ans_exp,
            retrieval_metrics=ret_metrics,
            generation_metrics=gen_metrics,
            verification_metrics=ver_metrics,
            resource_metrics=res_metrics,
            status=status,
            error_message=error_msg,
            generated_answer=gen_answer,
        )


# -----------------------------------------------------------------------------
# Configuration Runner and Reporting
# -----------------------------------------------------------------------------


class BenchmarkRunner:
    """Manages multi-configuration runs, output artifact serialization, and reporting."""

    def __init__(
        self,
        engine: BenchmarkExecutionEngine,
        output_base_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.engine = engine
        self.base_dir = Path(output_base_dir or "data/evaluation/phase7b6b").resolve()

    def run_configuration(
        self,
        config: Union[BenchmarkConfiguration, str],
        dataset: dict[str, Any],
        run_id: Optional[str] = None,
        limit: Optional[int] = None,
        is_dry_run: bool = False,
    ) -> dict[str, Any]:
        """Execute all questions for a specific configuration and persist artifacts.

        Args:
            config: Target benchmark configuration.
            dataset: Verified evaluation dataset dictionary.
            run_id: Optional unique run identifier.
            limit: Optional subset limit for dry-runs.
            is_dry_run: Whether this execution is a dry-run with mock models.

        Returns:
            Dictionary with aggregated metrics and run summary.

        Raises:
            FileExistsError: If target run directory already exists and contains existing files.
        """
        spec = get_configuration_spec(config)
        if run_id is None:
            prefix = "dry_run" if is_dry_run else "run"
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            run_id = f"{prefix}_{spec.name.value}_{timestamp}"

        run_dir = self.base_dir / run_id
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(
                f"Target benchmark run directory already exists and is non-empty: {run_dir}. "
                "Overwriting existing benchmark results is strictly prohibited to prevent artifact contamination."
            )
        run_dir.mkdir(parents=True, exist_ok=True)

        questions = dataset.get("questions", [])
        if limit is not None and limit > 0:
            questions = questions[:limit]

        DRY_RUN_WARNING = "DRY RUN — SYNTHETIC MOCK DATA — NOT REAL PERFORMANCE MEASUREMENTS"

        # 1. Save metadata and configuration snapshot
        meta = collect_system_metadata()
        meta["run_id"] = run_id
        meta["configuration"] = spec.to_dict()
        meta["total_questions_in_run"] = len(questions)
        meta["is_dry_run"] = is_dry_run
        if is_dry_run:
            meta["warning"] = DRY_RUN_WARNING

        with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        with open(run_dir / "config_snapshot.json", "w", encoding="utf-8") as f:
            json.dump(spec.to_dict(), f, indent=2)

        # 2. Execute questions and stream JSONL
        results: list[QuestionEvaluationResult] = []
        jsonl_path = run_dir / "results.jsonl"

        with open(jsonl_path, "w", encoding="utf-8") as jsonl_f:
            for q_idx, q_item in enumerate(questions, start=1):
                logger.info(
                    f"[{spec.name.value}] Evaluating ({q_idx}/{len(questions)}): "
                    f"{q_item.get('question_id')}"
                )
                res = self.engine.evaluate_question(q_item, spec.name)
                results.append(res)
                rec = res.to_dict()
                rec["is_dry_run"] = is_dry_run
                if is_dry_run:
                    rec["warning"] = DRY_RUN_WARNING
                jsonl_f.write(json.dumps(rec) + "\n")
                jsonl_f.flush()

        # 3. Aggregate metrics
        summary = aggregate_benchmark_metrics(results)
        summary["run_id"] = run_id
        summary["configuration"] = spec.name.value
        summary["is_dry_run"] = is_dry_run
        if is_dry_run:
            summary["warning"] = DRY_RUN_WARNING

        with open(run_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # 4. Generate Markdown report
        markdown_text = generate_markdown_report(spec, summary, meta)
        with open(run_dir / "report.md", "w", encoding="utf-8") as f:
            f.write(markdown_text)

        logger.info(f"Configuration {spec.name.value} completed. Outputs saved to {run_dir}")
        return summary


# -----------------------------------------------------------------------------
# Markdown Report Generation
# -----------------------------------------------------------------------------


def generate_markdown_report(
    spec: ConfigurationSpec,
    summary: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    """Format evaluation outcome as a comprehensive, human-readable Markdown report."""
    micro = summary.get("micro_averages", {})
    qmacro = summary.get("question_macro_averages", {})
    domains = summary.get("domain_breakdown", {})
    macro = summary.get("unweighted_macro_averages", {})
    is_dry_run = bool(summary.get("is_dry_run") or metadata.get("is_dry_run"))

    lines: list[str] = []

    if is_dry_run:
        lines.extend([
            "> [!WARNING]",
            "> # DRY RUN — SYNTHETIC MOCK DATA — NOT REAL PERFORMANCE MEASUREMENTS",
            "> This report was generated from a synthetic dry run using mock components.",
            "> None of the performance numbers below represent actual pipeline or hardware measurements.",
            "",
        ])

    lines.extend([
        f"# AEG-RAG Phase 7B.6B Evaluation Report — {spec.name.value}",
        "",
        f"**Run ID:** `{summary.get('run_id')}`  ",
        f"**Configuration:** `{spec.name.value}`  ",
        f"**Description:** {spec.description}  ",
        f"**Timestamp:** {metadata.get('timestamp_iso')}  ",
        f"**Platform:** {metadata.get('platform')} ({metadata.get('processor')})  ",
        f"**RAM Available:** {metadata.get('available_memory_gb')} GB / {metadata.get('total_memory_gb')} GB  ",
        f"**Dataset Hash Verified:** `{metadata.get('dataset_hash_verified')}`  ",
        f"**Is Dry Run:** `{is_dry_run}`  ",
        "",
        "---",
        "",
    ])

    if spec.name == BenchmarkConfiguration.ABLATION_NO_ROUTING:
        lines.extend([
            "> [!NOTE]",
            "> This configuration compares adaptive retrieval policy selection against a fixed hybrid-plus-reranking",
            "> policy. It does not isolate routing independently from retrieval-backend selection and conditional",
            "> reranking. Candidate budget: K_cand=10, K_final=5.",
            "",
        ])

    lines.extend([
        "## 1. Summary Performance Metrics",
        "",
        "### A. Retrieval Performance (Evaluable Questions)",
        "",
        "| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |",
        "| :--- | :---: | :---: | :---: |",
    ])

    ret_micro = micro.get("retrieval", {})
    ret_qmac = qmacro.get("retrieval", {})
    ret_macro = macro.get("retrieval", {})
    for k, label in [
        ("recall_at_1", "Recall@1"),
        ("recall_at_3", "Recall@3"),
        ("recall_at_5", "Recall@5"),
        ("recall_at_10", "Recall@10"),
        ("mrr_at_5", "MRR@5"),
        ("supporting_page_accuracy", "Supporting-Page Accuracy"),
        ("supporting_chunk_accuracy", "Supporting-Chunk Accuracy"),
    ]:
        v_mic = ret_micro.get(k)
        v_qm = ret_qmac.get(k)
        v_mac = ret_macro.get(k)
        if k == "mrr_at_5":
            s_mic = "N/A (Query Mean)"
        else:
            s_mic = f"{v_mic:.4f}" if v_mic is not None else "N/A"
        s_qm = f"{v_qm:.4f}" if v_qm is not None else "N/A"
        s_mac = f"{v_mac:.4f}" if v_mac is not None else "N/A"
        lines.append(f"| {label} | {s_mic} | {s_qm} | {s_mac} |")

    lines.extend([
        "",
        "### B. Generation & Answerability Performance",
        "",
        "| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |",
        "| :--- | :---: | :---: | :---: |",
    ])

    gen_micro = micro.get("generation", {})
    gen_qmac = qmacro.get("generation", {})
    gen_macro = macro.get("generation", {})
    for k, label in [
        ("lexical_required_fact_coverage", "Lexical Fact Coverage (Continuous Proxy)"),
        ("lexical_required_fact_coverage_binary", "Lexical Fact Coverage (Binary >= 0.60)"),
        ("answerability_handling_accuracy", "Answerability Handling Accuracy"),
        ("correct_abstention_rate", "Correct Abstention Rate (Unanswerable)"),
        ("unsupported_answer_rate", "Unsupported-Answer Rate (Unanswerable)"),
        ("question_level_citation_grounding_precision", "Citation Grounding Precision (Question-Level)"),
        ("question_level_citation_grounding_recall", "Citation Grounding Recall (Question-Level)"),
    ]:
        v_mic = gen_micro.get(k)
        v_qm = gen_qmac.get(k)
        v_mac = gen_macro.get(k)
        s_mic = f"{v_mic:.4f}" if v_mic is not None else "N/A"
        s_qm = f"{v_qm:.4f}" if v_qm is not None else "N/A"
        s_mac = f"{v_mac:.4f}" if v_mac is not None else "N/A"
        lines.append(f"| {label} | {s_mic} | {s_qm} | {s_mac} |")

    lines.extend([
        "",
        "> [!NOTE]",
        "> Lexical Fact Coverage is an automated surface-token proxy, not proof of semantic correctness.",
        "> Reference facts and generated answers are preserved in results.jsonl for qualitative review.",
        "> Citation precision returns None when zero citations exist on an answer, as precision is undefined (0/0).",
        "",
        "### C. Claim-Level Verification Performance",
        "",
        "| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |",
        "| :--- | :---: | :---: | :---: |",
    ])

    ver_micro = micro.get("verification", {})
    ver_qmac = qmacro.get("verification", {})
    ver_macro = macro.get("verification", {})
    for k, label in [
        ("verification_coverage", "Verification Coverage"),
        ("supported_claim_rate", "Supported-Claim Rate (NLI Groundedness)"),
        ("contradicted_claim_rate", "Contradicted-Claim Rate"),
        ("not_enough_info_claim_rate", "Not-Enough-Info (NEI) Rate"),
        ("unverifiable_claim_rate", "Unverifiable-Claim Rate"),
        (
            "supported_claim_rate_on_unanswerable_queries",
            "Supported-Claim Rate on Unanswerable (Descriptive Conditional Rate)",
        ),
        (
            "contradicted_claim_rate_on_answerable_queries",
            "Contradicted-Claim Rate on Answerable (Descriptive Conditional Rate)",
        ),
    ]:
        v_mic = ver_micro.get(k)
        v_qm = ver_qmac.get(k)
        v_mac = ver_macro.get(k)
        s_mic = f"{v_mic:.4f}" if v_mic is not None else "N/A"
        s_qm = f"{v_qm:.4f}" if v_qm is not None else "N/A"
        s_mac = f"{v_mac:.4f}" if v_mac is not None else "N/A"
        lines.append(f"| {label} | {s_mic} | {s_qm} | {s_mac} |")

    lines.append("| Conflicting-Evidence Detection | Not Evaluated (0 conflicts) | Not Evaluated | Not Evaluated |")

    lines.extend([
        "",
        "> [!NOTE]",
        "> Aggregation Semantics:",
        "> - Micro-Average (Pooled): Raw numerators and denominators are pooled across all evaluable observations.",
        "> - Question-Macro: Arithmetic mean (1 / N_evaluable) * sum(m_i) across evaluable questions.",
        "> - Domain-Macro (Unweighted): Mean across domains (equal 1/3 weight each), where each domain",
        ">   ratio is pooled within that domain.",
        "> - MRR@5 is strictly a query-level mean reciprocal rank ((1 / N) * sum(1 / rank_i)). Reported",
        ">   under Question-Macro and Domain-Macro (N/A for pooled micro ratios).",
    ])

    lines.extend([
        "",
        "---",
        "",
        "## 2. Domain-Level Breakdown",
        "",
        "| Domain | Questions | Recall@5 | MRR@5 | Lexical Coverage | Abstention Rate | Ver. Coverage |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for d_name, d_data in domains.items():
        q_cnt = d_data.get("question_count", 0)
        d_ret = d_data.get("retrieval", {})
        d_gen = d_data.get("generation", {})
        d_ver = d_data.get("verification", {})

        r5 = f"{d_ret.get('recall_at_5'):.4f}" if d_ret.get("recall_at_5") is not None else "N/A"
        mrr = f"{d_ret.get('mrr_at_5'):.4f}" if d_ret.get("mrr_at_5") is not None else "N/A"
        fc_val = d_gen.get("lexical_required_fact_coverage")
        fc = f"{fc_val:.4f}" if fc_val is not None else "N/A"
        abs_val = d_gen.get("correct_abstention_rate")
        abs_r = f"{abs_val:.4f}" if abs_val is not None else "N/A"
        vc_val = d_ver.get("verification_coverage")
        vc = f"{vc_val:.4f}" if vc_val is not None else "N/A"

        lines.append(f"| {d_name} | {q_cnt} | {r5} | {mrr} | {fc} | {abs_r} | {vc} |")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Resource and Latency Profiles (Apple Silicon M4)",
        "",
        "| Component / Resource | Mean | Median | p95 | Min | Max |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    res = micro.get("resources", {})
    for res_k, label in [
        ("end_to_end_latency_ms", "End-to-End Latency (ms)"),
        ("retrieval_latency_ms", "Retrieval Latency (ms)"),
        ("generation_latency_ms", "Generation Latency (ms)"),
        ("verification_latency_ms", "Total Verification Latency (ms)"),
        ("claim_extraction_latency_ms", "  - Claim Extraction Latency (ms)"),
        ("evidence_alignment_latency_ms", "  - Evidence Alignment/Bundling Latency (ms)"),
        ("nli_inference_latency_ms", "  - NLI Inference Latency (ms)"),
        ("peak_rss_mb", "Process Peak RSS (MB)"),
        ("throughput_tok_per_sec", "Generation Throughput (tokens/s)"),
    ]:
        item = res.get(res_k, {})
        mean_v = item.get("mean", 0.0)
        med_v = item.get("median", 0.0)
        p95_v = item.get("p95", 0.0)
        min_v = item.get("min", 0.0)
        max_v = item.get("max", 0.0)
        lines.append(f"| {label} | {mean_v} | {med_v} | {p95_v} | {min_v} | {max_v} |")

    if spec.name == BenchmarkConfiguration.ABLATION_NO_NLI:
        lines.extend([
            "",
            "> [!NOTE]",
            "> Ablation No NLI Stage Latency Breakdown:",
            "> Claim extraction and evidence alignment/bundling were executed to prepare verifiable units.",
            "> NLI neural inference was disabled (0.0 ms), isolating verification alignment latency from "
            "model inference.",
        ])

    lines.extend([
        "",
        "> [!NOTE]",
        "> Process RSS reflects total virtual-to-resident address space of the Python process ",
        "> and does not represent direct unified GPU VRAM allocations.",
        "",
    ])

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Run Integrity Verification Helper
# -----------------------------------------------------------------------------


def verify_benchmark_run_integrity(
    runs: list[Union[Path, dict[str, Any]]],
) -> bool:
    """Verify that dry-run results are never mixed with real benchmark results.

    Args:
        runs: List of run directory Paths or loaded summary dictionaries.

    Returns:
        True if all runs have identical dry-run status.

    Raises:
        ValueError: If a mixture of dry-run and real runs is detected.
    """
    is_dry_statuses: set[bool] = set()
    for item in runs:
        if isinstance(item, Path):
            if item.is_dir():
                s_file = item / "summary_metrics.json"
                if s_file.exists():
                    with open(s_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        is_dry_statuses.add(bool(data.get("is_dry_run", False)))
            elif item.suffix == ".json":
                with open(item, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    is_dry_statuses.add(bool(data.get("is_dry_run", False)))
        elif isinstance(item, dict):
            is_dry_statuses.add(bool(item.get("is_dry_run", False)))

    if True in is_dry_statuses and False in is_dry_statuses:
        raise ValueError(
            "Integrity violation: Attempted to combine dry-run synthetic mock data with real benchmark results."
        )
    return True
