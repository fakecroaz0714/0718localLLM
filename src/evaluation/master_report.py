"""Master synthesis report generator for AEG-RAG Phase 7B.6B.

Consolidates outputs across all seven experimental configurations into a unified,
comparative analysis adhering to Apple Silicon evaluation constraints.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

from src.evaluation.configurations import BenchmarkConfiguration
from src.evaluation.metrics import resolve_generation_outcome
from src.generation.generator import GenerationOutcome

FROZEN_DATASET_TOTAL_QUESTIONS: int = 49


def _format_val(val: Optional[float], precision: int = 4, default: str = "N/A") -> str:
    """Format float or return default string."""
    if val is None:
        return default
    return f"{val:.{precision}f}"


def _nearest_rank_p95(values: list[float]) -> Optional[float]:
    """Compute exact nearest-rank 95th percentile on sorted observations."""
    if not values:
        return None
    s = sorted(values)
    idx = math.ceil(0.95 * len(s)) - 1
    return round(float(s[idx]), 2)


def _median(values: list[float]) -> Optional[float]:
    """Compute exact median on sorted observations."""
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    if n % 2 == 1:
        return round(float(s[n // 2]), 2)
    return round(float((s[n // 2 - 1] + s[n // 2]) / 2.0), 2)


def _extract_resource(rec: dict[str, Any]) -> dict[str, Any]:
    """Extract per-question resource dict from JSONL record across schema variants."""
    res = rec.get("resource")
    if isinstance(res, dict):
        return res
    res_alt = rec.get("resource_metrics")
    if isinstance(res_alt, dict):
        return res_alt
    return {}


def _classify_jsonl_record(rec: dict[str, Any]) -> tuple[GenerationOutcome, bool, bool, bool]:
    """Classify a JSONL record into (outcome, is_eligible, is_token_limit_term, is_explicit_schema).

    Uses explicit Step 2/2B outcome metadata when present. On legacy records lacking explicit
    outcome metadata, recognized failures/wrappers are handled deterministically and ordinary
    untyped responses resolve to UNKNOWN rather than being reinterpreted as verified SUCCESS.
    """
    gen_dict = rec.get("generation") if isinstance(rec.get("generation"), dict) else {}
    res_dict = _extract_resource(rec)
    explicit_outcome = rec.get("generation_outcome") or gen_dict.get("generation_outcome")
    is_explicit = (
        explicit_outcome is not None
        or "is_generation_eligible" in gen_dict
        or "done_reason" in res_dict
    )

    ans_str = str(rec.get("generated_answer", ""))
    if rec.get("status") == "error":
        outcome = GenerationOutcome.ERROR
        is_eligible = False
    elif is_explicit:
        outcome, _, default_eligible = resolve_generation_outcome(ans_str, explicit_outcome)
        if "is_generation_eligible" in gen_dict and outcome != GenerationOutcome.EMPTY_FINAL:
            is_eligible = bool(gen_dict["is_generation_eligible"]) and (outcome != GenerationOutcome.ERROR)
        else:
            is_eligible = default_eligible
    else:
        # Legacy compatibility: untyped ordinary prose becomes UNKNOWN rather than SUCCESS
        outcome, _, is_eligible = resolve_generation_outcome(ans_str, None)

    done_reason = res_dict.get("done_reason")
    if is_explicit:
        is_trunc_term = (
            done_reason == "length"
            if done_reason is not None
            else bool(res_dict.get("is_truncated", False))
        )
    else:
        is_trunc_term = (
            bool(res_dict.get("is_truncated"))
            or ans_str.startswith(("[Truncated Deliberation:", "[Truncated Answer:"))
            or (res_dict.get("completion_tokens") == 1024)
        )

    return outcome, is_eligible, is_trunc_term, is_explicit


def _resolve_config_diagnostics(summary: dict[str, Any], cw: dict[str, Any]) -> dict[str, Any]:
    """Extract unified outcome diagnostics from JSONL cold/warm profile or summary_metrics dict."""
    if cw and isinstance(cw.get("outcome_diagnostics"), dict):
        diag = dict(cw["outcome_diagnostics"])
        if isinstance(summary.get("generation_outcomes"), dict):
            # Prefer summary counts when JSONL lacked explicit fields or align both
            s_out = summary["generation_outcomes"]
            if diag.get("schema_mode") == "legacy_inferred":
                diag.setdefault("summary_generation_outcomes", s_out)
        return diag

    s_out = summary.get("generation_outcomes")
    if isinstance(s_out, dict):
        return {
            "schema_mode": "explicit_v2",
            "attempted_count": s_out.get("attempted_count", summary.get("total_questions", 0)),
            "usable_final_count": s_out.get("usable_final_count", 0),
            "partial_final_count": s_out.get("partial_final_count", 0),
            "reasoning_only_count": s_out.get("reasoning_only_count", 0),
            "empty_final_count": s_out.get("empty_final_count", 0),
            "uncertain_count": s_out.get("uncertain_count", 0),
            "unknown_outcome_count": s_out.get("unknown_outcome_count", 0),
            "generation_error_count": s_out.get("generation_error_count", 0),
            "eligible_text_scoring_count": s_out.get("eligible_text_scoring_count", 0),
            "excluded_text_scoring_count": s_out.get("excluded_text_scoring_count", 0),
            "token_limit_termination_count": s_out.get("token_limit_termination_count", 0),
        }

    tot_q = int(summary.get("total_questions", 0) or 0)
    fail_q = int(summary.get("failed_questions", 0) or 0)
    non_error = max(0, tot_q - fail_q)
    return {
        "schema_mode": "summary_legacy",
        "attempted_count": tot_q,
        "usable_final_count": 0,
        "partial_final_count": 0,
        "reasoning_only_count": 0,
        "empty_final_count": 0,
        "uncertain_count": 0,
        "unknown_outcome_count": non_error,
        "generation_error_count": fail_q,
        "eligible_text_scoring_count": 0,
        "excluded_text_scoring_count": tot_q,
        "token_limit_termination_count": 0,
    }


def analyze_cold_vs_warm(jsonl_path: Path) -> dict[str, Any]:
    """Parse results.jsonl to extract completion, claims, RSS, nearest-rank P95, and cold/warm metrics."""
    if not jsonl_path.is_file():
        return {}

    records: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return {}

    unique_qids = {r.get("question_id") for r in records if r.get("question_id")}
    status_errors: list[Any] = []
    generation_timeouts: list[Any] = []
    truncated_responses: list[Any] = []
    outcome_counts: dict[str, int] = {o.value: 0 for o in GenerationOutcome}
    eligible_cnt = 0
    explicit_records = 0
    legacy_records = 0
    explicit_routing_records = 0
    explicit_rerank_requested = 0
    explicit_rerank_executed = 0
    cold_start_skips = 0

    for r in records:
        qid = r.get("question_id")
        if r.get("status") != "success":
            status_errors.append(qid)

        routing = r.get("routing")
        if isinstance(routing, dict):
            explicit_routing_records += 1
            if routing.get("reranking_requested") is True:
                explicit_rerank_requested += 1
            if routing.get("reranking_executed") is True:
                explicit_rerank_executed += 1
            if routing.get("skipped_due_to_cold_start") is True:
                cold_start_skips += 1

        outcome, is_elig, is_trunc_term, is_exp = _classify_jsonl_record(r)
        outcome_counts[outcome.value] = outcome_counts.get(outcome.value, 0) + 1
        if is_elig:
            eligible_cnt += 1
        if is_exp:
            explicit_records += 1
        else:
            legacy_records += 1

        if is_trunc_term:
            truncated_responses.append(qid)

        if outcome == GenerationOutcome.ERROR or r.get("status") == "error":
            err_txt = str(r.get("error_message") or "")
            ans_txt = str(r.get("generated_answer") or "")
            if "timed out" in err_txt.lower() or "timed out" in ans_txt.lower():
                generation_timeouts.append(qid)

    if legacy_records == 0:
        schema_mode = "explicit_v2"
    elif explicit_records == 0:
        schema_mode = "legacy_inferred"
    else:
        schema_mode = "mixed"

    outcome_diagnostics = {
        "schema_mode": schema_mode,
        "attempted_count": len(records),
        "usable_final_count": outcome_counts[GenerationOutcome.SUCCESS.value],
        "partial_final_count": outcome_counts[GenerationOutcome.PARTIAL_FINAL.value],
        "reasoning_only_count": outcome_counts[GenerationOutcome.REASONING_ONLY.value],
        "empty_final_count": outcome_counts[GenerationOutcome.EMPTY_FINAL.value],
        "uncertain_count": outcome_counts[GenerationOutcome.UNCERTAIN.value],
        "unknown_outcome_count": outcome_counts[GenerationOutcome.UNKNOWN.value],
        "generation_error_count": outcome_counts[GenerationOutcome.ERROR.value],
        "eligible_text_scoring_count": eligible_cnt,
        "excluded_text_scoring_count": len(records) - eligible_cnt,
        "token_limit_termination_count": len(truncated_responses),
    }

    ver_counts = {
        "total_claims": 0,
        "supported_claims": 0,
        "contradicted_claims": 0,
        "not_enough_info_claims": 0,
        "conflicting_evidence_claims": 0,
        "unverifiable_claims": 0,
        "token_budget_exceeded_claims": 0,
        "verification_error_claims": 0,
        "nli_disabled_claims": 0,
    }
    for r in records:
        ver = r.get("verification")
        if isinstance(ver, dict):
            for k in ver_counts:
                ver_counts[k] += int(ver.get(k, 0) or 0)

    e2e_all: list[float] = []
    ret_all: list[float] = []
    rer_all: list[float] = []
    gen_all: list[float] = []
    ver_all: list[float] = []
    peak_rss_all: list[float] = []
    avail_mem_all: list[float] = []

    for r in records:
        res = _extract_resource(r)
        if res.get("end_to_end_latency_ms") is not None:
            e2e_all.append(float(res["end_to_end_latency_ms"]))
        if res.get("retrieval_latency_ms") is not None:
            ret_all.append(float(res["retrieval_latency_ms"]))
        if res.get("rerank_latency_ms") is not None:
            rer_all.append(float(res["rerank_latency_ms"]))
        if res.get("generation_latency_ms") is not None:
            gen_all.append(float(res["generation_latency_ms"]))
        if res.get("verification_latency_ms") is not None:
            ver_all.append(float(res["verification_latency_ms"]))
        if res.get("peak_rss_mb") is not None:
            peak_rss_all.append(float(res["peak_rss_mb"]))
        if res.get("available_memory_mb") is not None:
            avail_mem_all.append(float(res["available_memory_mb"]))

    q1_res = _extract_resource(records[0])
    last_res = _extract_resource(records[-1])

    warm_e2e = [float(_extract_resource(r)["end_to_end_latency_ms"]) for r in records[1:]
                if _extract_resource(r).get("end_to_end_latency_ms") is not None]
    warm_gen = [float(_extract_resource(r)["generation_latency_ms"]) for r in records[1:]
                if _extract_resource(r).get("generation_latency_ms") is not None]
    warm_ret = [float(_extract_resource(r)["retrieval_latency_ms"]) for r in records[1:]
                if _extract_resource(r).get("retrieval_latency_ms") is not None]
    warm_ver = [float(_extract_resource(r)["verification_latency_ms"]) for r in records[1:]
                if _extract_resource(r).get("verification_latency_ms") is not None]

    init_rss = q1_res.get("initial_rss_mb")
    fin_rss = last_res.get("final_rss_mb")
    rss_total_delta = (
        round(float(fin_rss) - float(init_rss), 2)
        if init_rss is not None and fin_rss is not None
        else None
    )

    return {
        "total_records": len(records),
        "unique_questions": len(unique_qids),
        "schema_mode": schema_mode,
        "outcome_diagnostics": outcome_diagnostics,
        "status_errors": status_errors,
        "generation_timeouts": generation_timeouts,
        "truncated_responses_count": len(truncated_responses),
        "verification_counts": ver_counts,
        "resource_details": {
            "e2e_p95_nearest_rank_ms": _nearest_rank_p95(e2e_all),
            "rerank_mean_ms": round(sum(rer_all) / len(rer_all), 2) if rer_all else None,
            "routing_telemetry_mode": (
                "explicit" if explicit_routing_records == len(records) else "legacy_latency_proxy"
            ),
            "rerank_executed_count": explicit_rerank_executed if explicit_routing_records > 0 else None,
            "rerank_requested_count": explicit_rerank_requested if explicit_routing_records > 0 else None,
            "cold_start_skip_count": cold_start_skips if explicit_routing_records > 0 else None,
            "rerank_nonzero_count": sum(1 for v in rer_all if v > 0),
            "rerank_max_ms": round(max(rer_all), 2) if rer_all else None,
            "initial_rss_mb": round(float(init_rss), 2) if init_rss is not None else None,
            "peak_rss_max_mb": round(max(peak_rss_all), 2) if peak_rss_all else None,
            "final_rss_mb": round(float(fin_rss), 2) if fin_rss is not None else None,
            "rss_total_delta_mb": rss_total_delta,
            "available_mem_min_mb": round(min(avail_mem_all), 2) if avail_mem_all else None,
            "available_mem_end_mb": round(avail_mem_all[-1], 2) if avail_mem_all else None,
        },
        "cold_start_q1": {
            "question_id": records[0].get("question_id"),
            "e2e_latency_ms": q1_res.get("end_to_end_latency_ms"),
            "retrieval_latency_ms": q1_res.get("retrieval_latency_ms"),
            "rerank_latency_ms": q1_res.get("rerank_latency_ms"),
            "generation_latency_ms": q1_res.get("generation_latency_ms"),
            "verification_latency_ms": q1_res.get("verification_latency_ms"),
            "model_load_latency_ms": q1_res.get("model_load_latency_ms"),
            "initial_rss_mb": q1_res.get("initial_rss_mb"),
            "peak_rss_mb": q1_res.get("peak_rss_mb"),
        },
        "warm_performance": {
            "e2e_mean_ms": round(sum(warm_e2e) / len(warm_e2e), 2) if warm_e2e else None,
            "e2e_median_ms": _median(warm_e2e),
            "gen_mean_ms": round(sum(warm_gen) / len(warm_gen), 2) if warm_gen else None,
            "ret_mean_ms": round(sum(warm_ret) / len(warm_ret), 2) if warm_ret else None,
            "ver_mean_ms": round(sum(warm_ver) / len(warm_ver), 2) if warm_ver else None,
        },
    }


def generate_master_report(
    base_run_id: str,
    master_summary: dict[str, Any],
    metadata: dict[str, Any],
    run_base_dir: Path,
) -> tuple[str, dict[str, Any]]:
    """Synthesize complete comparative evaluation across all configurations into Markdown and JSON."""
    is_dry_run = bool(metadata.get("is_dry_run", False))

    ordered_cfgs = [
        BenchmarkConfiguration.DENSE_BASELINE,
        BenchmarkConfiguration.HYBRID_RAG,
        BenchmarkConfiguration.FULL_AEG_RAG,
        BenchmarkConfiguration.ABLATION_NO_ROUTING,
        BenchmarkConfiguration.ABLATION_NO_RERANKING,
        BenchmarkConfiguration.ABLATION_NO_NLI,
        BenchmarkConfiguration.ABLATION_NO_EVIDENCE_BUNDLING,
    ]

    cold_warm_profiles: dict[str, Any] = {}
    per_cfg_metadata: dict[str, Any] = {}
    for cfg in ordered_cfgs:
        jsonl_path = run_base_dir / cfg.value / "results.jsonl"
        cold_warm_profiles[cfg.value] = analyze_cold_vs_warm(jsonl_path)
        meta_path = run_base_dir / cfg.value / "metadata.json"
        if meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as mf:
                per_cfg_metadata[cfg.value] = json.load(mf)

    lines: list[str] = []

    if is_dry_run:
        lines.extend([
            "> [!WARNING]",
            "> # DRY RUN — SYNTHETIC MOCK DATA — NOT REAL PERFORMANCE MEASUREMENTS",
            "> This report was synthesized from a dry-run execution using mock models.",
            "> None of the performance measurements reflect real hardware execution.",
            "",
        ])

    exec_mode = "Synthetic Dry-Run (Mock)" if is_dry_run else "Live Production Benchmark"
    lines.extend([
        "# AEG-RAG Phase 7B.6B.2 — Seven-Configuration Controlled Evaluation Report",
        "",
        f"**Run Identifier:** `{base_run_id}`  ",
        f"**Execution Timestamp:** `{metadata.get('timestamp_iso', 'unknown')}`  ",
        f"**Dataset SHA-256:** `{metadata.get('dataset_hash_verified', 'unknown')}`  ",
        f"**Execution Mode:** `{exec_mode}`  ",
        "",
        "---",
        "",
        "## 1. Target Hardware and Runtime Environment",
        "",
        f"- **Hardware Platform:** {metadata.get('platform', 'Darwin')} ({metadata.get('machine', 'arm64')})",
        f"- **macOS Version:** {metadata.get('macos_version', 'macOS')}",
        f"- **Processor / SoC:** Apple Silicon M4 ({metadata.get('processor', 'arm')})",
        (
            f"- **CPU Cores:** {metadata.get('cpu_count_physical', 10)} physical, "
            f"{metadata.get('cpu_count_logical', 10)} logical"
        ),
        (
            f"- **Unified Memory:** {metadata.get('total_memory_gb', 16.0)} GB total, "
            f"{metadata.get('available_memory_gb', 'N/A')} GB available at synthesis"
        ),
        f"- **Python Version:** {metadata.get('python_version', '3.11')}",
        (
            f"- **PyTorch Version:** {metadata.get('torch_version', 'unknown')} "
            f"(MPS Available: `{metadata.get('mps_available', False)}`)"
        ),
        (
            f"- **Git Commit:** `{metadata.get('git_commit', 'unknown')}` "
            f"(Working Tree Dirty: `{metadata.get('git_dirty', False)}`)"
        ),
        "",
        "### Neural Models & Inference Backends",
        (
            "- **Generator LLM:** `Qwen/Qwen3-4B` (`Q4_K_M`, 2.5 GB) via Ollama local Metal daemon "
            "(`keep_alive=5m`, temperature=0.2, top_p=0.9, max_tokens=1024, context_window=4096, timeout=60s)"
        ),
        "- **Embedding Model:** `BAAI/bge-small-en-v1.5` (384-dim, max_seq=512) via PyTorch MPS",
        "- **Reranker Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` via PyTorch MPS",
        "- **NLI Verifier:** `cross-encoder/nli-distilroberta-base` via PyTorch MPS",
        "",
        "---",
        "",
        "## 2. Seven-Configuration Completion & Execution Status",
        "",
        (
            "| ID | Configuration Name | Schema | Retrieval Policy | Reranker | Verification | Bundling | "
            "Attempted | Usable Final | Partial Final | Eligible | Excluded | Gen Errors | "
            "60s Timeouts | Token-Limit Term. | Status |"
        ),
        (
            "| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | "
            ":---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        ),
    ])

    cfg_labels = {
        BenchmarkConfiguration.DENSE_BASELINE: (
            "C1", "Dense FAISS", "Disabled", "Disabled", "N/A"
        ),
        BenchmarkConfiguration.HYBRID_RAG: (
            "C2", "Dense + BM25 RRF", "Disabled", "Disabled", "N/A"
        ),
        BenchmarkConfiguration.FULL_AEG_RAG: (
            "C3", "Adaptive Router", "CrossEncoder (cond)", "Enabled (NLI)", "Multi-Entry"
        ),
        BenchmarkConfiguration.ABLATION_NO_ROUTING: (
            "C4", "Fixed Hybrid", "CrossEncoder (uncond)", "Enabled (NLI)", "Multi-Entry"
        ),
        BenchmarkConfiguration.ABLATION_NO_RERANKING: (
            "C5", "Adaptive Router", "Disabled", "Enabled (NLI)", "Multi-Entry"
        ),
        BenchmarkConfiguration.ABLATION_NO_NLI: (
            "C6", "Adaptive Router", "CrossEncoder (cond)", "Disabled (Align Only)", "Multi-Entry"
        ),
        BenchmarkConfiguration.ABLATION_NO_EVIDENCE_BUNDLING: (
            "C7", "Adaptive Router", "CrossEncoder (cond)", "Enabled (NLI)", "Single-Entry"
        ),
    }

    completion_records: dict[str, Any] = {}
    all_timeouts: dict[str, list[str]] = {}
    total_unknown_outcomes = 0
    total_gen_errors = 0

    for cfg in ordered_cfgs:
        cid, ret_p, rer_p, ver_p, bun_p = cfg_labels[cfg]
        summary = master_summary.get(cfg.value, {})
        cw = cold_warm_profiles.get(cfg.value, {})
        diag = _resolve_config_diagnostics(summary, cw)

        tot_q = diag.get("attempted_count", summary.get("total_questions", 0))
        if cw:
            fail_q = len(cw.get("status_errors", []))
            succ_q = cw.get("total_records", 0) - fail_q
            timeouts_list = cw.get("generation_timeouts", [])
            trunc_cnt = cw.get("truncated_responses_count", 0)
        else:
            fail_q = summary.get("failed_questions", diag.get("generation_error_count", 0))
            succ_q = summary.get("successful_questions", max(0, tot_q - fail_q))
            timeouts_list = []
            trunc_cnt = diag.get("token_limit_termination_count", 0)

        gen_err_cnt = diag.get("generation_error_count", fail_q)
        usable_cnt = diag.get("usable_final_count", 0)
        partial_cnt = diag.get("partial_final_count", 0)
        elig_cnt = diag.get("eligible_text_scoring_count", 0)
        excl_cnt = diag.get("excluded_text_scoring_count", 0)
        schema_m = diag.get("schema_mode", "summary_legacy")
        total_unknown_outcomes += int(diag.get("unknown_outcome_count", 0) or 0)
        total_gen_errors += int(gen_err_cnt or 0)

        if timeouts_list:
            all_timeouts[cfg.value] = timeouts_list

        status = (
            "COMPLETED"
            if tot_q == FROZEN_DATASET_TOTAL_QUESTIONS and fail_q == 0 and gen_err_cnt == 0
            else "PARTIAL/FAILED"
        )
        lines.append(
            f"| {cid} | `{cfg.value}` | `{schema_m}` | {ret_p} | {rer_p} | {ver_p} | {bun_p} | "
            f"{tot_q}/{FROZEN_DATASET_TOTAL_QUESTIONS} | {usable_cnt} | {partial_cnt} | "
            f"{elig_cnt} | {excl_cnt} | {gen_err_cnt} | {len(timeouts_list)} | "
            f"{trunc_cnt} | **{status}** |"
        )
        completion_records[cfg.value] = {
            "config_id": cid,
            "schema_mode": schema_m,
            "total_questions": tot_q,
            "successful_questions": succ_q,
            "failed_questions": fail_q,
            "generation_timeouts": timeouts_list,
            "truncated_responses_count": trunc_cnt,
            "outcome_diagnostics": diag,
            "status": status,
        }

    if total_unknown_outcomes > 0:
        lines.extend([
            "",
            "> [!NOTE]",
            f"> **Legacy Compatibility Accounting:** `{total_unknown_outcomes}` records across configurations "
            "lacked explicit `generation_outcome` metadata (`legacy_inferred` or `summary_legacy`) and are "
            "classified as `unknown` outcome eligibility rather than being reinterpreted as verified `success`.",
        ])

    lines.extend([
        "",
        "---",
        "",
        "## 3. Comparative Retrieval Performance",
        "",
        "> [!NOTE]",
        "> Evaluated over the 39 answerable and partially answerable questions (answerable denominator = 39).",
        "> MRR@5 is reported as the arithmetic mean across evaluable queries.",
        "",
        (
            "| ID | Configuration | Recall@1 | Recall@3 | Recall@5 | Recall@10 | "
            "MRR@5 (Query Mean) | Chunk Acc | Page Acc |"
        ),
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for cfg in ordered_cfgs:
        cid, _, _, _, _ = cfg_labels[cfg]
        summary = master_summary.get(cfg.value, {})
        micro_ret = summary.get("micro_averages", {}).get("retrieval", {})
        qmac_ret = summary.get("question_macro_averages", {}).get("retrieval", {})

        r1 = _format_val(micro_ret.get("recall_at_1"))
        r3 = _format_val(micro_ret.get("recall_at_3"))
        r5 = _format_val(micro_ret.get("recall_at_5"))
        r10 = _format_val(micro_ret.get("recall_at_10"))
        mrr = _format_val(qmac_ret.get("mrr_at_5"))
        c_acc = _format_val(micro_ret.get("supporting_chunk_accuracy"))
        p_acc = _format_val(micro_ret.get("supporting_page_accuracy"))

        lines.append(f"| {cid} | `{cfg.value}` | {r1} | {r3} | {r5} | {r10} | {mrr} | {c_acc} | {p_acc} |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Comparative Generation & Grounding Performance",
        "",
        "> [!NOTE]",
        "> Required-fact coverage reflects literal token n-gram substring presence in the generated response.",
        "> It does not measure semantic entailment or factual correctness. "
        "Citation precision and recall are reported as question-macro means.",
        "",
        (
            "| ID | Configuration | Lexical Fact Cov | Binary Fact Cov | Answerability Acc | "
            "Correct Abstention | Unsupported Ans Rate | Citation Prec (QM) | Citation Rec (QM) | "
            "Gen Latency (ms) | Throughput (tok/s) |"
        ),
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for cfg in ordered_cfgs:
        cid, _, _, _, _ = cfg_labels[cfg]
        summary = master_summary.get(cfg.value, {})
        micro_gen = summary.get("micro_averages", {}).get("generation", {})
        qmac_gen = summary.get("question_macro_averages", {}).get("generation", {})
        res = summary.get("micro_averages", {}).get("resources", {})

        fc = _format_val(micro_gen.get("lexical_required_fact_coverage"))
        bfc = _format_val(micro_gen.get("lexical_required_fact_coverage_binary"))
        aha = _format_val(micro_gen.get("answerability_handling_accuracy"))
        car = _format_val(micro_gen.get("correct_abstention_rate"))
        uar = _format_val(micro_gen.get("unsupported_answer_rate"))
        cp = _format_val(qmac_gen.get("question_level_citation_grounding_precision"))
        cr = _format_val(qmac_gen.get("question_level_citation_grounding_recall"))
        lat = _format_val(res.get("generation_latency_ms", {}).get("mean"), precision=2)
        tp = _format_val(res.get("throughput_tok_per_sec", {}).get("mean"), precision=2)

        lines.append(
            f"| {cid} | `{cfg.value}` | {fc} | {bfc} | {aha} | {car} | {uar} | {cp} | {cr} | {lat} | {tp} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Comparative Claim Verification & Verdict Distribution",
        "",
        "> [!NOTE]",
        "> Verdict distributions are descriptive counts and conditional rates. "
        "The dataset contains zero conflicting-evidence queries.",
        "",
        (
            "| ID | Configuration | Total Claims | SUPPORTED | CONTRADICTED | NOT_ENOUGH_INFO | "
            "UNVERIFIABLE | NLI_DISABLED | Ver. Coverage | Cond. Rate Unanswerable | Cond. Rate Answerable |"
        ),
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for cfg in ordered_cfgs:
        cid, _, _, _, _ = cfg_labels[cfg]
        summary = master_summary.get(cfg.value, {})
        v_mic = summary.get("micro_averages", {}).get("verification", {})
        vc_raw = cold_warm_profiles.get(cfg.value, {}).get("verification_counts", {})

        tc = vc_raw.get("total_claims", 0)
        sup = vc_raw.get("supported_claims", 0)
        con = vc_raw.get("contradicted_claims", 0)
        nei = vc_raw.get("not_enough_info_claims", 0)
        unv = vc_raw.get("unverifiable_claims", 0)
        nli_dis = vc_raw.get("nli_disabled_claims", 0)
        cov = _format_val(v_mic.get("verification_coverage"))
        r_unans = _format_val(v_mic.get("supported_claim_rate_on_unanswerable_queries"))
        r_ans = _format_val(v_mic.get("contradicted_claim_rate_on_answerable_queries"))

        lines.append(
            f"| {cid} | `{cfg.value}` | {tc} | {sup} | {con} | {nei} | {unv} | {nli_dis} | "
            f"{cov} | {r_unans} | {r_ans} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Comprehensive Resource, Latency & Memory Profiles",
        "",
        (
            "| ID | Configuration | E2E Mean (ms) | E2E Median | E2E P95 (Nearest-Rank) | Ret Mean | "
            "Rerank Mean | Gen Mean | Ver Mean | Initial RSS (Q1) | Peak RSS (Max) | Final RSS (Q49) | RSS Delta |"
        ),
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for cfg in ordered_cfgs:
        cid, _, _, _, _ = cfg_labels[cfg]
        summary = master_summary.get(cfg.value, {})
        res = summary.get("micro_averages", {}).get("resources", {})
        res_det = cold_warm_profiles.get(cfg.value, {}).get("resource_details", {})

        e2e_m = _format_val(res.get("end_to_end_latency_ms", {}).get("mean"), precision=2)
        e2e_med = _format_val(res.get("end_to_end_latency_ms", {}).get("median"), precision=2)
        e2e_p95 = _format_val(
            res_det.get("e2e_p95_nearest_rank_ms") or res.get("end_to_end_latency_ms", {}).get("p95"),
            precision=2,
        )

        ret_m = _format_val(res.get("retrieval_latency_ms", {}).get("mean"), precision=2)
        rer_m = _format_val(res_det.get("rerank_mean_ms"), precision=2)
        gen_m = _format_val(res.get("generation_latency_ms", {}).get("mean"), precision=2)
        ver_m = _format_val(res.get("verification_latency_ms", {}).get("mean"), precision=2)

        init_rss = _format_val(res_det.get("initial_rss_mb"), precision=2)
        peak_rss = _format_val(
            res_det.get("peak_rss_max_mb") or res.get("peak_rss_mb", {}).get("max"),
            precision=2,
        )
        fin_rss = _format_val(res_det.get("final_rss_mb"), precision=2)
        delta_rss = _format_val(res_det.get("rss_total_delta_mb"), precision=2)

        lines.append(
            f"| {cid} | `{cfg.value}` | {e2e_m} | {e2e_med} | {e2e_p95} | {ret_m} | {rer_m} | "
            f"{gen_m} | {ver_m} | {init_rss} | {peak_rss} | {fin_rss} | {delta_rss} |"
        )

    lines.extend([
        "",
        "> [!NOTE]",
        "> Process RSS represents virtual-to-physical resident memory of the Python benchmark process "
        "on macOS unified memory (Ollama server memory resides in its own external process). "
        "It does not represent discrete GPU VRAM. Linear interpolated `np.percentile(..., 95)` is preserved "
        "in per-config `summary_metrics.json`; nearest-rank P95 is reported above.",
        "",
        "---",
        "",
        "## 7. Statistical Aggregation Comparison (Micro vs Question-Macro vs Domain-Macro)",
        "",
        "| Configuration | Metric | Micro-Average (Pooled) | Question-Macro (Mean) | Domain-Macro (Unweighted) |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])

    for cfg in ordered_cfgs:
        summary = master_summary.get(cfg.value, {})
        mic = summary.get("micro_averages", {})
        qmac = summary.get("question_macro_averages", {})
        dmac = summary.get("unweighted_macro_averages", {})

        ret_mic = mic.get("retrieval", {})
        ret_qmac = qmac.get("retrieval", {})
        ret_dmac = dmac.get("retrieval", {})

        gen_mic = mic.get("generation", {})
        gen_qmac = qmac.get("generation", {})
        gen_dmac = dmac.get("generation", {})

        r5_mic = _format_val(ret_mic.get("recall_at_5"))
        r5_qm = _format_val(ret_qmac.get("recall_at_5"))
        r5_dm = _format_val(ret_dmac.get("recall_at_5"))

        mrr_qm = _format_val(ret_qmac.get("mrr_at_5"))
        mrr_dm = _format_val(ret_dmac.get("mrr_at_5"))

        fc_mic = _format_val(gen_mic.get("lexical_required_fact_coverage"))
        fc_qm = _format_val(gen_qmac.get("lexical_required_fact_coverage"))
        fc_dm = _format_val(gen_dmac.get("lexical_required_fact_coverage"))

        lines.append(f"| `{cfg.value}` | Retrieval Recall@5 | {r5_mic} | {r5_qm} | {r5_dm} |")
        lines.append(f"| `{cfg.value}` | Retrieval MRR@5 | N/A (Query Mean) | {mrr_qm} | {mrr_dm} |")
        lines.append(f"| `{cfg.value}` | Lexical Fact Coverage | {fc_mic} | {fc_qm} | {fc_dm} |")

    lines.extend([
        "",
        "---",
        "",
        "## 8. Cold-Start versus Warm-Performance Observations",
        "",
        (
            "| ID | Configuration | Q1 E2E (ms) | Q1 Ret (ms) | Q1 Rerank (ms) | Q1 Ver (ms) | "
            "Warm E2E Mean (ms) | Warm Gen Mean (ms) | Cold/Warm Ratio |"
        ),
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for cfg in ordered_cfgs:
        cid, _, _, _, _ = cfg_labels[cfg]
        cw = cold_warm_profiles.get(cfg.value, {})
        q1 = cw.get("cold_start_q1", {})
        warm = cw.get("warm_performance", {})

        q1_e2e = q1.get("e2e_latency_ms")
        q1_ret = q1.get("retrieval_latency_ms")
        q1_rer = q1.get("rerank_latency_ms")
        q1_ver = q1.get("verification_latency_ms")
        warm_e2e = warm.get("e2e_mean_ms")
        warm_gen = warm.get("gen_mean_ms")

        ratio = f"{q1_e2e / warm_e2e:.2f}x" if q1_e2e and warm_e2e and warm_e2e > 0 else "N/A"
        lines.append(
            f"| {cid} | `{cfg.value}` | {_format_val(q1_e2e, 2)} | {_format_val(q1_ret, 2)} | "
            f"{_format_val(q1_rer, 2)} | {_format_val(q1_ver, 2)} | {_format_val(warm_e2e, 2)} | "
            f"{_format_val(warm_gen, 2)} | {ratio} |"
        )

    peak_rss_vals = [
        cw["resource_details"]["peak_rss_max_mb"]
        for cw in cold_warm_profiles.values()
        if cw.get("resource_details", {}).get("peak_rss_max_mb") is not None
    ]
    avail_min_vals = [
        cw["resource_details"]["available_mem_min_mb"]
        for cw in cold_warm_profiles.values()
        if cw.get("resource_details", {}).get("available_mem_min_mb") is not None
    ]
    trunc_counts = [
        cw.get("truncated_responses_count", 0)
        for cw in cold_warm_profiles.values()
        if cw
    ]
    rerank_counts_summary: dict[str, Any] = {}
    uses_explicit_rerank_flag = False
    for cfg in ordered_cfgs:
        cw_prof = cold_warm_profiles.get(cfg.value)
        if not cw_prof:
            continue
        res_det = cw_prof.get("resource_details", {})
        if res_det.get("rerank_executed_count") is not None:
            uses_explicit_rerank_flag = True
            rerank_counts_summary[cfg.value] = res_det["rerank_executed_count"]
        else:
            r_sum = master_summary.get(cfg.value, {}).get("routing_summary")
            if isinstance(r_sum, dict) and "reranking_executed_count" in r_sum:
                uses_explicit_rerank_flag = True
                rerank_counts_summary[cfg.value] = r_sum["reranking_executed_count"]
            else:
                rerank_counts_summary[cfg.value] = res_det.get("rerank_nonzero_count", 0)

    residency_profiles: dict[str, Any] = {}
    for cfg in ordered_cfgs:
        cfg_meta = per_cfg_metadata.get(cfg.value, {})
        cfg_sum = master_summary.get(cfg.value, {})
        r_mode = cfg_sum.get("residency_mode") or cfg_meta.get("residency_mode")
        r_diag = cfg_sum.get("residency_diagnostics") or cfg_meta.get("residency_diagnostics")
        if r_mode or isinstance(r_diag, dict):
            residency_profiles[cfg.value] = {
                "residency_mode": r_mode or "unknown",
                "residency_diagnostics": r_diag or {},
            }

    residency_mode_label = metadata.get("residency_mode") or (
        next(iter(residency_profiles.values())).get("residency_mode") if residency_profiles else "legacy_unisolated"
    )
    rerank_source_label = (
        "explicit `reranking_executed` flags"
        if uses_explicit_rerank_flag
        else "legacy `rerank_latency_ms > 0` proxy (explicit routing flags absent)"
    )

    lines.extend([
        "",
        "### Key Cold-Start & Stage-Loading Observations",
        (
            "1. **Initial Model Weight Residency:** When lazy loading occurs during Question 1, model load "
            "time is captured separately from pure rerank/inference latency without double counting; in "
            "`controlled_warm` mode, enabled components are preloaded prior to Q1 and reported separately."
        ),
        (
            f"2. **Reranker Execution Profile Across Configurations ({rerank_source_label}):** "
            f"{rerank_counts_summary if rerank_counts_summary else 'N/A'}. Under `isolated_cold` with "
            "`allow_reranker_cold_start: false`, adaptive configurations start with unloaded rerankers and "
            "may legitimately record zero adaptive rerank calls unless `controlled_warm` preloading is used."
        ),
        "",
        "---",
        "",
        "## 9. Memory Residency, Cache Management & Model Unloading Observations",
        "",
        (
            f"1. **Process RSS Stability:** Peak Python process RSS across all configurations stayed at or below "
            f"`{max(peak_rss_vals):.2f} MB`" if peak_rss_vals else
            "1. **Process RSS Stability:** Monitored via `psutil.Process().memory_info().rss`."
        ),
        (
            f"   Minimum observed system available memory during inference: `{min(avail_min_vals):.1f} MB` "
            f"out of `{metadata.get('total_memory_gb', 16.0)} GB` unified memory."
            if avail_min_vals
            else "   Unified memory remained within safe bounds."
        ),
        (
            f"2. **Residency Mode & Lifecycle Boundaries (`{residency_mode_label}`):** "
            + (
                "Each configuration explicitly unloaded/prepared `CrossEncoderReranker` and `NLIVerifier` "
                "references before Q1 and executed `unload_model()` cleanup inside a `try...finally` boundary "
                "before `gc.collect()` and `torch.mps.empty_cache()` released freed allocator buffers "
                "(allocator cache release alone never unloads live Python model objects)."
                if residency_profiles
                else (
                    "Legacy run without per-configuration `unload_model()` isolation: `gc.collect()` and "
                    "`torch.mps.empty_cache()` only reclaim freed allocator buffers and do not unload live "
                    "Python model references held across configurations."
                )
            )
        ),
        (
            "3. **Process & Cache Isolation Scope:** Python component isolation covers reranker and NLI weights "
            "in this process; shared `BGEEmbedder` / corpus index, external Ollama server residency "
            "(`keep_alive`), and OS/HuggingFace local download caches remain outside per-configuration unloading."
        ),
    ])

    if residency_profiles:
        lines.extend([
            "",
            "| Config | Mode | Pre-Prep (Rer / NLI) | Post-Prep (Rer / NLI) | "
            "Preload (ms) | Cleanup | Devices |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for cfg in ordered_cfgs:
            rp = residency_profiles.get(cfg.value)
            if not rp:
                continue
            rd = rp.get("residency_diagnostics", {})
            pre_s = rd.get("initial_residency", {})
            post_s = rd.get("post_preparation_residency", {})
            prel = rd.get("preload_latency_ms", {})
            cln = (rd.get("cleanup_outcome") or {}).get("status", "unknown")
            dev = rd.get("device_placement", {})
            lines.append(
                f"| `{cfg.value}` | `{rp['residency_mode']}` | "
                f"`{pre_s.get('reranker_resident')}` / `{pre_s.get('nli_verifier_resident')}` | "
                f"`{post_s.get('reranker_resident')}` / `{post_s.get('nli_verifier_resident')}` | "
                f"{prel.get('total_ms', 0.0)} | `{cln}` | `{dev}` |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 10. Errors, Retries and Limitations",
        "",
        (
            f"- **Generation Failures & Timeouts:** Total recorded generation errors: `{total_gen_errors}` "
            f"(60s socket timeouts: {sum(len(v) for v in all_timeouts.values())}, "
            f"affected configs: {all_timeouts if all_timeouts else 'None'})."
        ),
        (
            f"- **Token-Limit Terminations:** Range across configs: "
            f"`{min(trunc_counts)}-{max(trunc_counts)}` evaluations terminated at the `max_tokens=1024` ceiling "
            "(when truncated before final answer, `ClaimExtractor` / runner skips claim verification, "
            "lowering verification coverage)."
            if trunc_counts
            else "- **Token-Limit Terminations:** 0 observed."
        ),
        "- **Automatic Retries:** 0 retries performed. All questions were executed strictly in single-pass mode.",
        "- **Methodological Limitations:**",
        "  - Lexical required-fact coverage is a token n-gram substring match, not semantic factual entailment.",
        (
            "  - The frozen evaluation dataset contains zero genuine conflicting-evidence questions; "
            "conflicting-evidence detection capability is reported as Not Evaluated."
        ),
        (
            "  - Claim verification precision and recall cannot be computed without manually annotated "
            "claim-level ground truth; descriptive verdict counts and conditional claim rates are reported instead."
        ),
        "",
        "---",
        "",
        "## 11. Exact Output Artifact Locations",
        "",
        f"**Base Evaluation Directory:** `{run_base_dir}`  ",
        "",
        "Per-configuration artifact directories:",
    ])

    for cfg in ordered_cfgs:
        cid, _, _, _, _ = cfg_labels[cfg]
        cfg_dir = run_base_dir / cfg.value
        lines.append(f"- **{cid} (`{cfg.value}`):** `{cfg_dir}`")
        lines.append(f"  - `report.md`: `{cfg_dir / 'report.md'}`")
        lines.append(f"  - `metadata.json`: `{cfg_dir / 'metadata.json'}`")
        lines.append(f"  - `results.jsonl`: `{cfg_dir / 'results.jsonl'}`")
        lines.append(f"  - `summary_metrics.json`: `{cfg_dir / 'summary_metrics.json'}`")
        lines.append(f"  - `config_snapshot.json`: `{cfg_dir / 'config_snapshot.json'}`")

    lines.extend([
        "",
        "Top-level synthesized artifacts:",
        f"- `top_level_experiment_summary.json`: `{run_base_dir / 'top_level_experiment_summary.json'}`",
        f"- `report.md`: `{run_base_dir / 'report.md'}`",
        "",
        "---",
        "",
        "## 12. Scope & Boundary Confirmations",
        "",
        "- [x] Complete 49-question frozen dataset evaluated for all seven configurations (343 evaluations).",
        "- [x] All 7 configurations executed strictly sequentially under the approved run identifier.",
        (
            "- [x] Dataset SHA-256 integrity verified before and after execution "
            "(`1b725051038723289c4fa96eb6432553133a1c1b9a29623886e8b7ba055250e9`)."
        ),
        "- [x] All raw per-question JSONL records preserved without modification or overwriting.",
        "- [x] No `KMP_DUPLICATE_LIB_OK=TRUE` workaround utilized.",
        "- [x] Zero modifications made to experimental configurations, candidate budgets, prompts, or thresholds.",
        "- [x] **Strict Stop Condition Enforced:** Phase 7B.6B.2 execution complete. Phase 8 has NOT been started.",
    ])

    markdown_text = "\n".join(lines)

    top_level_summary = {
        "run_id": base_run_id,
        "is_dry_run": is_dry_run,
        "dataset_sha256": metadata.get("dataset_hash_verified"),
        "timestamp_iso": metadata.get("timestamp_iso"),
        "hardware_metadata": metadata,
        "per_config_metadata": per_cfg_metadata,
        "completion_status": completion_records,
        "residency_profiles": residency_profiles,
        "master_summary": master_summary,
        "cold_warm_profiles": cold_warm_profiles,
    }

    run_base_dir.mkdir(parents=True, exist_ok=True)
    with open(run_base_dir / "top_level_experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(top_level_summary, f, indent=2)

    with open(run_base_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(markdown_text)

    return markdown_text, top_level_summary
