"""Reproducible evaluation runner for AEG-RAG Phase 7B.6B.

Coordinates fair, controlled benchmarking across seven configurations on the frozen
multi-domain evaluation dataset (Blockchain, English fluency, LLM textbook).
"""

from __future__ import annotations

from enum import Enum
import gc
import hashlib
import json
import logging
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Optional, Union
from unittest.mock import NonCallableMock

import psutil
import torch

from src.evaluation.configurations import (
    BenchmarkConfiguration,
    ConfigurationSpec,
    ResidencyMode,
    get_configuration_spec,
    parse_residency_mode,
)
from src.evaluation.metrics import (
    QuestionEvaluationResult,
    ResourceMetrics,
    RoutingDiagnostics,
    aggregate_benchmark_metrics,
    compute_generation_metrics,
    compute_retrieval_metrics,
    compute_verification_metrics,
    resolve_generation_outcome,
)
from src.generation.generator import GenerationOutcome, GroundedGenerationResult, GroundedGenerator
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


def _safe_bool(value: Any) -> Optional[bool]:
    """Return concrete bool values without coercing Mock objects."""
    return value if isinstance(value, bool) else None


def _safe_str(value: Any) -> Optional[str]:
    """Return concrete Enum/str values without serializing Mock objects."""
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, str):
        return value
    return None


def _is_unconfigured_mock(component: Any) -> bool:
    """Return True for NonCallableMock doubles lacking concrete bool is_loaded state."""
    return isinstance(component, NonCallableMock) and not isinstance(
        getattr(component, "is_loaded", None), bool
    )


def _get_component_residency_state(component: Any) -> Optional[bool]:
    """Inspect whether a stateful component currently holds model weights in Python memory."""
    if component is None:
        return None
    raw_loaded = getattr(component, "is_loaded", None)
    if isinstance(raw_loaded, bool):
        return raw_loaded
    if isinstance(component, NonCallableMock):
        return None
    return None


def _get_component_device(component: Any) -> Optional[str]:
    """Return actual configured/active device placement without fabricating telemetry."""
    if component is None:
        return None
    dev_name = getattr(component, "device_name", None)
    if isinstance(dev_name, str) and dev_name.strip():
        return dev_name
    dev = getattr(component, "device", None)
    if isinstance(dev, torch.device):
        return str(dev)
    if isinstance(dev, str) and dev.strip():
        return dev
    return None


def _release_python_allocator_cache() -> None:
    """Run garbage collection and clear cached accelerator allocator buffers.

    Note: Clearing cached allocator memory (``empty_cache()``) does not unload live
    referenced Python model objects; references must already be cleared via ``unload_model()``.
    """
    gc.collect()
    if torch.backends.mps.is_available() and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
    elif torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _unload_component(name: str, component: Any) -> dict[str, Any]:
    """Ensure a component has no resident model weights in Python memory."""
    if component is None:
        return {
            "component": name,
            "present": False,
            "resident_before": None,
            "resident_after": None,
            "action": "none",
            "status": "not_configured",
        }

    if _is_unconfigured_mock(component):
        return {
            "component": name,
            "present": True,
            "resident_before": None,
            "resident_after": None,
            "action": "skipped_untracked_mock",
            "status": "untracked_mock",
        }

    state_before = getattr(component, "is_loaded", None)
    if not isinstance(state_before, bool):
        raise RuntimeError(
            f"Cannot establish unloaded residency for '{name}' ({type(component).__name__}): "
            "component does not expose a boolean 'is_loaded' property."
        )

    unload_fn = getattr(component, "unload_model", None)
    if state_before and not callable(unload_fn):
        raise RuntimeError(
            f"Cannot establish unloaded residency for '{name}' ({type(component).__name__}): "
            "resident component lacks callable 'unload_model()'."
        )

    if callable(unload_fn):
        unload_fn()

    _release_python_allocator_cache()
    state_after = _get_component_residency_state(component)
    if state_after is not False:
        raise RuntimeError(
            f"Failed to unload component '{name}' ({type(component).__name__}) before boundary: "
            f"is_loaded={state_after!r}."
        )

    return {
        "component": name,
        "present": True,
        "resident_before": state_before,
        "resident_after": state_after,
        "action": "unloaded" if state_before else "verified_unloaded",
        "status": "unloaded",
    }


def _preload_component(name: str, component: Any) -> tuple[dict[str, Any], float]:
    """Explicitly load a component into Python memory before measured evaluation."""
    if component is None:
        raise RuntimeError(
            f"Cannot establish controlled_warm residency: required component '{name}' is None."
        )

    if _is_unconfigured_mock(component):
        return (
            {
                "component": name,
                "present": True,
                "resident_before": None,
                "resident_after": None,
                "action": "skipped_untracked_mock",
                "status": "untracked_mock",
                "preload_latency_ms": None,
            },
            0.0,
        )

    state_before = getattr(component, "is_loaded", None)
    if not isinstance(state_before, bool):
        raise RuntimeError(
            f"Cannot establish controlled_warm residency for '{name}' ({type(component).__name__}): "
            "component does not expose a boolean 'is_loaded' property."
        )

    preload_ms = 0.0
    if not state_before:
        t0 = time.perf_counter()
        if callable(getattr(component, "ensure_loaded", None)):
            component.ensure_loaded()
        elif callable(getattr(component, "_load_model", None)):
            component._load_model()
        elif hasattr(component, "model"):
            _ = component.model
        else:
            raise RuntimeError(
                f"Cannot preload component '{name}' ({type(component).__name__}): "
                "lacks 'ensure_loaded()', '_load_model()', or '.model' loader."
            )
        preload_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    state_after = _get_component_residency_state(component)
    if state_after is not True:
        raise RuntimeError(
            f"Failed to establish preloaded state for '{name}' ({type(component).__name__}): "
            f"is_loaded={state_after!r}."
        )

    return (
        {
            "component": name,
            "present": True,
            "resident_before": state_before,
            "resident_after": True,
            "action": "already_resident" if state_before else "preloaded",
            "status": "resident",
            "preload_latency_ms": preload_ms,
        },
        preload_ms,
    )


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

    def _collect_rerankers(self) -> list[tuple[str, Any]]:
        """Collect distinct non-None reranker instances wired into engine/routers."""
        candidates = [
            ("reranker", self.reranker),
            ("router.reranker", getattr(self.router, "reranker", None)),
            ("router_no_rerank.reranker", getattr(self.router_no_rerank, "reranker", None)),
        ]
        seen_ids: set[int] = set()
        out: list[tuple[str, Any]] = []
        for label, obj in candidates:
            if obj is not None and id(obj) not in seen_ids:
                seen_ids.add(id(obj))
                out.append((label, obj))
        return out

    def _collect_nli_verifiers(self) -> list[tuple[str, Any]]:
        """Collect distinct non-None NLI verifier instances wired into engine pipelines."""
        candidates = [
            ("nli_verifier", getattr(self.verifier_pipeline, "nli_verifier", None)),
            (
                "nli_verifier_no_bundling",
                getattr(self.verifier_pipeline_no_bundling, "nli_verifier", None),
            ),
            ("nli_verifier_no_nli", getattr(self.verifier_pipeline_no_nli, "nli_verifier", None)),
        ]
        seen_ids: set[int] = set()
        out: list[tuple[str, Any]] = []
        for label, obj in candidates:
            if obj is not None and id(obj) not in seen_ids:
                seen_ids.add(id(obj))
                out.append((label, obj))
        return out

    def _active_reranker_for_config(self, config: BenchmarkConfiguration) -> Optional[Any]:
        """Return the reranker instance participating in a configuration."""
        if config == BenchmarkConfiguration.ABLATION_NO_ROUTING:
            return self.reranker if self.reranker is not None else getattr(self.router, "reranker", None)
        return getattr(self.router, "reranker", None) or self.reranker

    def _active_verifier_pipeline(self, config: BenchmarkConfiguration) -> ClaimVerificationPipeline:
        """Select the ClaimVerificationPipeline matching configuration ablation."""
        if config == BenchmarkConfiguration.ABLATION_NO_NLI:
            return self.verifier_pipeline_no_nli
        if config == BenchmarkConfiguration.ABLATION_NO_EVIDENCE_BUNDLING:
            return self.verifier_pipeline_no_bundling
        return self.verifier_pipeline

    def _active_nli_verifier(self, config: BenchmarkConfiguration) -> Optional[Any]:
        """Return the NLI verifier instance associated with a configuration."""
        return getattr(self._active_verifier_pipeline(config), "nli_verifier", None)

    def capture_residency_snapshot(self) -> dict[str, Any]:
        """Capture current Python-process component residency and actual device placement."""
        rerankers = self._collect_rerankers()
        nli_verifiers = self._collect_nli_verifiers()
        embedder = getattr(self.retriever, "embedder", None)

        rer_states = [_get_component_residency_state(obj) for _, obj in rerankers]
        nli_states = [_get_component_residency_state(obj) for _, obj in nli_verifiers]

        def _combine_states(states: list[Optional[bool]]) -> Optional[bool]:
            concrete = [s for s in states if isinstance(s, bool)]
            if not concrete:
                return None
            return any(concrete)

        primary_rer = rerankers[0][1] if rerankers else None
        primary_nli = nli_verifiers[0][1] if nli_verifiers else None

        return {
            "reranker_resident": _combine_states(rer_states),
            "nli_verifier_resident": _combine_states(nli_states),
            "embedder_resident": _get_component_residency_state(embedder),
            "router_allow_reranker_cold_start": _safe_bool(
                getattr(self.router, "allow_reranker_cold_start", None)
            ),
            "device_placement": {
                "embedder": _get_component_device(embedder),
                "reranker": _get_component_device(primary_rer),
                "nli_verifier": _get_component_device(primary_nli),
            },
            "isolation_scope": (
                "Enforces Python-process residency boundaries for CrossEncoderReranker and NLIVerifier. "
                "Shared corpus BGEEmbedder, external Ollama daemon residency (keep_alive), and "
                "OS/HuggingFace local download caches remain outside per-configuration unloading."
            ),
        }

    def prepare_for_configuration(
        self,
        config: Union[BenchmarkConfiguration, str],
        residency_mode: Union[ResidencyMode, str] = ResidencyMode.ISOLATED_COLD,
    ) -> dict[str, Any]:
        """Establish requested Python-process model residency before measuring a configuration."""
        spec = get_configuration_spec(config)
        mode = parse_residency_mode(residency_mode)

        initial_snapshot = self.capture_residency_snapshot()
        actions: list[dict[str, Any]] = []
        preload_latency_ms = {
            "reranker_ms": 0.0,
            "nli_verifier_ms": 0.0,
            "total_ms": 0.0,
        }

        rerankers = self._collect_rerankers()
        nli_verifiers = self._collect_nli_verifiers()

        if mode == ResidencyMode.ISOLATED_COLD:
            if not rerankers:
                actions.append(_unload_component("reranker", None))
            for label, obj in rerankers:
                actions.append(_unload_component(label, obj))

            if not nli_verifiers:
                actions.append(_unload_component("nli_verifier", None))
            for label, obj in nli_verifiers:
                actions.append(_unload_component(label, obj))
        else:
            # controlled_warm: unload components disabled for this configuration,
            # and preload only the components enabled by spec.
            if not spec.reranking_enabled:
                for label, obj in rerankers:
                    actions.append(_unload_component(label, obj))
            else:
                active_rer = self._active_reranker_for_config(spec.name)
                if active_rer is None:
                    raise RuntimeError(
                        f"Cannot prepare controlled_warm mode for '{spec.name.value}': "
                        "reranking is enabled but no reranker component is configured."
                    )
                rer_sum = 0.0
                for label, obj in rerankers:
                    action, dur_ms = _preload_component(label, obj)
                    actions.append(action)
                    rer_sum += dur_ms
                preload_latency_ms["reranker_ms"] = round(rer_sum, 2)

            nli_needed = spec.verification_enabled and spec.nli_enabled
            if not nli_needed:
                for label, obj in nli_verifiers:
                    actions.append(_unload_component(label, obj))
            else:
                active_nli = self._active_nli_verifier(spec.name)
                if active_nli is None:
                    raise RuntimeError(
                        f"Cannot prepare controlled_warm mode for '{spec.name.value}': "
                        "NLI verification is enabled but no nli_verifier component is configured."
                    )
                action, dur_ms = _preload_component("nli_verifier", active_nli)
                actions.append(action)
                preload_latency_ms["nli_verifier_ms"] = round(dur_ms, 2)

            preload_latency_ms["total_ms"] = round(
                preload_latency_ms["reranker_ms"] + preload_latency_ms["nli_verifier_ms"], 2
            )

        post_prep_snapshot = self.capture_residency_snapshot()
        return {
            "residency_mode": mode.value,
            "initial_residency": initial_snapshot,
            "post_preparation_residency": post_prep_snapshot,
            "preload_latency_ms": preload_latency_ms,
            "preparation_actions": actions,
            "device_placement": post_prep_snapshot["device_placement"],
            "isolation_scope": post_prep_snapshot["isolation_scope"],
        }

    def cleanup_after_configuration(self) -> dict[str, Any]:
        """Unload all reranker and NLI components after a configuration run or failure."""
        actions: list[dict[str, Any]] = []
        errors: list[str] = []

        for label, obj in self._collect_rerankers():
            try:
                actions.append(_unload_component(label, obj))
            except Exception as exc:
                errors.append(f"{label}: {exc}")

        for label, obj in self._collect_nli_verifiers():
            try:
                actions.append(_unload_component(label, obj))
            except Exception as exc:
                errors.append(f"{label}: {exc}")

        _release_python_allocator_cache()
        post_cleanup = self.capture_residency_snapshot()
        return {
            "status": "error" if errors else "completed",
            "errors": errors,
            "actions": actions,
            "post_cleanup_residency": post_cleanup,
        }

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
        retrieval_input: Union[list[Any], RoutedRetrievalResult] = []
        gen_result: Optional[GroundedGenerationResult] = None
        ver_result: Optional[AnswerVerificationResult] = None
        status = "success"
        error_msg: Optional[str] = None
        gen_outcome = GenerationOutcome.SUCCESS
        gen_warning: Optional[str] = None

        init_strategy: Optional[str] = None
        exec_strategy: Optional[str] = None
        rerank_requested = False
        rerank_executed = False
        skip_reason: Optional[str] = None
        skipped_cold = False
        reranker_res_decision: Optional[bool] = _get_component_residency_state(
            self._active_reranker_for_config(spec.name)
        )
        nli_res_decision: Optional[bool] = _get_component_residency_state(
            self._active_nli_verifier(spec.name)
        )

        # -------------------------------------------------------------
        # Stage 1: Retrieval & Reranking Dispatch
        # -------------------------------------------------------------
        retrieval_succeeded = False
        try:
            self._sync_device()
            t_ret_0 = time.perf_counter()

            if spec.name == BenchmarkConfiguration.DENSE_BASELINE:
                init_strategy = "dense_only"
                retrieved_results = self.retriever.retrieve_dense(query, top_k=spec.default_top_k)
                self._sync_device()
                retrieval_ms = (time.perf_counter() - t_ret_0) * 1000.0
                retrieval_input = retrieved_results
                exec_strategy = "dense_only"

            elif spec.name == BenchmarkConfiguration.HYBRID_RAG:
                init_strategy = "hybrid"
                retrieved_results = self.retriever.retrieve(query, final_top_k=spec.default_top_k)
                self._sync_device()
                retrieval_ms = (time.perf_counter() - t_ret_0) * 1000.0
                retrieval_input = retrieved_results
                exec_strategy = "hybrid"

            elif spec.name == BenchmarkConfiguration.ABLATION_NO_ROUTING:
                # Fixed hybrid retrieval followed unconditionally by cross-encoder reranking (fixed_hybrid_reranked).
                # Uses identical candidate pool depth and final top_k as full_aeg_rag when reranking.
                init_strategy = "fixed_hybrid_reranked"
                rerank_requested = True
                reranker_res_decision = _get_component_residency_state(self.reranker)
                cand_k = max(spec.default_top_k, getattr(self.router, "rerank_candidate_k", 10))
                candidates = self.retriever.retrieve(query, final_top_k=cand_k)
                self._sync_device()
                retrieval_ms = (time.perf_counter() - t_ret_0) * 1000.0

                if self.reranker is not None and candidates:
                    if reranker_res_decision is False:
                        t_load_0 = time.perf_counter()
                        if callable(getattr(self.reranker, "ensure_loaded", None)):
                            self.reranker.ensure_loaded()
                        else:
                            _ = getattr(self.reranker, "model", None)
                        self._sync_device()
                        model_load_ms += (time.perf_counter() - t_load_0) * 1000.0

                    t_rerank_0 = time.perf_counter()
                    retrieved_results = self.reranker.rerank(query, candidates, top_k=spec.default_top_k)
                    self._sync_device()
                    rerank_ms = (time.perf_counter() - t_rerank_0) * 1000.0
                    rerank_executed = True
                    exec_strategy = "fixed_hybrid_reranked"
                elif self.reranker is None:
                    retrieved_results = candidates[: spec.default_top_k]
                    rerank_ms = 0.0
                    exec_strategy = "hybrid"
                    skip_reason = "reranker_unavailable"
                else:
                    retrieved_results = []
                    rerank_ms = 0.0
                    exec_strategy = "hybrid"
                    skip_reason = "empty_retrieval_candidates"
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
                decision = getattr(routed, "decision", None)
                init_strategy = _safe_str(getattr(decision, "initial_strategy", None))
                exec_strategy = _safe_str(getattr(routed, "strategy", None))
                rerank_requested = bool(_safe_bool(getattr(routed, "reranking_requested", None)))
                rerank_executed = False
                skipped_cold = bool(_safe_bool(getattr(decision, "skipped_due_to_cold_start", None)))
                skip_reason = _safe_str(getattr(decision, "fallback_reason", None))
                reranker_res_decision = _get_component_residency_state(
                    getattr(router_inst, "reranker", None)
                    if getattr(router_inst, "reranker", None) is not None
                    else self.reranker
                )

            else:
                # Full AEG-RAG, Ablation No NLI, Ablation No Bundling
                routed = self.router.route_and_retrieve(query, top_k=spec.default_top_k)
                self._sync_device()
                retrieval_ms = routed.retrieval_latency_ms
                rerank_ms = routed.rerank_latency_ms
                model_load_ms = routed.model_load_latency_ms
                retrieved_results = routed.results
                retrieval_input = routed
                decision = getattr(routed, "decision", None)
                init_strategy = _safe_str(getattr(decision, "initial_strategy", None))
                exec_strategy = _safe_str(getattr(routed, "strategy", None))
                raw_req = _safe_bool(getattr(routed, "reranking_requested", None))
                rerank_requested = raw_req if raw_req is not None else (init_strategy == "hybrid_reranked")
                rerank_executed = bool(_safe_bool(getattr(routed, "reranking_executed", None)))
                skipped_cold = bool(_safe_bool(getattr(decision, "skipped_due_to_cold_start", None)))
                skip_reason = _safe_str(getattr(decision, "fallback_reason", None))
                if not skip_reason and _safe_bool(getattr(decision, "is_fallback", None)):
                    skip_reason = "downgraded"
                res_snap = getattr(decision, "resource_snapshot", None)
                snap_rer = _safe_bool(getattr(res_snap, "reranker_is_loaded", None))
                if getattr(self.router, "reranker", None) is not None and snap_rer is not None:
                    reranker_res_decision = snap_rer
                else:
                    reranker_res_decision = _get_component_residency_state(
                        self._active_reranker_for_config(spec.name)
                    )

            retrieval_succeeded = True
            current_rss = process.memory_info().rss / (1024 * 1024)
            peak_rss = max(peak_rss, current_rss)

        except Exception as exc:
            logger.exception(f"Retrieval error evaluating question {qid} on {spec.name.value}: {exc}")
            status = "error"
            error_msg = str(exc)
            gen_outcome = GenerationOutcome.ERROR
            if not skip_reason:
                skip_reason = f"retrieval_error: {exc}"

        # -------------------------------------------------------------
        # Stage 2: Generation Dispatch (runs only if retrieval succeeded)
        # -------------------------------------------------------------
        if retrieval_succeeded:
            t_gen_0 = time.perf_counter()
            try:
                gen_result = self.generator.generate_response(query, retrieval_input)
                self._sync_device()
                gen_ms = (time.perf_counter() - t_gen_0) * 1000.0
            except Exception as exc:
                self._sync_device()
                gen_ms = (time.perf_counter() - t_gen_0) * 1000.0
                logger.exception(f"Generation error evaluating question {qid} on {spec.name.value}: {exc}")
                status = "error"
                error_msg = f"Generation stage failure: {exc}"
                gen_outcome = GenerationOutcome.ERROR
            else:
                current_rss = process.memory_info().rss / (1024 * 1024)
                peak_rss = max(peak_rss, current_rss)

                raw_outcome = getattr(gen_result, "outcome", None)
                fatal_err = getattr(gen_result, "fatal_error", None)
                is_fatal = bool(getattr(gen_result, "is_fatal_error", False)) or (
                    fatal_err is not None
                ) or (raw_outcome == GenerationOutcome.ERROR)

                if is_fatal:
                    status = "error"
                    error_msg = (
                        fatal_err
                        or getattr(gen_result, "warning_or_error", None)
                        or "Generation stage failed with error outcome."
                    )
                    gen_outcome = GenerationOutcome.ERROR
                else:
                    gen_outcome, _, _ = resolve_generation_outcome(
                        getattr(gen_result, "answer", "") or "",
                        raw_outcome,
                    )
                    if gen_outcome == GenerationOutcome.ERROR:
                        status = "error"
                        error_msg = (
                            getattr(gen_result, "warning_or_error", None)
                            or "Generation failed with recognized error output."
                        )
                    else:
                        gen_warning = getattr(gen_result, "nonfatal_warning", None) or getattr(
                            gen_result, "warning_or_error", None
                        )

        # -------------------------------------------------------------
        # Stage 3: Verification Dispatch (only on eligible final answers)
        # -------------------------------------------------------------
        should_verify = (
            spec.verification_enabled
            and status == "success"
            and gen_result is not None
            and gen_outcome in {GenerationOutcome.SUCCESS, GenerationOutcome.PARTIAL_FINAL}
        )
        nli_load_ms = 0.0
        if should_verify:
            active_pipe = self._active_verifier_pipeline(spec.name)
            active_nli = getattr(active_pipe, "nli_verifier", None)
            nli_before = _get_component_residency_state(active_nli)
            nli_res_decision = nli_before

            t_ver_0 = time.perf_counter()
            try:
                ver_result = active_pipe.verify(gen_result, retrieval_input)
                self._sync_device()
                raw_ver_ms = (time.perf_counter() - t_ver_0) * 1000.0

                nli_after = _get_component_residency_state(active_nli)
                if spec.nli_enabled and nli_before is False and nli_after is True:
                    raw_nli_load = getattr(active_nli, "model_load_latency_ms", 0.0)
                    if isinstance(raw_nli_load, (int, float)) and float(raw_nli_load) > 0.0:
                        nli_load_ms = min(float(raw_nli_load), raw_ver_ms)
                        model_load_ms += nli_load_ms
                ver_ms = max(0.0, raw_ver_ms - nli_load_ms)

                current_rss = process.memory_info().rss / (1024 * 1024)
                peak_rss = max(peak_rss, current_rss)
            except Exception as exc:
                self._sync_device()
                raw_err_ver_ms = (time.perf_counter() - t_ver_0) * 1000.0
                nli_after = _get_component_residency_state(active_nli)
                if spec.nli_enabled and nli_before is False and nli_after is True:
                    raw_nli_load = getattr(active_nli, "model_load_latency_ms", 0.0)
                    if isinstance(raw_nli_load, (int, float)) and float(raw_nli_load) > 0.0:
                        nli_load_ms = min(float(raw_nli_load), raw_err_ver_ms)
                        model_load_ms += nli_load_ms
                ver_ms = max(0.0, raw_err_ver_ms - nli_load_ms)
                logger.exception(f"Verification error evaluating question {qid} on {spec.name.value}: {exc}")
                status = "error"
                error_msg = f"Verification stage failure: {exc}"
                ver_result = None
        else:
            ver_ms = 0.0
            ver_result = None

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
        done_reason_val = getattr(gen_result, "done_reason", None) if gen_result is not None else None
        is_truncated_val = (
            bool(getattr(gen_result, "is_truncated", False)) or (done_reason_val == "length")
            if gen_result is not None
            else False
        )

        gen_metrics = compute_generation_metrics(
            generated_answer=gen_answer,
            required_facts=req_facts,
            expected_answerability=ans_exp,
            sources=sources,
            supporting_chunk_ids=sup_chunks,
            supporting_pages=sup_pages,
            has_insufficient_evidence=has_insufficient,
            generation_outcome=gen_outcome,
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

        ext_ms = (
            round(float(ver_result.extraction_latency_ms), 2)
            if ver_result is not None and isinstance(getattr(ver_result, "extraction_latency_ms", None), (int, float))
            else None
        )
        align_ms = (
            round(float(ver_result.alignment_latency_ms), 2)
            if ver_result is not None and isinstance(getattr(ver_result, "alignment_latency_ms", None), (int, float))
            else None
        )
        raw_nli_ms = getattr(ver_result, "nli_latency_ms", None) if ver_result is not None else None
        nli_ms = (
            round(max(0.0, float(raw_nli_ms) - nli_load_ms), 2)
            if isinstance(raw_nli_ms, (int, float))
            else None
        )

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
            is_truncated=is_truncated_val,
            claim_extraction_latency_ms=ext_ms,
            evidence_alignment_latency_ms=align_ms,
            nli_inference_latency_ms=nli_ms,
            done_reason=done_reason_val,
        )

        routing_diag = RoutingDiagnostics(
            initially_nominated_strategy=init_strategy,
            executed_strategy=exec_strategy,
            reranking_requested=rerank_requested,
            reranking_executed=rerank_executed,
            skip_or_downgrade_reason=skip_reason,
            skipped_due_to_cold_start=skipped_cold,
            reranker_resident_at_decision=reranker_res_decision,
            nli_resident_at_decision=nli_res_decision,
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
            routing_diagnostics=routing_diag,
            status=status,
            error_message=error_msg,
            generated_answer=gen_answer,
            generation_outcome=gen_metrics.generation_outcome,
            generation_warning=gen_warning,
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
        residency_mode: Union[ResidencyMode, str] = ResidencyMode.ISOLATED_COLD,
    ) -> dict[str, Any]:
        """Execute all questions for a specific configuration and persist artifacts.

        Args:
            config: Target benchmark configuration.
            dataset: Verified evaluation dataset dictionary.
            run_id: Optional unique run identifier.
            limit: Optional subset limit for dry-runs.
            is_dry_run: Whether this execution is a dry-run with mock models.
            residency_mode: Model residency policy ('isolated_cold' or 'controlled_warm').

        Returns:
            Dictionary with aggregated metrics and run summary.

        Raises:
            FileExistsError: If target run directory already exists and contains existing files.
            RuntimeError: If requested initial or post-run residency state cannot be established.
        """
        spec = get_configuration_spec(config)
        mode = parse_residency_mode(residency_mode)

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

        # Establish requested configuration residency state before writing initial snapshots or Q1.
        prep_diag = self.engine.prepare_for_configuration(spec.name, mode)

        run_dir.mkdir(parents=True, exist_ok=True)

        questions = dataset.get("questions", [])
        if limit is not None and limit > 0:
            questions = questions[:limit]

        DRY_RUN_WARNING = "DRY RUN — SYNTHETIC MOCK DATA — NOT REAL PERFORMANCE MEASUREMENTS"

        # 1. Save initial metadata and configuration snapshot
        config_snapshot = spec.to_dict()
        config_snapshot["residency_mode"] = mode.value
        config_snapshot["allow_reranker_cold_start"] = prep_diag["initial_residency"].get(
            "router_allow_reranker_cold_start"
        )

        meta = collect_system_metadata()
        meta["run_id"] = run_id
        meta["configuration"] = config_snapshot
        meta["residency_mode"] = mode.value
        meta["residency_diagnostics"] = {
            **prep_diag,
            "cleanup_outcome": None,
            "execution_completed": False,
        }
        meta["total_questions_in_run"] = len(questions)
        meta["is_dry_run"] = is_dry_run
        if is_dry_run:
            meta["warning"] = DRY_RUN_WARNING

        with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        with open(run_dir / "config_snapshot.json", "w", encoding="utf-8") as f:
            json.dump(config_snapshot, f, indent=2)

        # 2. Execute questions and stream JSONL with guaranteed cleanup boundary
        results: list[QuestionEvaluationResult] = []
        jsonl_path = run_dir / "results.jsonl"
        execution_error: Optional[Exception] = None

        try:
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
        except Exception as exc:
            execution_error = exc
            raise
        finally:
            try:
                cleanup_diag = self.engine.cleanup_after_configuration()
            except Exception as cleanup_exc:
                cleanup_diag = {
                    "status": "error",
                    "errors": [str(cleanup_exc)],
                    "actions": [],
                    "post_cleanup_residency": None,
                }
            meta["residency_diagnostics"]["cleanup_outcome"] = cleanup_diag
            meta["residency_diagnostics"]["execution_completed"] = execution_error is None
            if execution_error is not None:
                meta["residency_diagnostics"]["execution_error"] = str(execution_error)
            with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

            if execution_error is None and cleanup_diag.get("status") != "completed":
                raise RuntimeError(
                    f"Post-configuration residency cleanup failed for '{spec.name.value}': "
                    f"{cleanup_diag.get('errors')}"
                )

        # 3. Aggregate metrics
        summary = aggregate_benchmark_metrics(results)
        summary["run_id"] = run_id
        summary["configuration"] = spec.name.value
        summary["residency_mode"] = mode.value
        summary["residency_diagnostics"] = meta["residency_diagnostics"]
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
        f"**Residency Mode:** `{summary.get('residency_mode') or metadata.get('residency_mode', 'unknown')}`  ",
        f"**Is Dry Run:** `{is_dry_run}`  ",
        "",
        "---",
        "",
    ])

    res_diag = summary.get("residency_diagnostics") or metadata.get("residency_diagnostics")
    if isinstance(res_diag, dict):
        pre_s = res_diag.get("initial_residency", {})
        post_s = res_diag.get("post_preparation_residency", {})
        clean_s = (res_diag.get("cleanup_outcome") or {})
        preload = res_diag.get("preload_latency_ms", {})
        dev = res_diag.get("device_placement", {})
        lines.extend([
            "### Residency & Boundary Preparation",
            f"- **Initial Residency (before boundary):** `reranker={pre_s.get('reranker_resident')}`, "
            f"`nli_verifier={pre_s.get('nli_verifier_resident')}`",
            f"- **Post-Preparation Residency (before Q1):** `reranker={post_s.get('reranker_resident')}`, "
            f"`nli_verifier={post_s.get('nli_verifier_resident')}`",
            f"- **Preload Duration (excluded from Q1):** reranker=`{preload.get('reranker_ms', 0.0)} ms`, "
            f"nli=`{preload.get('nli_verifier_ms', 0.0)} ms`, total=`{preload.get('total_ms', 0.0)} ms`",
            f"- **Post-Run Cleanup Status:** `{clean_s.get('status', 'not_recorded')}`",
            f"- **Device Placement:** `{dev}`",
            f"- **Isolation Scope:** {res_diag.get('isolation_scope', '')}",
            "",
        ])

    r_sum = summary.get("routing_summary")
    if isinstance(r_sum, dict) and r_sum.get("total_questions"):
        lines.extend([
            "### Routing & Reranking Execution Summary",
            f"- **Reranking Requested:** `{r_sum.get('reranking_requested_count', 0)}` / "
            f"`{r_sum.get('total_questions', 0)}`",
            f"- **Reranking Actually Executed:** `{r_sum.get('reranking_executed_count', 0)}`",
            f"- **Skipped Due to Cold-Start Policy:** `{r_sum.get('skipped_due_to_cold_start_count', 0)}`",
            f"- **Executed Strategies:** `{r_sum.get('executed_strategy_counts', {})}`",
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
        "> Failed, empty, reasoning-only, and uncertain generations count as failures in end-to-end answerability ",
        "> accuracy and are excluded from lexical fact and citation scoring.",
        "",
    ])

    outcomes = summary.get("generation_outcomes")
    if outcomes:
        cond_micro = summary.get("conditional_usable_metrics", {}).get("micro", {}).get("usable_final_only", {})
        c_ans = cond_micro.get("answerability_handling_accuracy")
        c_ans_str = f"{c_ans:.4f}" if c_ans is not None else "N/A"
        lines.extend([
            "#### Generation Outcome Diagnostics & Eligibility",
            "",
            "| Category | Count | Overlap Rule |",
            "| :--- | :---: | :--- |",
            f"| Attempted Questions | {outcomes.get('attempted_count', 0)} | Total evaluated queries |",
            f"| Usable Final (`success`) | {outcomes.get('usable_final_count', 0)} | Mutually exclusive |",
            f"| Partial Final (`partial_final`) | {outcomes.get('partial_final_count', 0)} | Mutually exclusive |",
            f"| Reasoning-Only (`reasoning_only`) | {outcomes.get('reasoning_only_count', 0)} | Mutually exclusive |",
            f"| Empty Final (`empty_final`) | {outcomes.get('empty_final_count', 0)} | Mutually exclusive |",
            f"| Uncertain (`uncertain`) | {outcomes.get('uncertain_count', 0)} | Mutually exclusive |",
            f"| Unknown Outcome (`unknown`) | {outcomes.get('unknown_outcome_count', 0)} | Mutually exclusive |",
            f"| Generation Errors (`error`) | {outcomes.get('generation_error_count', 0)} | Mutually exclusive |",
            (
                f"| Eligible for Text/Citation Scoring | {outcomes.get('eligible_text_scoring_count', 0)} | "
                "Eligible (`success` + `partial_final` + opt-in compat) |"
            ),
            (
                f"| Excluded from Text/Citation Scoring | {outcomes.get('excluded_text_scoring_count', 0)} | "
                "Ineligible / unknown eligibility |"
            ),
            (
                f"| Token-Limit Terminations (`done_reason='length'`) | "
                f"{outcomes.get('token_limit_termination_count', 0)} | Orthogonal flag (overlaps above) |"
            ),
            "",
            (
                f"> Conditional Complete-Only (`usable_final`) Answerability Accuracy: `{c_ans_str}` "
                f"(denominator={cond_micro.get('denominator', 0)}, "
                f"excluded={cond_micro.get('excluded_count', 0)}). "
                f"Partial final outputs remain labeled `partial_final` with `is_truncated=True`; their "
                f"stripped visible text is scored in text/citation/verification metrics and excluded from "
                f"complete-only conditional metrics."
            ),
            "",
        ])

    lines.extend([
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
