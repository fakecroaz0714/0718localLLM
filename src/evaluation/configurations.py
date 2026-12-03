"""Seven experimental configurations and execution specifications for AEG-RAG benchmarking.

Defines the configuration matrix, component ablations, candidate budgets, and retrieval/verification
settings required for fair, reproducible comparative evaluation.

Ablation Isolation Contract:
- full_aeg_rag: Full production pipeline combining feature/resource-based adaptive routing,
  conditional cross-encoder reranking, local LLM generation, and claim-level NLI verification.
- ablation_no_routing: Uses fixed hybrid retrieval followed by unconditional cross-encoder reranking
  (fixed_hybrid_reranked) with the exact same candidate budget (K_cand=10, K_final=5) as full_aeg_rag.
  This configuration compares adaptive retrieval policy selection against a fixed hybrid-plus-reranking policy.
  It does not isolate routing independently from retrieval-backend selection and conditional reranking.
- ablation_no_reranking: Removes cross-encoder reranking from the router (reranker=None), leaving
  adaptive selection among dense, sparse, and unreranked hybrid. Isolates the marginal accuracy gain of reranking.
- ablation_no_nli: Retains adaptive routing, reranking, generation, claim extraction, and evidence alignment,
  but disables NLI inference. Returns explicit typed status (status='nli_disabled',
  ClaimVerificationVerdict.NLI_DISABLED) and measures alignment latency with NLI latency = 0.0 ms.
- ablation_no_evidence_bundling: Full pipeline with multi-entry evidence bundling disabled in EvidenceAligner.
  Isolates the verification accuracy impact of synthesizing complementary Q&A entries.
- dense_baseline: Unrouted dense FAISS retrieval with generation; no hybrid, reranking, or verification.
- hybrid_rag: Unrouted hybrid (Dense + BM25 RRF) with generation; no reranking or verification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Optional, Union


class ResidencyMode(str, Enum):
    """Benchmark model residency lifecycle policy across configurations.

    Modes:
    - isolated_cold: Each configuration starts with unloaded reranker and NLI components,
      retaining the production ``allow_reranker_cold_start=false`` policy. Note that under
      ``isolated_cold``, adaptive configurations may legitimately record zero adaptive
      rerank calls when cold-start policy blocks on-demand reranker loading.
    - controlled_warm: Before measured questions, unload disabled components and preload
      only the reranker and/or NLI verifier enabled by that configuration so adaptive
      reranking can be exercised consistently without cold-start blocking.

    Scope Note: Python process model residency is separate from external Ollama server
    model residency (``keep_alive``) and OS/HuggingFace local disk caches.
    """

    ISOLATED_COLD = "isolated_cold"
    CONTROLLED_WARM = "controlled_warm"


def parse_residency_mode(residency_mode: Union[ResidencyMode, str, None]) -> ResidencyMode:
    """Validate and coerce a benchmark residency mode value.

    Args:
        residency_mode: Enum value, mode string, or None (defaults to ISOLATED_COLD).

    Returns:
        Validated ResidencyMode enum value.

    Raises:
        ValueError: If residency_mode is not a recognized mode.
    """
    if residency_mode is None:
        return ResidencyMode.ISOLATED_COLD
    if isinstance(residency_mode, ResidencyMode):
        return residency_mode
    if isinstance(residency_mode, str):
        try:
            return ResidencyMode(residency_mode.strip().lower())
        except ValueError as exc:
            valid_modes = [m.value for m in ResidencyMode]
            raise ValueError(
                f"Unknown residency_mode '{residency_mode}'. Valid options are: {valid_modes}"
            ) from exc
    raise ValueError(f"residency_mode must be ResidencyMode or str, got {type(residency_mode).__name__}")


class BenchmarkConfiguration(str, Enum):
    """Supported experimental configurations for Phase 7B.6B evaluation."""

    DENSE_BASELINE = "dense_baseline"
    HYBRID_RAG = "hybrid_rag"
    FULL_AEG_RAG = "full_aeg_rag"
    ABLATION_NO_ROUTING = "ablation_no_routing"
    ABLATION_NO_RERANKING = "ablation_no_reranking"
    ABLATION_NO_NLI = "ablation_no_nli"
    ABLATION_NO_EVIDENCE_BUNDLING = "ablation_no_evidence_bundling"


@dataclass(frozen=True)
class ConfigurationSpec:
    """Detailed specifications and component ablation settings for a benchmark configuration."""

    name: BenchmarkConfiguration
    description: str
    retrieval_mode: str  # "dense", "hybrid", "adaptive", "fixed_hybrid_reranked"
    routing_enabled: bool
    reranking_enabled: bool
    generation_enabled: bool
    verification_enabled: bool
    nli_enabled: bool
    evidence_bundling_enabled: bool
    default_top_k: int = 5
    rerank_candidate_k: Optional[int] = None
    ablation_scope: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration specification to dictionary."""
        data = asdict(self)
        data["name"] = self.name.value
        return data


CONFIGURATIONS_REGISTRY: dict[BenchmarkConfiguration, ConfigurationSpec] = {
    BenchmarkConfiguration.DENSE_BASELINE: ConfigurationSpec(
        name=BenchmarkConfiguration.DENSE_BASELINE,
        description=(
            "Dense FAISS retrieval with local LLM generation. "
            "No hybrid fusion, reranking, or NLI verification."
        ),
        retrieval_mode="dense",
        routing_enabled=False,
        reranking_enabled=False,
        generation_enabled=True,
        verification_enabled=False,
        nli_enabled=False,
        evidence_bundling_enabled=False,
        default_top_k=5,
        rerank_candidate_k=None,
        ablation_scope="Baseline dense semantic search without hybrid fusion, reranking, or verification.",
    ),
    BenchmarkConfiguration.HYBRID_RAG: ConfigurationSpec(
        name=BenchmarkConfiguration.HYBRID_RAG,
        description=(
            "BM25 + dense retrieval with RRF and local LLM generation. "
            "No reranking or NLI verification."
        ),
        retrieval_mode="hybrid",
        routing_enabled=False,
        reranking_enabled=False,
        generation_enabled=True,
        verification_enabled=False,
        nli_enabled=False,
        evidence_bundling_enabled=False,
        default_top_k=5,
        rerank_candidate_k=None,
        ablation_scope="Standard hybrid baseline (Dense + BM25 RRF) without routing, reranking, or verification.",
    ),
    BenchmarkConfiguration.FULL_AEG_RAG: ConfigurationSpec(
        name=BenchmarkConfiguration.FULL_AEG_RAG,
        description=(
            "Full adaptive routing with conditional reranking, local LLM generation, "
            "and claim-level NLI verification."
        ),
        retrieval_mode="adaptive",
        routing_enabled=True,
        reranking_enabled=True,
        generation_enabled=True,
        verification_enabled=True,
        nli_enabled=True,
        evidence_bundling_enabled=True,
        default_top_k=5,
        rerank_candidate_k=10,
        ablation_scope="Full production pipeline against which all ablations are compared.",
    ),
    BenchmarkConfiguration.ABLATION_NO_ROUTING: ConfigurationSpec(
        name=BenchmarkConfiguration.ABLATION_NO_ROUTING,
        description=(
            "Fixed hybrid retrieval and cross-encoder reranking without adaptive routing (fixed_hybrid_reranked); "
            "generation and verification retained."
        ),
        retrieval_mode="fixed_hybrid_reranked",
        routing_enabled=False,
        reranking_enabled=True,
        generation_enabled=True,
        verification_enabled=True,
        nli_enabled=True,
        evidence_bundling_enabled=True,
        default_top_k=5,
        rerank_candidate_k=10,
        ablation_scope=(
            "This configuration compares adaptive retrieval policy selection against a fixed hybrid-plus-reranking "
            "policy. It does not isolate routing independently from retrieval-backend selection and conditional "
            "reranking. Candidate budget: K_cand=10, K_final=5."
        ),
    ),
    BenchmarkConfiguration.ABLATION_NO_RERANKING: ConfigurationSpec(
        name=BenchmarkConfiguration.ABLATION_NO_RERANKING,
        description=(
            "Adaptive routing with cross-encoder reranking disabled; "
            "generation and verification retained."
        ),
        retrieval_mode="adaptive",
        routing_enabled=True,
        reranking_enabled=False,
        generation_enabled=True,
        verification_enabled=True,
        nli_enabled=True,
        evidence_bundling_enabled=True,
        default_top_k=5,
        rerank_candidate_k=None,
        ablation_scope=(
            "Isolates the marginal accuracy contribution of cross-encoder reranking over unreranked adaptive routing."
        ),
    ),
    BenchmarkConfiguration.ABLATION_NO_NLI: ConfigurationSpec(
        name=BenchmarkConfiguration.ABLATION_NO_NLI,
        description=(
            "Adaptive retrieval and reranking with generation, claim extraction, and evidence alignment retained; "
            "NLI inference disabled with explicit nli_disabled status."
        ),
        retrieval_mode="adaptive",
        routing_enabled=True,
        reranking_enabled=True,
        generation_enabled=True,
        verification_enabled=True,
        nli_enabled=False,
        evidence_bundling_enabled=True,
        default_top_k=5,
        rerank_candidate_k=10,
        ablation_scope=(
            "Executes claim extraction, evidence alignment, and multi-entry evidence bundling, while disabling "
            "NLI inference. Returns explicit status='nli_disabled' and ClaimVerificationVerdict.NLI_DISABLED, "
            "isolating verification alignment latency from neural inference."
        ),
    ),
    BenchmarkConfiguration.ABLATION_NO_EVIDENCE_BUNDLING: ConfigurationSpec(
        name=BenchmarkConfiguration.ABLATION_NO_EVIDENCE_BUNDLING,
        description=(
            "Full pipeline with multi-entry complementary evidence bundling "
            "disabled in EvidenceAligner."
        ),
        retrieval_mode="adaptive",
        routing_enabled=True,
        reranking_enabled=True,
        generation_enabled=True,
        verification_enabled=True,
        nli_enabled=True,
        evidence_bundling_enabled=False,
        default_top_k=5,
        rerank_candidate_k=10,
        ablation_scope=(
            "Isolates the verification benefit of multi-entry Q&A bundling in EvidenceAligner for complex claims."
        ),
    ),
}


def get_configuration_spec(config: Union[BenchmarkConfiguration, str]) -> ConfigurationSpec:
    """Retrieve the formal specification for an evaluation configuration.

    Args:
        config: Enum value or string name of the configuration.

    Returns:
        ConfigurationSpec object.

    Raises:
        KeyError: If configuration name is unknown.
    """
    if isinstance(config, str):
        try:
            config = BenchmarkConfiguration(config)
        except ValueError:
            valid_names = [c.value for c in BenchmarkConfiguration]
            raise KeyError(f"Unknown configuration '{config}'. Valid options are: {valid_names}")

    return CONFIGURATIONS_REGISTRY[config]
