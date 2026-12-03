"""AEG-RAG evaluation framework for reproducible comparative benchmarking on Apple Silicon.

Exports runner, configurations, and metric calculation primitives.
"""

from __future__ import annotations

from src.evaluation.configurations import (
    BenchmarkConfiguration,
    ConfigurationSpec,
    CONFIGURATIONS_REGISTRY,
    ResidencyMode,
    get_configuration_spec,
    parse_residency_mode,
)
from src.evaluation.master_report import generate_master_report
from src.evaluation.metrics import (
    GenerationMetrics,
    QuestionEvaluationResult,
    ResourceMetrics,
    RetrievalMetrics,
    RoutingDiagnostics,
    VerificationMetrics,
    aggregate_benchmark_metrics,
    calculate_distribution_percentiles,
    compute_generation_metrics,
    compute_retrieval_metrics,
    compute_verification_metrics,
    resolve_generation_outcome,
)
from src.generation.generator import GenerationOutcome
from src.evaluation.runner import (
    FROZEN_DATASET_TOTAL_QUESTIONS,
    FROZEN_DATASET_V2_SHA256,
    BenchmarkExecutionEngine,
    BenchmarkRunner,
    collect_system_metadata,
    generate_markdown_report,
    verify_benchmark_run_integrity,
    verify_frozen_dataset,
)

__all__ = [
    "BenchmarkConfiguration",
    "ConfigurationSpec",
    "CONFIGURATIONS_REGISTRY",
    "ResidencyMode",
    "get_configuration_spec",
    "parse_residency_mode",
    "RetrievalMetrics",
    "GenerationMetrics",
    "VerificationMetrics",
    "ResourceMetrics",
    "RoutingDiagnostics",
    "QuestionEvaluationResult",
    "compute_retrieval_metrics",
    "compute_generation_metrics",
    "compute_verification_metrics",
    "calculate_distribution_percentiles",
    "aggregate_benchmark_metrics",
    "resolve_generation_outcome",
    "FROZEN_DATASET_V2_SHA256",
    "FROZEN_DATASET_TOTAL_QUESTIONS",
    "verify_frozen_dataset",
    "collect_system_metadata",
    "BenchmarkExecutionEngine",
    "BenchmarkRunner",
    "generate_markdown_report",
    "generate_master_report",
    "verify_benchmark_run_integrity",
    "GenerationOutcome",
]
