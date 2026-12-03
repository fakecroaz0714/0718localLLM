"""Generation modules: Ollama local LLM client, prompt templates, and grounded generator."""

from src.generation.generator import (
    GenerationClassification,
    GenerationOutcome,
    GroundedGenerationResult,
    GroundedGenerator,
    classify_generation_output,
)
from src.generation.llm_client import (
    OllamaClient,
    OllamaClientError,
    OllamaConnectionError,
    OllamaGenerationResponse,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaTimeoutError,
)
from src.generation.prompt_builder import (
    ConstructedPrompt,
    PromptBuilder,
    SourceReference,
)

__all__ = [
    "PromptBuilder",
    "ConstructedPrompt",
    "SourceReference",
    "OllamaClient",
    "OllamaGenerationResponse",
    "OllamaClientError",
    "OllamaConnectionError",
    "OllamaTimeoutError",
    "OllamaModelNotFoundError",
    "OllamaResponseError",
    "GroundedGenerator",
    "GroundedGenerationResult",
    "GenerationOutcome",
    "GenerationClassification",
    "classify_generation_output",
]
