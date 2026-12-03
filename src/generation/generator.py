"""Grounded evidence-based answer generation pipeline for AEG-RAG.

Coordinates prompt assembly, local Ollama LLM execution, citation mapping,
and comprehensive latency/token accounting for academic document question answering.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from pathlib import Path
import re
import time
from typing import Any, Final, Optional, Union

import yaml

from src.generation.llm_client import (
    OllamaClient,
    OllamaClientError,
    OllamaGenerationResponse,
)
from src.generation.prompt_builder import (
    ConstructedPrompt,
    PromptBuilder,
    SourceReference,
)
from src.retrieval.router import RoutedRetrievalResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Explicit Generation Outcome Taxonomy & Classification Helpers
# ---------------------------------------------------------------------------


class GenerationOutcome(str, Enum):
    """Mutually exclusive outcome classification for a generation attempt."""

    SUCCESS = "success"
    PARTIAL_FINAL = "partial_final"
    REASONING_ONLY = "reasoning_only"
    EMPTY_FINAL = "empty_final"
    UNCERTAIN = "uncertain"
    UNKNOWN = "unknown"
    ERROR = "error"


_REASONING_CUE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:let me|let's)\s+(?:analyze|check|look|read|re-read|find|search|examine|review|see|"
    r"figure\s+out|think|craft|write|formulate|double[- ]check|make\s+sure|verify|categorize)\b"
    r"|\bi\s+(?:need\s+to|should|will|'ll)\s+(?:analyze|check|look|find|search|examine|review|see|"
    r"craft|write|formulate|make\s+sure|be\s+careful|categorize|state)\b"
    r"|\b(?:user\s+question:|the\s+rule\s+says:|"
    r"looking\s+at\s+(?:the\s+)?(?:evidence|other\s+evidence)\b|in\s+evidence\s+s\d+|"
    r"i\s+find:|i\s+don't\s+see|we\s+have\s+chunk)\b"
    r")",
    re.IGNORECASE,
)

_FINAL_SECTION_HEADER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:final\s+answer\s*:|so\s+my\s+final\s+answer\s+will\s+be\s*:|"
    r"let\s+me\s+(?:write|provide|craft|formulate)\s+the(?:\s+final)?\s+answer\s*:|"
    r"here\s+is\s+the(?:\s+final)?\s+answer\s*:|so\s+the\s+answer\s+is\s|"
    r"\*\*final\s+answer\*\*\s*:?|\*\*answer\*\*\s*:?)",
    re.IGNORECASE,
)


def _strip_inline_think_markup(
    raw_text: str,
    already_has_closing_think: bool,
) -> tuple[str, bool, bool]:
    """Defensively handle inline <think>...</think> or unclosed <think> tags in response text."""
    text = raw_text.strip()
    has_closing_think = already_has_closing_think or ("</think>" in text)
    has_unclosed_think = False

    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].strip()

    if re.search(r"<think>", text, re.IGNORECASE):
        has_unclosed_think = True
        text = re.split(r"<think>", text, maxsplit=1, flags=re.IGNORECASE)[0].strip()

    return text, has_closing_think, has_unclosed_think


def _has_answer_like_prose(text: str) -> bool:
    """Verify text contains coherent natural-language prose rather than bare markup/punctuation."""
    without_markup = re.sub(r"\[S\d+(?:\s*,\s*S\d+)*\]", "", text, flags=re.IGNORECASE)
    alpha_tokens = re.findall(r"[A-Za-z]{2,}", without_markup)
    return len(alpha_tokens) >= 2


@dataclass(frozen=True)
class GenerationClassification:
    """Intermediate structural classification of a completed LLM response."""

    outcome: GenerationOutcome
    visible_text: str
    is_truncated: bool
    is_classification_uncertain: bool
    reason: str
    nonfatal_warning: Optional[str] = None


def classify_generation_output(
    response_text: str,
    done_reason: Optional[str],
    has_think_tags: bool,
    has_unclosed_think_tag: bool = False,
    thinking_text: Optional[str] = None,
    budget_tokens: Optional[int] = None,
    done: bool = True,
) -> GenerationClassification:
    """Classify a backend LLM response without assuming missing </think> implies deliberation.

    Args:
        response_text: Text returned by the LLM client (may or may not have stripped tags).
        done_reason: Backend termination signal (e.g. 'stop', 'length', or None).
        has_think_tags: True if backend response contained a closing '</think>' marker.
        has_unclosed_think_tag: True if backend response opened '<think>' without closing.
        thinking_text: Optional reasoning trace from pre-'</think>' or server thinking field.
        budget_tokens: Optional configured token cap for diagnostic warning formatting.
        done: Backend completion flag.

    Returns:
        GenerationClassification capturing the outcome, cleaned visible text, and uncertainty.
    """
    is_truncated = done_reason == "length"
    cleaned_text, closing_think, unclosed_in_text = _strip_inline_think_markup(
        response_text or "",
        already_has_closing_think=has_think_tags,
    )
    unclosed_think = bool(has_unclosed_think_tag or unclosed_in_text)

    if done_reason == "error":
        return GenerationClassification(
            outcome=GenerationOutcome.ERROR,
            visible_text=cleaned_text,
            is_truncated=is_truncated,
            is_classification_uncertain=False,
            reason="Backend reported error termination status.",
            nonfatal_warning=None,
        )

    # 1. Empty visible output cases (including unclosed <think> or server thinking-only responses)
    if not cleaned_text:
        if unclosed_think:
            warning = (
                f"Generation truncated: response reached maximum token budget ({budget_tokens} tokens) "
                "during internal reasoning before closing </think> (done_reason='length')."
                if is_truncated and budget_tokens
                else "Generation emitted an unclosed <think> deliberation block without a final answer."
            )
            return GenerationClassification(
                outcome=GenerationOutcome.REASONING_ONLY,
                visible_text="",
                is_truncated=is_truncated,
                is_classification_uncertain=False,
                reason="Unclosed <think> block left empty final output.",
                nonfatal_warning=warning,
            )

        if thinking_text and not closing_think:
            warning = (
                f"Generation emitted reasoning tokens only (done_reason={done_reason!r}) "
                "without final answer text."
            )
            return GenerationClassification(
                outcome=GenerationOutcome.REASONING_ONLY,
                visible_text="",
                is_truncated=is_truncated,
                is_classification_uncertain=False,
                reason="Thinking stream populated without closing final answer output.",
                nonfatal_warning=warning,
            )

        warning = (
            f"Generation produced empty final output (done_reason={done_reason!r}, done={done})."
        )
        return GenerationClassification(
            outcome=GenerationOutcome.EMPTY_FINAL,
            visible_text="",
            is_truncated=is_truncated,
            is_classification_uncertain=False,
            reason="Post-sanitization final response text is empty.",
            nonfatal_warning=warning,
        )

    has_reasoning_cues = bool(_REASONING_CUE_PATTERN.search(cleaned_text))
    has_final_hdr = bool(_FINAL_SECTION_HEADER_PATTERN.search(cleaned_text))
    prose_like = _has_answer_like_prose(cleaned_text)

    # 2. Token-limit truncated outputs (done_reason == "length")
    if is_truncated:
        budget_desc = f"{budget_tokens} tokens" if budget_tokens else "token budget"

        if has_reasoning_cues and not has_final_hdr:
            return GenerationClassification(
                outcome=GenerationOutcome.REASONING_ONLY,
                visible_text=cleaned_text,
                is_truncated=True,
                is_classification_uncertain=False,
                reason=(
                    f"Generation truncated ({budget_desc}) during internal reasoning "
                    "without emitting a final answer section."
                ),
                nonfatal_warning=(
                    f"Generation truncated: response reached maximum token budget ({budget_desc}) "
                    "during internal reasoning before final answer was reached (done_reason='length')."
                ),
            )

        if has_reasoning_cues and has_final_hdr:
            return GenerationClassification(
                outcome=GenerationOutcome.UNCERTAIN,
                visible_text=cleaned_text,
                is_truncated=True,
                is_classification_uncertain=True,
                reason=(
                    "Truncated output without </think> mixes deliberation cues and answer-section "
                    "headers; refusing to treat un-delimited draft text as a usable final answer."
                ),
                nonfatal_warning=(
                    f"Generation output uncertain at token limit ({budget_desc}): "
                    "deliberation and draft answer text could not be reliably separated (done_reason='length')."
                ),
            )

        if not prose_like:
            return GenerationClassification(
                outcome=GenerationOutcome.UNCERTAIN,
                visible_text=cleaned_text,
                is_truncated=True,
                is_classification_uncertain=True,
                reason="Truncated output lacks coherent answer prose and clear deliberation markers.",
                nonfatal_warning=(
                    f"Generation output uncertain at token limit ({budget_desc}): "
                    "incomplete fragment could not be verified as a partial final answer."
                ),
            )

        # Direct answer prose or post-</think> answer cut off at token limit -> PARTIAL_FINAL
        return GenerationClassification(
            outcome=GenerationOutcome.PARTIAL_FINAL,
            visible_text=cleaned_text,
            is_truncated=True,
            is_classification_uncertain=False,
            reason=(
                "Post-</think> partial final answer truncated at token limit."
                if closing_think
                else "Direct partial final answer without think tags truncated at token limit."
            ),
            nonfatal_warning=(
                f"Generation truncated: response reached maximum token budget ({budget_desc}) "
                "before natural completion (done_reason='length')."
            ),
        )

    # 3. Non-truncated responses (done_reason != "length")
    if has_reasoning_cues and not closing_think:
        if has_final_hdr:
            return GenerationClassification(
                outcome=GenerationOutcome.UNCERTAIN,
                visible_text=cleaned_text,
                is_truncated=False,
                is_classification_uncertain=True,
                reason=(
                    "Un-delimited response mixes internal deliberation phrases with answer headers; "
                    "refusing to invent a usable final answer."
                ),
                nonfatal_warning=(
                    "Generation output uncertain: unclosed deliberation prose mixed with answer headers."
                ),
            )
        return GenerationClassification(
            outcome=GenerationOutcome.REASONING_ONLY,
            visible_text=cleaned_text,
            is_truncated=False,
            is_classification_uncertain=False,
            reason="Response contained internal reasoning cues without a final answer.",
            nonfatal_warning="Generation emitted internal reasoning without a final answer.",
        )

    return GenerationClassification(
        outcome=GenerationOutcome.SUCCESS,
        visible_text=cleaned_text,
        is_truncated=False,
        is_classification_uncertain=False,
        reason="Completed usable final output.",
        nonfatal_warning=None,
    )


@dataclass(frozen=True)
class GroundedGenerationResult:
    """Structured result returned by the grounded generation pipeline.

    Attributes:
        query: User search query string.
        answer: Model-generated grounded answer with citation identifiers.
        sources: List of SourceReference objects linked to [S1], [S2]...
        retrieval_strategy: Strategy selected by upstream router, if applicable.
        retrieval_latency_ms: Time spent in upstream retrieval in milliseconds.
        generation_latency_ms: Pure LLM evaluation latency in milliseconds.
        model_load_latency_ms: Time spent loading/switching model weights in milliseconds.
        total_latency_ms: End-to-end retrieval and generation latency in milliseconds.
        prompt_tokens: Number of prompt tokens processed by the LLM.
        completion_tokens: Number of completion tokens generated by the LLM.
        model_name: Name of the LLM model used.
        has_insufficient_evidence: True if model signaled evidence was insufficient.
        done_reason: Backend completion termination signal (e.g. 'stop' or 'length').
        is_truncated: True if backend terminated due to token budget ('length').
        warning_or_error: Compatibility summary string mirroring fatal_error or nonfatal_warning.
        outcome: Typed mutually exclusive GenerationOutcome classification.
        fatal_error: Fatal backend/timeout/runtime error message, kept separate from warnings.
        nonfatal_warning: Nonfatal warning message (e.g. truncation or empty/uncertain output).
        outcome_reason: Human-readable rationale for the assigned GenerationOutcome.
        is_classification_uncertain: True if output boundary between reasoning and answer was ambiguous.
    """

    query: str
    answer: str
    sources: list[SourceReference]
    retrieval_strategy: Optional[str]
    retrieval_latency_ms: float
    generation_latency_ms: float
    model_load_latency_ms: float
    total_latency_ms: float
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    model_name: str
    prompt_eval_latency_ms: float = 0.0
    server_total_duration_ms: float = 0.0
    has_insufficient_evidence: bool = False
    done_reason: Optional[str] = None
    is_truncated: bool = False
    warning_or_error: Optional[str] = None
    outcome: GenerationOutcome = GenerationOutcome.SUCCESS
    fatal_error: Optional[str] = None
    nonfatal_warning: Optional[str] = None
    outcome_reason: Optional[str] = None
    is_classification_uncertain: bool = False

    @property
    def is_fatal_error(self) -> bool:
        """Return True if generation failed due to a fatal timeout/backend/unexpected error."""
        return self.fatal_error is not None or self.outcome == GenerationOutcome.ERROR

    @property
    def is_verifiable_answer(self) -> bool:
        """Return True when the output contains an eligible complete or partial final answer."""
        return not self.is_fatal_error and self.outcome in {
            GenerationOutcome.SUCCESS,
            GenerationOutcome.PARTIAL_FINAL,
        }

    def to_dict(self) -> dict[str, Any]:
        """Convert grounded generation result to dictionary."""
        return {
            "query": self.query,
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "retrieval_strategy": self.retrieval_strategy,
            "retrieval_latency_ms": self.retrieval_latency_ms,
            "generation_latency_ms": self.generation_latency_ms,
            "model_load_latency_ms": self.model_load_latency_ms,
            "prompt_eval_latency_ms": self.prompt_eval_latency_ms,
            "server_total_duration_ms": self.server_total_duration_ms,
            "total_latency_ms": self.total_latency_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "model_name": self.model_name,
            "has_insufficient_evidence": self.has_insufficient_evidence,
            "done_reason": self.done_reason,
            "is_truncated": self.is_truncated,
            "warning_or_error": self.warning_or_error,
            "outcome": self.outcome.value,
            "fatal_error": self.fatal_error,
            "nonfatal_warning": self.nonfatal_warning,
            "outcome_reason": self.outcome_reason,
            "is_classification_uncertain": self.is_classification_uncertain,
        }


class GroundedGenerator:
    """Production grounded generator coordinating prompt construction and local LLM execution."""

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        prompt_builder: Optional[PromptBuilder] = None,
        config_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initialize GroundedGenerator with LLM client and prompt builder.

        Args:
            llm_client: Optional configured OllamaClient instance (defaults to OllamaClient()).
            prompt_builder: Optional PromptBuilder instance.
            config_path: Optional path to generation configuration YAML.

        Raises:
            TypeError: If llm_client has invalid type.
        """
        if llm_client is None:
            llm_client = OllamaClient()

        if not hasattr(llm_client, "generate") or not callable(llm_client.generate):
            raise TypeError("llm_client must provide a callable 'generate' method.")

        self.llm_client = llm_client
        self.config_path = Path(config_path) if config_path is not None else None
        self.config = self._load_config(self.config_path)

        if prompt_builder is not None:
            self.prompt_builder = prompt_builder
        else:
            refusal = self.config.get("prompt_template", {}).get(
                "refusal_phrase",
                "The provided evidence does not contain sufficient information to answer this question.",
            )
            self.prompt_builder = PromptBuilder(refusal_phrase=refusal)

    def _load_config(self, path: Optional[Path]) -> dict[str, Any]:
        """Load optional configuration from YAML file or return defaults."""
        cfg: dict[str, Any] = {}
        target = path
        if target is None:
            default_path = Path("configs/generation_config.yaml")
            if default_path.exists():
                target = default_path

        if target is not None and target.exists():
            try:
                with open(target, "r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f)
                    if isinstance(loaded, dict):
                        cfg = loaded
            except Exception as exc:
                logger.warning(f"Could not load generation config from {target}: {exc}")

        return cfg

    def generate_response(
        self,
        query: str,
        retrieval_input: Union[RoutedRetrievalResult, list[Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> GroundedGenerationResult:
        """Generate a grounded answer with citations from query and retrieved evidence.

        Args:
            query: User search question string.
            retrieval_input: Either a RoutedRetrievalResult from AdaptiveRetrievalRouter,
                             or a list of candidate chunk objects.
            temperature: Optional generation temperature override.
            max_tokens: Optional maximum output tokens override.

        Returns:
            GroundedGenerationResult containing the generated answer, source links, and latencies.

        Raises:
            TypeError: If query is not a string.
            ValueError: If query is empty or whitespace.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")
        stripped_query = query.strip()
        if not stripped_query:
            raise ValueError("query cannot be empty or whitespace.")

        t_pipe_start = time.perf_counter()

        # Unpack retrieval input
        retrieval_strategy: Optional[str] = None
        retrieval_latency_ms: float = 0.0
        chunks: list[Any] = []

        if isinstance(retrieval_input, RoutedRetrievalResult):
            retrieval_strategy = retrieval_input.strategy.value
            retrieval_latency_ms = retrieval_input.total_latency_ms
            chunks = retrieval_input.results
        elif isinstance(retrieval_input, list):
            chunks = retrieval_input
        else:
            raise TypeError(
                f"retrieval_input must be RoutedRetrievalResult or list, got {type(retrieval_input).__name__}"
            )

        # Build grounded prompt
        constructed: ConstructedPrompt = self.prompt_builder.build_prompt(
            query=stripped_query,
            retrieved_chunks=chunks,
        )

        fatal_error: Optional[str] = None
        nonfatal_warning: Optional[str] = None
        warning_or_error: Optional[str] = None
        answer_text: str = ""
        prompt_tokens: Optional[int] = None
        completion_tokens: Optional[int] = None
        gen_duration_ms: float = 0.0
        load_duration_ms: float = 0.0
        prompt_eval_duration_ms: float = 0.0
        done_reason: Optional[str] = None
        is_truncated: bool = False
        outcome: GenerationOutcome = GenerationOutcome.SUCCESS
        outcome_reason: Optional[str] = None
        is_classification_uncertain: bool = False

        server_total_duration_ms: float = 0.0
        classified_visible_text: str = ""

        try:
            llm_resp: OllamaGenerationResponse = self.llm_client.generate(
                prompt=constructed.user_prompt,
                system_prompt=constructed.system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            prompt_tokens = llm_resp.prompt_tokens
            completion_tokens = llm_resp.completion_tokens
            gen_duration_ms = (
                llm_resp.eval_duration_ms if llm_resp.eval_duration_ms > 0 else llm_resp.total_duration_ms
            )
            load_duration_ms = llm_resp.load_duration_ms
            prompt_eval_duration_ms = llm_resp.prompt_eval_duration_ms
            server_total_duration_ms = llm_resp.total_duration_ms
            done_reason = llm_resp.done_reason

            budget = max_tokens or getattr(self.llm_client, "max_tokens", None)
            classification = classify_generation_output(
                response_text=llm_resp.response_text,
                done_reason=done_reason,
                has_think_tags=llm_resp.has_think_tags,
                has_unclosed_think_tag=getattr(llm_resp, "has_unclosed_think_tag", False),
                thinking_text=getattr(llm_resp, "thinking_text", None),
                budget_tokens=budget,
                done=llm_resp.done,
            )

            outcome = classification.outcome
            is_truncated = classification.is_truncated
            outcome_reason = classification.reason
            is_classification_uncertain = classification.is_classification_uncertain
            classified_visible_text = classification.visible_text

            if outcome == GenerationOutcome.ERROR:
                fatal_error = classification.reason
                warning_or_error = fatal_error
                answer_text = (
                    f"Error generating answer: {fatal_error}"
                    if not classified_visible_text
                    else classified_visible_text
                )
                logger.error(fatal_error)
            else:
                nonfatal_warning = classification.nonfatal_warning
                warning_or_error = nonfatal_warning

                if outcome == GenerationOutcome.REASONING_ONLY:
                    prefix = (
                        "[Truncated Deliberation: Response reached token budget during reasoning "
                        "before final answer was generated]\n\n"
                        if is_truncated
                        else "[Deliberation Only: Response contained internal reasoning without a final answer]\n\n"
                    )
                    raw_body = classified_visible_text or (getattr(llm_resp, "thinking_text", None) or "")
                    answer_text = prefix + raw_body if raw_body else prefix.strip()
                elif outcome == GenerationOutcome.UNCERTAIN:
                    answer_text = (
                        "[Uncertain Output: Unable to reliably separate internal reasoning "
                        "from usable final answer]\n\n" + classified_visible_text
                    )
                elif outcome == GenerationOutcome.PARTIAL_FINAL:
                    answer_text = f"[Truncated Answer: Response cut off at token limit]\n\n{classified_visible_text}"
                elif outcome == GenerationOutcome.EMPTY_FINAL:
                    answer_text = ""
                else:
                    answer_text = classified_visible_text

                if nonfatal_warning:
                    logger.warning(nonfatal_warning)

        except OllamaClientError as exc:
            outcome = GenerationOutcome.ERROR
            fatal_error = f"Generation error: {exc}"
            warning_or_error = fatal_error
            outcome_reason = fatal_error
            logger.error(fatal_error)
            answer_text = f"Error generating answer: {exc}"

        except Exception as exc:
            outcome = GenerationOutcome.ERROR
            fatal_error = f"Unexpected generation failure: {exc}"
            warning_or_error = fatal_error
            outcome_reason = fatal_error
            logger.error(fatal_error)
            answer_text = f"An unexpected error occurred during generation: {exc}"

        total_pipe_ms = (time.perf_counter() - t_pipe_start) * 1000.0 + retrieval_latency_ms

        refusal_phrase = self.prompt_builder.refusal_phrase.lower()
        has_insufficient = (
            outcome in {GenerationOutcome.SUCCESS, GenerationOutcome.PARTIAL_FINAL}
            and refusal_phrase in classified_visible_text.lower()
        )

        return GroundedGenerationResult(
            query=stripped_query,
            answer=answer_text,
            sources=constructed.sources,
            retrieval_strategy=retrieval_strategy,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=gen_duration_ms,
            model_load_latency_ms=load_duration_ms,
            prompt_eval_latency_ms=prompt_eval_duration_ms,
            server_total_duration_ms=server_total_duration_ms,
            total_latency_ms=total_pipe_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model_name=self.llm_client.model_name,
            has_insufficient_evidence=has_insufficient,
            done_reason=done_reason,
            is_truncated=is_truncated,
            warning_or_error=warning_or_error,
            outcome=outcome,
            fatal_error=fatal_error,
            nonfatal_warning=nonfatal_warning,
            outcome_reason=outcome_reason,
            is_classification_uncertain=is_classification_uncertain,
        )
