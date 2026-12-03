"""Ollama local LLM API client for AEG-RAG.

Communicates with Ollama's local HTTP API on Apple Silicon, providing robust
connection checks, model availability auditing, token count tracking,
configurable keep-alive memory lifecycle management, and clean exception handling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import re
import time
from typing import Any, Optional
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL_NAME = "qwen3:4b"
DEFAULT_TIMEOUT_SECONDS = 60.0


# ---------------------------------------------------------------------------
# Custom Exception Hierarchy
# ---------------------------------------------------------------------------

class OllamaClientError(Exception):
    """Base exception for all Ollama client failures."""


class OllamaConnectionError(OllamaClientError):
    """Raised when the local Ollama server is unreachable or not running."""


class OllamaTimeoutError(OllamaClientError):
    """Raised when an Ollama API request exceeds the configured timeout."""


class OllamaModelNotFoundError(OllamaClientError):
    """Raised when the requested model is not downloaded or available in Ollama."""


class OllamaResponseError(OllamaClientError):
    """Raised when Ollama returns an HTTP error or an invalid response payload."""


# ---------------------------------------------------------------------------
# Response Dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OllamaGenerationResponse:
    """Structured response returned from Ollama generation API.

    Attributes:
        response_text: Generated completion text.
        model_name: Actual model identifier used for generation.
        prompt_tokens: Number of prompt tokens processed, if reported.
        completion_tokens: Number of completion tokens generated, if reported.
        total_duration_ms: Total server-side generation duration in milliseconds.
        load_duration_ms: Time spent loading or switching model weights in milliseconds.
        eval_duration_ms: Time spent evaluating output tokens in milliseconds.
        done: True if generation finished completely.
        prompt_eval_duration_ms: Prompt evaluation duration in milliseconds.
        done_reason: Backend termination reason string (e.g., 'stop' or 'length').
        has_think_tags: True if a closing '</think>' tag was detected and stripped.
        has_unclosed_think_tag: True if an opening '<think>' tag lacked a closing '</think>'.
        thinking_text: Optional extracted deliberation text (pre-'</think>' or server thinking field).
    """

    response_text: str
    model_name: str
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_duration_ms: float
    load_duration_ms: float
    eval_duration_ms: float
    done: bool
    prompt_eval_duration_ms: float = 0.0
    done_reason: Optional[str] = None
    has_think_tags: bool = False
    has_unclosed_think_tag: bool = False
    thinking_text: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert generation response to a dictionary representation."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Ollama Client Implementation
# ---------------------------------------------------------------------------

class OllamaClient:
    """Production client for local Ollama server on Apple Silicon."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 1024,
        context_window_tokens: int = 4096,
        keep_alive: str = "5m",
    ) -> None:
        """Initialize OllamaClient with target endpoint and inference parameters.

        Args:
            model_name: Name of the Ollama model (e.g. 'qwen3:4b').
            base_url: Base URL of local Ollama HTTP service (default: http://127.0.0.1:11434).
            timeout_seconds: Maximum request timeout in seconds (default: 60.0).
            temperature: Sampling temperature (default: 0.2).
            top_p: Nucleus sampling parameter (default: 0.9).
            max_tokens: Maximum tokens to generate (default: 1024).
            keep_alive: Duration to keep model in unified memory (default: '5m').

        Raises:
            ValueError: If parameters are invalid or out of bounds.
        """
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")
        if not isinstance(timeout_seconds, (int, float)) or float(timeout_seconds) <= 0.0:
            raise ValueError(f"timeout_seconds must be positive number, got {timeout_seconds}")
        if not isinstance(temperature, (int, float)) or not (0.0 <= float(temperature) <= 2.0):
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {temperature}")
        if not isinstance(top_p, (int, float)) or not (0.0 <= float(top_p) <= 1.0):
            raise ValueError(f"top_p must be between 0.0 and 1.0, got {top_p}")
        if not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive integer, got {max_tokens}")
        if not isinstance(context_window_tokens, int) or context_window_tokens <= 0:
            raise ValueError(f"context_window_tokens must be positive integer, got {context_window_tokens}")

        self.model_name = model_name.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = max_tokens
        self.context_window_tokens = context_window_tokens
        self.keep_alive = str(keep_alive).strip()

    def check_health(self) -> bool:
        """Check if the local Ollama server is running and reachable.

        Returns:
            True if Ollama responded with HTTP 200, False otherwise.
        """
        url = f"{self.base_url}/api/version"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(3.0, self.timeout_seconds)) as resp:
                return resp.status == 200
        except Exception:
            return False

    def list_models(self) -> list[dict[str, Any]]:
        """Retrieve list of currently downloaded models from Ollama.

        Returns:
            List of model metadata dictionaries.

        Raises:
            OllamaConnectionError: If server cannot be reached.
            OllamaResponseError: If server returns invalid response.
        """
        url = f"{self.base_url}/api/tags"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                if resp.status != 200:
                    raise OllamaResponseError(f"Ollama returned HTTP status {resp.status}")
                payload = json.loads(resp.read().decode("utf-8"))
                return payload.get("models", [])
        except TimeoutError as exc:
            raise OllamaTimeoutError(f"Timeout listing models from {url}: {exc}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError) or "timed out" in str(exc).lower():
                raise OllamaTimeoutError(f"Timeout listing models from {url}: {exc}") from exc
            raise OllamaConnectionError(f"Could not connect to Ollama at {self.base_url}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise OllamaResponseError(f"Failed to parse JSON from Ollama /api/tags: {exc}") from exc

    def is_model_available(self, model_name: Optional[str] = None) -> bool:
        """Check whether a specific model is downloaded and ready in Ollama.

        Args:
            model_name: Optional model identifier override (defaults to self.model_name).

        Returns:
            True if model is available, False otherwise.
        """
        target = model_name.strip() if model_name else self.model_name
        try:
            models = self.list_models()
            for m in models:
                name = m.get("name", "")
                if name == target or name.startswith(f"{target}:"):
                    return True
            return False
        except Exception:
            return False

    def unload_model(self, model_name: Optional[str] = None) -> bool:
        """Explicitly release model weights from unified memory by setting keep_alive to 0.

        Args:
            model_name: Target model to release (defaults to self.model_name).

        Returns:
            True if unload request succeeded.
        """
        target = model_name.strip() if model_name else self.model_name
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": target,
            "keep_alive": 0,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                logger.info(f"Released model '{target}' from memory via keep_alive=0.")
                return resp.status == 200
        except Exception as exc:
            logger.warning(f"Failed to unload model '{target}' from Ollama: {exc}")
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        keep_alive: Optional[str] = None,
    ) -> OllamaGenerationResponse:
        """Execute text generation via Ollama's local HTTP API.

        Args:
            prompt: User prompt content.
            system_prompt: Optional system instruction prompt.
            temperature: Optional temperature override.
            max_tokens: Optional max output tokens override.
            keep_alive: Optional memory residency duration override.

        Returns:
            OllamaGenerationResponse containing generated text and token metrics.

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If prompt is empty.
            OllamaConnectionError: If Ollama server is unreachable.
            OllamaTimeoutError: If request times out.
            OllamaModelNotFoundError: If requested model is not found on server.
            OllamaResponseError: If server responds with HTTP error or invalid JSON.
        """
        if not isinstance(prompt, str):
            raise TypeError(f"prompt must be a string, got {type(prompt).__name__}")
        if not prompt.strip():
            raise ValueError("prompt cannot be empty or whitespace.")

        temp = float(temperature) if temperature is not None else self.temperature
        tokens = int(max_tokens) if max_tokens is not None else self.max_tokens
        alive = str(keep_alive).strip() if keep_alive is not None else self.keep_alive

        url = f"{self.base_url}/api/generate"
        payload: dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "keep_alive": alive,
            "think": False,
            "options": {
                "temperature": temp,
                "top_p": self.top_p,
                "num_predict": tokens,
                "num_ctx": self.context_window_tokens,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t_start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                status = resp.status
                body = resp.read().decode("utf-8")
                if status != 200:
                    raise OllamaResponseError(f"Ollama returned HTTP error {status}: {body}")

                data_resp = json.loads(body)
                elapsed_client_ms = (time.perf_counter() - t_start) * 1000.0

                # Ollama reports nanoseconds for server durations
                total_dur_ns = data_resp.get("total_duration", 0)
                load_dur_ns = data_resp.get("load_duration", 0)
                eval_dur_ns = data_resp.get("eval_duration", 0)
                prompt_eval_dur_ns = data_resp.get("prompt_eval_duration", 0)

                total_dur_ms = total_dur_ns / 1_000_000.0 if total_dur_ns else elapsed_client_ms
                load_dur_ms = load_dur_ns / 1_000_000.0 if load_dur_ns else 0.0
                eval_dur_ms = eval_dur_ns / 1_000_000.0 if eval_dur_ns else 0.0
                prompt_eval_dur_ms = prompt_eval_dur_ns / 1_000_000.0 if prompt_eval_dur_ns else 0.0

                raw_resp = data_resp.get("response", "")
                server_thinking = data_resp.get("thinking")
                thinking_text: Optional[str] = str(server_thinking).strip() if server_thinking else None
                has_think_tag = "</think>" in raw_resp
                has_unclosed_think = False

                if has_think_tag:
                    pre_think, post_think = raw_resp.rsplit("</think>", 1)
                    clean_resp = post_think.strip()
                    stripped_think = re.sub(r"<think>", "", pre_think, flags=re.IGNORECASE).strip()
                    if stripped_think and not thinking_text:
                        thinking_text = stripped_think
                elif re.search(r"<think>", raw_resp, re.IGNORECASE):
                    has_unclosed_think = True
                    pre_open, after_open = re.split(r"<think>", raw_resp, maxsplit=1, flags=re.IGNORECASE)
                    clean_resp = pre_open.strip()
                    if after_open.strip() and not thinking_text:
                        thinking_text = after_open.strip()
                else:
                    clean_resp = raw_resp.strip()

                return OllamaGenerationResponse(
                    response_text=clean_resp,
                    model_name=data_resp.get("model", self.model_name),
                    prompt_tokens=data_resp.get("prompt_eval_count"),
                    completion_tokens=data_resp.get("eval_count"),
                    total_duration_ms=total_dur_ms,
                    load_duration_ms=load_dur_ms,
                    eval_duration_ms=eval_dur_ms,
                    done=data_resp.get("done", True),
                    prompt_eval_duration_ms=prompt_eval_dur_ms,
                    done_reason=data_resp.get("done_reason"),
                    has_think_tags=has_think_tag,
                    has_unclosed_think_tag=has_unclosed_think,
                    thinking_text=thinking_text,
                )

        except TimeoutError as exc:
            raise OllamaTimeoutError(
                f"Request to Ollama timed out after {self.timeout_seconds}s: {exc}"
            ) from exc

        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 404:
                raise OllamaModelNotFoundError(
                    f"Model '{self.model_name}' was not found in Ollama (HTTP 404): {body}"
                ) from exc
            raise OllamaResponseError(f"Ollama API error (HTTP {exc.code}): {body}") from exc

        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError) or "timed out" in str(exc).lower():
                raise OllamaTimeoutError(
                    f"Request to Ollama timed out after {self.timeout_seconds}s: {exc}"
                ) from exc
            raise OllamaConnectionError(
                f"Could not connect to Ollama service at {self.base_url}. Ensure Ollama is running: {exc}"
            ) from exc

        except json.JSONDecodeError as exc:
            raise OllamaResponseError(f"Malformed JSON response from Ollama: {exc}") from exc
