from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional

from google import genai

from doctor.agent import parse_proposal
from doctor.models import PatchProposal

DEFAULT_MODEL = "gemini-helium"
DEFAULT_TIMEOUT_S = 120.0


class LLMAPIError(RuntimeError):
    """Raised on API transport, auth, quota, timeout, or rate-limit errors."""

    def __init__(
        self,
        message: str,
        rate_limited: bool = False,
        timed_out: bool = False,
    ) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited
        self.timed_out = timed_out


def _is_rate_limit_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(tok in text for tok in ("429", "rate limit", "rate_limit", "resource_exhausted", "quota"))


def _is_timeout_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return isinstance(exc, TimeoutError) or "timeout" in text or "timed out" in text

PATCH_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "diagnosis": {
            "type": "string",
            "description": "Concise root-cause diagnosis grounded in the runtime evidence.",
        },
        "target_file": {
            "type": "string",
            "description": "Relative path of ONE existing file under src/ (e.g. src/demo_pkg/launch/demo.launch.py).",
        },
        "search": {
            "type": "string",
            "description": "Exact existing text substring that appears EXACTLY ONCE in target_file.",
        },
        "replace": {
            "type": "string",
            "description": "Replacement text for the exact search substring.",
        },
        "rationale": {
            "type": "string",
            "description": "Why this minimal patch resolves the failing checks.",
        },
    },
    "required": ["diagnosis", "target_file", "search", "replace", "rationale"],
    "additionalProperties": False,
}


def load_dotenv_file(path: Path = Path(".env")) -> None:
    """Minimal stdlib .env loader; never overwrites already-set env vars."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def default_model_name() -> str:
    load_dotenv_file()
    return os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL


def _extract_text(interaction: Any) -> str:
    text = getattr(interaction, "output_text", None)
    if text:
        return str(text)
    steps = getattr(interaction, "steps", None) or []
    chunks = []
    for step in reversed(steps):
        if getattr(step, "type", None) != "model_output":
            if chunks:
                break
            continue
        for item in getattr(step, "content", None) or []:
            if getattr(item, "type", None) == "text" and getattr(item, "text", None):
                chunks.append(str(item.text))
    if chunks:
        return "".join(reversed(chunks))
    raise ValueError("Gemini response contained no output text.")


class GeminiClient:
    """Thin wrapper around google-genai Interactions API for single-patch output."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        max_api_retries: int = 1,
        timeout_s: Optional[float] = None,
    ) -> None:
        load_dotenv_file()
        resolved_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        if not resolved_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to .env or export it in your shell."
            )
        self.model = model or default_model_name()
        self.max_api_retries = max_api_retries
        env_timeout = os.getenv("GEMINI_TIMEOUT_S", "").strip()
        self.timeout_s = timeout_s if timeout_s is not None else (float(env_timeout) if env_timeout else DEFAULT_TIMEOUT_S)
        self._client = genai.Client(api_key=resolved_key)
        self.last_api_attempts: int = 0
        self.last_usage: Optional[Dict[str, Any]] = None

    def propose_patch(self, system_instruction: str, prompt: str) -> PatchProposal:
        last_err: Optional[Exception] = None
        self.last_api_attempts = 0
        self.last_usage = None
        for attempt in range(self.max_api_retries + 1):
            self.last_api_attempts = attempt + 1
            try:
                interaction = self._client.interactions.create(
                    model=self.model,
                    system_instruction=system_instruction,
                    input=prompt,
                    store=False,
                    timeout=self.timeout_s,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": PATCH_JSON_SCHEMA,
                    },
                )
                usage = getattr(interaction, "usage", None)
                if usage is not None:
                    self.last_usage = {
                        "total_tokens": getattr(usage, "total_tokens", None),
                        "total_input_tokens": getattr(usage, "total_input_tokens", None),
                        "total_output_tokens": getattr(usage, "total_output_tokens", None),
                        "total_thought_tokens": getattr(usage, "total_thought_tokens", None),
                    }
                raw = _extract_text(interaction).strip()
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    raise ValueError(f"Expected JSON object, got {type(payload).__name__}.")
                return parse_proposal(payload)
            except Exception as exc:
                last_err = exc
                if _is_timeout_error(exc):
                    raise LLMAPIError(
                        f"[timeout] Gemini API call exceeded {self.timeout_s:.1f}s: {exc}",
                        timed_out=True,
                    ) from exc
                if _is_rate_limit_error(exc):
                    raise LLMAPIError(
                        f"[rate_limit] Gemini API rate-limited: {exc}",
                        rate_limited=True,
                    ) from exc
                if attempt < self.max_api_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise LLMAPIError(f"[api_error] Gemini API call failed: {last_err}") from last_err
        raise LLMAPIError(f"[api_error] Gemini API call failed: {last_err}")
