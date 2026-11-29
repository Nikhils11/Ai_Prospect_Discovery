"""LLM structured-output wrapper with retry and primary-to-fallback model routing.

Supports Google Gemini (default, via ``google-genai``) and OpenAI (via ``openai``).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel

from app.config import Settings
from app.schemas import TokenUsageStats

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_OPENAI_TRANSIENT_ERRORS = (
    APITimeoutError,
    RateLimitError,
    InternalServerError,
    APIConnectionError,
)
_GEMINI_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
_RETRY_BACKOFF_SECONDS = 0.5


class LLMServiceError(RuntimeError):
    """Raised when the LLM service cannot complete a structured parsing request."""


def _is_transient_gemini_error(exc: Exception) -> bool:
    """Return True for transient network or HTTP 429/5xx Gemini errors."""
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, genai_errors.ServerError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _GEMINI_TRANSIENT_STATUS_CODES
    return False


class LLMService:
    """Async structured-output LLM client with transient retry and model fallback."""

    def __init__(self, settings: Settings) -> None:
        """Initialize the service with application settings."""
        self._settings = settings
        self._provider = settings.llm_provider.strip().lower() or "gemini"

        self._gemini_api_key = settings.gemini_api_key.strip()
        self._gemini_client: genai.Client | None = (
            genai.Client(
                api_key=self._gemini_api_key,
                http_options=genai_types.HttpOptions(
                    timeout=int(settings.llm_timeout_seconds * 1000)
                ),
            )
            if self._provider == "gemini" and self._gemini_api_key
            else None
        )

        self._openai_api_key = settings.openai_api_key.strip()
        self._client: AsyncOpenAI | None = (
            AsyncOpenAI(
                api_key=self._openai_api_key,
                timeout=settings.llm_timeout_seconds,
            )
            if self._provider == "openai" and self._openai_api_key
            else None
        )

    async def close(self) -> None:
        """Close underlying async HTTP clients if initialized."""
        if self._gemini_client is not None:
            await self._gemini_client.aio.aclose()
        if self._client is not None:
            await self._client.close()

    async def parse_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        reasoning_effort: str = "minimal",
        stats: TokenUsageStats | None = None,
    ) -> T:
        """Parse prompts into a Pydantic model using primary model with automatic fallback."""
        models = self._resolve_models_and_validate_client()

        last_error: Exception | None = None
        for model_name, is_primary in models:
            try:
                parsed = await self._invoke_with_retry(
                    model=model_name,
                    is_primary=is_primary,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                    reasoning_effort=reasoning_effort,
                    stats=stats,
                )
                if parsed is not None:
                    return parsed
                logger.warning("Model %s returned empty structured output.", model_name)
                last_error = LLMServiceError(
                    f"Model '{model_name}' returned no structured output."
                )
            except Exception as exc:
                logger.warning(
                    "Model %s failed during structured parse: %s",
                    model_name,
                    exc,
                )
                last_error = exc

        raise LLMServiceError(
            f"All configured LLM models failed to parse {response_model.__name__}: {last_error}"
        ) from last_error

    def _resolve_models_and_validate_client(self) -> list[tuple[str, bool]]:
        """Validate active provider credentials and return ordered (model, is_primary) pairs."""
        if self._provider == "openai":
            if self._client is None:
                raise LLMServiceError("OpenAI API key is missing.")
            primary = self._settings.openai_primary_model.strip()
            fallback = self._settings.openai_fallback_model.strip()
        elif self._provider == "gemini":
            if self._gemini_client is None:
                raise LLMServiceError("Gemini API key is missing.")
            primary = self._settings.gemini_primary_model.strip()
            fallback = self._settings.gemini_fallback_model.strip()
        else:
            raise LLMServiceError(f"Unsupported LLM provider: '{self._provider}'.")

        models: list[tuple[str, bool]] = [(primary, True)]
        if fallback and fallback != primary:
            models.append((fallback, False))
        return models

    async def _invoke_with_retry(
        self,
        *,
        model: str,
        is_primary: bool,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        reasoning_effort: str,
        stats: TokenUsageStats | None,
    ) -> T | None:
        """Invoke the configured provider once, retrying once on transient errors."""
        for attempt in range(2):
            self._record_call(stats, is_primary=is_primary)
            try:
                if self._provider == "openai":
                    return await self._call_openai(
                        model=model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        response_model=response_model,
                        reasoning_effort=reasoning_effort,
                        stats=stats,
                    )
                return await self._call_gemini(
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                    stats=stats,
                )
            except Exception as exc:
                is_transient = (
                    isinstance(exc, _OPENAI_TRANSIENT_ERRORS)
                    if self._provider == "openai"
                    else _is_transient_gemini_error(exc)
                )
                if is_transient and attempt == 0:
                    logger.warning(
                        "Transient error from model %s (%s); retrying in %.1fs.",
                        model,
                        type(exc).__name__,
                        _RETRY_BACKOFF_SECONDS,
                    )
                    await asyncio.sleep(_RETRY_BACKOFF_SECONDS)
                    continue
                raise

        return None  # pragma: no cover

    async def _call_gemini(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        stats: TokenUsageStats | None,
    ) -> T | None:
        """Call Google Gemini generate_content with structured JSON schema output."""
        assert self._gemini_client is not None
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=response_model,
            temperature=0.0,
        )
        response = await self._gemini_client.aio.models.generate_content(
            model=model,
            contents=user_prompt,
            config=config,
        )
        self._record_gemini_usage(stats, response)
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_model):
            return parsed
        if parsed is not None:
            return response_model.model_validate(parsed)
        raw_text = getattr(response, "text", None)
        if raw_text:
            return response_model.model_validate_json(raw_text)
        return None

    async def _call_openai(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        reasoning_effort: str,
        stats: TokenUsageStats | None,
    ) -> T | None:
        """Call OpenAI responses.parse with structured output."""
        assert self._client is not None
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = await self._client.responses.parse(
            model=model,
            input=messages,
            text_format=response_model,
            reasoning={"effort": reasoning_effort},
        )
        self._record_openai_usage(stats, response)
        return getattr(response, "output_parsed", None)

    @staticmethod
    def _record_call(stats: TokenUsageStats | None, *, is_primary: bool) -> None:
        """Increment call counters on TokenUsageStats when provided."""
        if stats is None:
            return
        if is_primary:
            stats.primary_model_calls += 1
        else:
            stats.fallback_model_calls += 1

    @staticmethod
    def _record_gemini_usage(stats: TokenUsageStats | None, response: Any) -> None:
        """Accumulate input and output token counts from Gemini usage_metadata."""
        if stats is None:
            return
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return
        stats.input_tokens += int(getattr(usage, "prompt_token_count", 0) or 0)
        stats.output_tokens += int(getattr(usage, "candidates_token_count", 0) or 0)

    @staticmethod
    def _record_openai_usage(stats: TokenUsageStats | None, response: Any) -> None:
        """Accumulate input and output token counts from OpenAI response.usage."""
        if stats is None:
            return
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        stats.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        stats.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
