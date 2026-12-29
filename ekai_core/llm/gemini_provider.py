"""Google Gemini provider implementation using the official google-genai SDK."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import ValidationError

from ekai_core.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    Settings,
    get_settings,
    is_placeholder_secret,
    redact_secrets,
)
from ekai_core.llm.base import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMModelNotFoundError,
    LLMNetworkError,
    LLMProvider,
    LLMResponseError,
    LLMRateLimitError,
    TModel,
)

logger = logging.getLogger(__name__)


def _sanitize_gemini_schema(schema: Any) -> Any:
    """Strip JSON Schema keys (such as additionalProperties) unsupported by Gemini response_schema."""
    if isinstance(schema, dict):
        return {
            key: _sanitize_gemini_schema(val)
            for key, val in schema.items()
            if key != "additionalProperties"
        }
    if isinstance(schema, list):
        return [_sanitize_gemini_schema(item) for item in schema]
    return schema


class GeminiProvider(LLMProvider):
    """Gemini LLM provider backed by google-genai."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
        settings: Settings | None = None,
    ) -> None:
        resolved = settings or get_settings()
        self._api_key = (api_key if api_key is not None else resolved.gemini_api_key).strip()
        self.model_name = (
            (model_name if model_name is not None else resolved.gemini_model).strip()
            or DEFAULT_GEMINI_MODEL
        )
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None and timeout_seconds > 0
            else resolved.timeout_seconds or DEFAULT_LLM_TIMEOUT_SECONDS
        )

    def _build_client(self) -> Any:
        if is_placeholder_secret(self._api_key):
            raise LLMConfigurationError(
                "No valid GEMINI_API_KEY is configured.",
                status="UNCONFIGURED",
            )

        from google import genai
        from google.genai import types

        timeout_ms = max(1, int(self.timeout_seconds * 1000))
        return genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def _invoke(self, prompt: str, config: Any) -> Any:
        import httpx
        from google.genai import errors

        client = self._build_client()
        try:
            return client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
        except LLMError:
            raise
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            status = str(getattr(exc, "status", "") or "").upper()
            detail = redact_secrets(str(getattr(exc, "message", exc)), (self._api_key,))
            logger.warning("Gemini APIError (code=%s, status=%s): %s", code, status, detail)

            lowered = detail.lower()
            if (
                code in (401, 403)
                or status in {"UNAUTHENTICATED", "PERMISSION_DENIED"}
                or "api_key_invalid" in lowered
                or "api key not valid" in lowered
            ):
                raise LLMAuthenticationError(
                    "Gemini API key was rejected.",
                    code=code,
                    status=status or "UNAUTHENTICATED",
                ) from exc

            if code == 429 or status == "RESOURCE_EXHAUSTED" or "quota" in lowered or "rate limit" in lowered:
                raise LLMRateLimitError(
                    "Gemini API rate limit or quota exceeded.",
                    code=code,
                    status=status or "RESOURCE_EXHAUSTED",
                ) from exc

            if code == 404 or status == "NOT_FOUND":
                raise LLMModelNotFoundError(
                    f"Configured Gemini model '{self.model_name}' was not found or is unavailable.",
                    code=code,
                    status=status or "NOT_FOUND",
                ) from exc

            raise LLMError(
                "Gemini API request failed.",
                code=code,
                status=status or "API_ERROR",
            ) from exc
        except (httpx.RequestError, ConnectionError, TimeoutError, OSError) as exc:
            logger.warning(
                "Gemini network error (%s): %s",
                type(exc).__name__,
                redact_secrets(str(exc), (self._api_key,)),
            )
            raise LLMNetworkError(
                f"Network or timeout error reaching Gemini API ({type(exc).__name__}).",
                status="NETWORK_ERROR",
            ) from exc
        except Exception as exc:
            logger.warning(
                "Unexpected Gemini client error (%s): %s",
                type(exc).__name__,
                redact_secrets(str(exc), (self._api_key,)),
            )
            raise LLMError(
                f"Unexpected error invoking Gemini provider ({type(exc).__name__}).",
                status="UNEXPECTED_ERROR",
            ) from exc

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int = 512,
    ) -> str:
        from google.genai import types

        if not prompt or not prompt.strip():
            raise LLMResponseError("Prompt must not be empty.", status="EMPTY_PROMPT")

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        response = self._invoke(prompt, config)

        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()

        logger.warning("Gemini returned an empty or unexpected text payload.")
        raise LLMResponseError(
            "Gemini returned an empty or unexpected text response.",
            status="EMPTY_RESPONSE",
        )

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[TModel],
        *,
        system_instruction: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> TModel:
        from google.genai import types

        if not prompt or not prompt.strip():
            raise LLMResponseError("Prompt must not be empty.", status="EMPTY_PROMPT")

        sanitized_schema = _sanitize_gemini_schema(response_schema.model_json_schema())
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
            response_schema=sanitized_schema,
        )
        response = self._invoke(prompt, config)

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_schema):
            return parsed
        if isinstance(parsed, dict):
            try:
                return response_schema.model_validate(parsed)
            except ValidationError as exc:
                logger.warning("Gemini parsed payload failed schema validation: %s", exc)
                raise LLMResponseError(
                    "Gemini structured response failed schema validation.",
                    status="SCHEMA_VALIDATION_ERROR",
                ) from exc

        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            logger.warning("Gemini returned an empty structured response payload.")
            raise LLMResponseError(
                "Gemini returned an empty structured response.",
                status="EMPTY_RESPONSE",
            )

        try:
            return response_schema.model_validate_json(raw_text.strip())
        except ValidationError as exc:
            logger.warning(
                "Gemini JSON response failed schema validation: %s",
                redact_secrets(str(exc), (self._api_key,)),
            )
            raise LLMResponseError(
                "Gemini returned malformed JSON or schema-invalid structured output.",
                status="INVALID_JSON",
            ) from exc
