import logging
import os
import re
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

from ekai_core.modules.text_utils import (
    MAX_INPUT_CHARS,
    UNTRUSTED_DATA_INSTRUCTION,
    fence_untrusted_submission,
)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_PATH = _PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=_ENV_PATH, override=False)

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are a senior software engineer explaining an engineering evaluation decision. "
    "Explain the reasoning calmly, professionally, and concisely. "
    "Ground your explanation in the specific idea or project details, scores, and "
    "recommendations provided. Avoid hype; be honest and constructive. "
    f"{UNTRUSTED_DATA_INSTRUCTION}"
)


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    return (
        not lowered
        or lowered.startswith("your-")
        or "placeholder" in lowered
        or lowered in {"changeme", "replace-me", "none", "null"}
    )


def _redact_secrets(text: str, api_key: str = "") -> str:
    """Strip any API key or credential-like token from error or log strings."""
    cleaned = text or ""
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = re.sub(r"AIza[A-Za-z0-9_\-]+", "[REDACTED_KEY]", cleaned)
    cleaned = re.sub(r"sk-(?:proj-|ant-)?[A-Za-z0-9_\-]+", "[REDACTED_KEY]", cleaned)
    cleaned = re.sub(r"(?i)(key=)[^&\s'\"`]+", r"\1[REDACTED]", cleaned)
    return cleaned


def _build_prompt(context: str) -> str:
    fenced, was_truncated = fence_untrusted_submission(context, max_chars=MAX_INPUT_CHARS)
    note = (
        f"\n[Note: Context was truncated to {MAX_INPUT_CHARS} characters.]"
        if was_truncated
        else ""
    )
    return (
        "Review the following EKAI engineering evaluation and explain the decision "
        "rationale clearly in 3-5 concise sentences.\n"
        f"{UNTRUSTED_DATA_INSTRUCTION}{note}\n\n"
        f"{fenced}"
    )


def _generate_with_gemini(prompt: str, api_key: str, model_name: str) -> str:
    """Call Google Gemini via the official google-genai SDK."""
    import httpx
    from google import genai
    from google.genai import errors, types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=20000),
    )

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_INSTRUCTION,
                temperature=0.3,
                max_output_tokens=300,
            ),
        )
    except errors.APIError as exc:
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "").upper()
        detail = _redact_secrets(str(getattr(exc, "message", exc)), api_key)
        logger.warning("Gemini APIError (code=%s, status=%s): %s", code, status, detail)

        lowered = detail.lower()
        if code in (401, 403) or status in {"UNAUTHENTICATED", "PERMISSION_DENIED"} or "api_key_invalid" in lowered or "api key not valid" in lowered:
            return (
                "AI explanation is unavailable because the configured Gemini API key was rejected. "
                "Verify GEMINI_API_KEY in .env. EKAI’s rule-based decision remains valid."
            )
        if code == 429 or status == "RESOURCE_EXHAUSTED" or "quota" in lowered or "rate limit" in lowered:
            return (
                "AI explanation is temporarily unavailable due to Gemini API rate limits or quota exhaustion. "
                "EKAI’s rule-based decision remains valid."
            )
        if code == 404 or status == "NOT_FOUND":
            return (
                f"AI explanation is unavailable because the configured Gemini model ('{model_name}') "
                "was not found or is unavailable. Check GEMINI_MODEL in .env. EKAI’s rule-based decision remains valid."
            )
        return (
            "AI explanation could not be generated due to an API error. "
            "EKAI’s rule-based decision remains valid."
        )
    except (httpx.RequestError, ConnectionError, TimeoutError, OSError) as exc:
        logger.warning("Gemini network error: %s", _redact_secrets(type(exc).__name__, api_key))
        return (
            "AI explanation is unavailable due to a network or timeout error reaching the Gemini API. "
            "EKAI’s rule-based decision remains valid."
        )
    except Exception as exc:
        logger.warning("Unexpected Gemini client error (%s): %s", type(exc).__name__, _redact_secrets(str(exc), api_key))
        return (
            "AI explanation failed safely due to an unexpected error. "
            "EKAI’s rule-based decision remains valid."
        )

    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    logger.warning("Gemini returned an empty or unexpected response payload.")
    return (
        "AI explanation is unavailable because the model returned an empty or unexpected response. "
        "EKAI’s rule-based decision remains valid."
    )


_PROVIDERS: dict[str, Callable[[str, str, str], str]] = {
    "gemini": _generate_with_gemini,
}


def explain_decision(context: str, provider: str = "gemini") -> str:
    """
    Generate a concise AI explanation for an EKAI evaluation.
    Never crashes the app and never exposes API keys.
    """
    if not context or not context.strip():
        return "No evaluation context was provided for AI explanation."

    handler = _PROVIDERS.get(provider)
    if handler is None:
        return "AI explanation is unavailable because the configured provider is unsupported."

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if _is_placeholder(api_key):
        return (
            "AI explanation is currently unavailable because no valid GEMINI_API_KEY is configured. "
            "EKAI’s rule-based decision remains valid."
        )

    model_name = (os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    prompt = _build_prompt(context)
    return handler(prompt, api_key, model_name)
