"""Centralized environment and model configuration for EKAI."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_LLM_TIMEOUT_SECONDS = 20.0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

# Preserve existing .env loading behavior on import without overriding OS env vars.
load_dotenv(dotenv_path=ENV_PATH, override=False)


def load_environment(override: bool = False) -> bool:
    """Load environment variables from the project root .env file if present."""
    return load_dotenv(dotenv_path=ENV_PATH, override=override)


def is_placeholder_secret(value: str | None) -> bool:
    """Return True if a secret value is empty or an example placeholder."""
    if not value:
        return True
    lowered = value.strip().lower()
    return (
        not lowered
        or lowered.startswith("your-")
        or "placeholder" in lowered
        or lowered in {"changeme", "replace-me", "none", "null"}
    )


def redact_secrets(text: str | None, extra_secrets: tuple[str, ...] = ()) -> str:
    """Remove API keys and credential-like tokens from text before logging or display."""
    cleaned = text or ""
    for secret in extra_secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = re.sub(r"AIza[A-Za-z0-9_\-]+", "[REDACTED_KEY]", cleaned)
    cleaned = re.sub(r"sk-(?:proj-|ant-)?[A-Za-z0-9_\-]+", "[REDACTED_KEY]", cleaned)
    cleaned = re.sub(r"(?i)(key=)[^&\s'\"`]+", r"\1[REDACTED]", cleaned)
    cleaned = re.sub(r"(?i)(authorization:\s*bearer\s+)\S+", r"\1[REDACTED]", cleaned)
    return cleaned


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for EKAI."""

    gemini_api_key: str
    gemini_model: str = DEFAULT_GEMINI_MODEL
    llm_provider: str = DEFAULT_LLM_PROVIDER
    timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS

    @property
    def has_valid_gemini_key(self) -> bool:
        """Return True when a non-placeholder Gemini API key is configured."""
        return not is_placeholder_secret(self.gemini_api_key)

    def __repr__(self) -> str:
        key_state = "[CONFIGURED]" if self.has_valid_gemini_key else "[UNCONFIGURED]"
        return (
            f"Settings(gemini_api_key={key_state!r}, "
            f"gemini_model={self.gemini_model!r}, "
            f"llm_provider={self.llm_provider!r}, "
            f"timeout_seconds={self.timeout_seconds!r})"
        )


def get_settings(*, reload_env: bool = False) -> Settings:
    """Read current EKAI settings from environment variables."""
    if reload_env:
        load_environment(override=False)

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    model = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    provider = (os.getenv("EKAI_LLM_PROVIDER") or DEFAULT_LLM_PROVIDER).strip().lower() or DEFAULT_LLM_PROVIDER

    raw_timeout = (os.getenv("EKAI_LLM_TIMEOUT_SECONDS") or "").strip()
    timeout = DEFAULT_LLM_TIMEOUT_SECONDS
    if raw_timeout:
        try:
            parsed_timeout = float(raw_timeout)
            if parsed_timeout > 0:
                timeout = parsed_timeout
        except ValueError:
            timeout = DEFAULT_LLM_TIMEOUT_SECONDS

    return Settings(
        gemini_api_key=api_key,
        gemini_model=model,
        llm_provider=provider,
        timeout_seconds=timeout,
    )
