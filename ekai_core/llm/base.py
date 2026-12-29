"""Provider-independent LLM interface and error hierarchy for EKAI."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)


class LLMError(Exception):
    """Base exception for all LLM provider failures."""

    def __init__(self, message: str, *, code: int | None = None, status: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class LLMConfigurationError(LLMError):
    """Raised when provider credentials or configuration are missing or invalid."""


class LLMAuthenticationError(LLMError):
    """Raised when the provider rejects the configured credentials."""


class LLMRateLimitError(LLMError):
    """Raised when the provider reports rate limiting or quota exhaustion."""


class LLMModelNotFoundError(LLMError):
    """Raised when the configured model is unavailable or not found."""


class LLMNetworkError(LLMError):
    """Raised on network, DNS, connection, or timeout failures."""


class LLMResponseError(LLMError):
    """Raised when the provider returns an empty, malformed, or schema-invalid response."""


class LLMProvider(ABC):
    """Abstract provider interface decoupling EKAI reasoning from specific SDKs."""

    provider_name: str

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int = 512,
    ) -> str:
        """Generate plain text from a prompt."""

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        response_schema: type[TModel],
        *,
        system_instruction: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> TModel:
        """Generate and validate a structured Pydantic model response."""
