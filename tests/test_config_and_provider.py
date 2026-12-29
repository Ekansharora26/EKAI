import io
import logging
import os
import unittest
from unittest.mock import MagicMock, patch

import httpx
from google.genai import errors as genai_errors

from ekai_core.config import (
    DEFAULT_GEMINI_MODEL,
    Settings,
    get_settings,
    is_placeholder_secret,
    redact_secrets,
)
from ekai_core.llm import (
    GeminiProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMModelNotFoundError,
    LLMNetworkError,
    LLMRateLimitError,
    LLMResponseError,
)
from ekai_core.schemas import Roadmap


class TestConfigAndRedaction(unittest.TestCase):
    def test_placeholder_detection(self) -> None:
        self.assertTrue(is_placeholder_secret(""))
        self.assertTrue(is_placeholder_secret(None))
        self.assertTrue(is_placeholder_secret("your-gemini-api-key-here"))
        self.assertTrue(is_placeholder_secret("placeholder-value"))
        self.assertFalse(is_placeholder_secret("AIzaSyDummyValidLookingKey123456789"))

    def test_redact_secrets_strips_keys_and_urls(self) -> None:
        fake_key = "AIzaSyFakeTestSecretKeyValue1234567890"
        raw = f"Failed calling https://generativelanguage.googleapis.com?key={fake_key} with {fake_key}"
        cleaned = redact_secrets(raw, (fake_key,))
        self.assertNotIn(fake_key, cleaned)
        self.assertIn("[REDACTED]", cleaned)

    def test_settings_repr_never_exposes_key(self) -> None:
        fake_key = "AIzaSyFakeTestSecretKeyValue1234567890"
        s = Settings(gemini_api_key=fake_key)
        self.assertNotIn(fake_key, repr(s))
        self.assertIn("[CONFIGURED]", repr(s))
        self.assertEqual(s.gemini_model, DEFAULT_GEMINI_MODEL)

    def test_get_settings_defaults_model_when_unset(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GEMINI_MODEL": ""}, clear=False):
            s = get_settings(reload_env=False)
            self.assertEqual(s.gemini_model, "gemini-3.5-flash-lite")
            self.assertFalse(s.has_valid_gemini_key)


class TestGeminiProvider(unittest.TestCase):
    FAKE_KEY = "AIzaSyFakeTestSecretKeyValue1234567890"

    def setUp(self) -> None:
        self.log_stream = io.StringIO()
        self.handler = logging.StreamHandler(self.log_stream)
        self.logger = logging.getLogger("ekai_core.llm.gemini_provider")
        self.logger.addHandler(self.handler)
        self.logger.setLevel(logging.WARNING)

    def tearDown(self) -> None:
        self.logger.removeHandler(self.handler)

    def test_missing_and_placeholder_api_key_raises_configuration_error(self) -> None:
        for bad_key in ("", "   ", "your-gemini-api-key-here"):
            provider = GeminiProvider(api_key=bad_key, model_name="gemini-3.5-flash-lite")
            with self.assertRaises(LLMConfigurationError):
                provider.generate_text("Hello")

    def test_structured_response_parsing_from_json_text(self) -> None:
        mock_resp = MagicMock()
        mock_resp.parsed = None
        mock_resp.text = (
            '{"suggested_tech_stack": ["Python"], '
            '"development_milestones": ["M1"], '
            '"implementation_stages": ["S1"], '
            '"testing_strategy": ["Unit tests"], '
            '"future_improvements": ["CLI flags"]}'
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_resp

        provider = GeminiProvider(api_key=self.FAKE_KEY, model_name="gemini-3.5-flash-lite")
        with patch("google.genai.Client", return_value=mock_client):
            roadmap = provider.generate_structured("Build a roadmap", Roadmap)

        self.assertIsInstance(roadmap, Roadmap)
        self.assertEqual(roadmap.suggested_tech_stack, ["Python"])
        self.assertEqual(roadmap.development_milestones, ["M1"])

    def test_structured_response_parsing_from_parsed_object(self) -> None:
        expected = Roadmap(suggested_tech_stack=["FastAPI"])
        mock_resp = MagicMock()
        mock_resp.parsed = expected
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_resp

        provider = GeminiProvider(api_key=self.FAKE_KEY)
        with patch("google.genai.Client", return_value=mock_client):
            result = provider.generate_structured("Build a roadmap", Roadmap)

        self.assertEqual(result, expected)

    def test_invalid_credentials_maps_to_auth_error_and_redacts_secret(self) -> None:
        err = genai_errors.APIError(
            403,
            {"error": {"code": 403, "status": "PERMISSION_DENIED", "message": f"API_KEY_INVALID key={self.FAKE_KEY}"}},
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = err

        provider = GeminiProvider(api_key=self.FAKE_KEY)
        with patch("google.genai.Client", return_value=mock_client):
            with self.assertRaises(LLMAuthenticationError) as ctx:
                provider.generate_text("Hello")

        self.assertNotIn(self.FAKE_KEY, str(ctx.exception))
        self.assertNotIn(self.FAKE_KEY, self.log_stream.getvalue())

    def test_rate_limit_maps_to_rate_limit_error(self) -> None:
        err = genai_errors.APIError(
            429,
            {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}},
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = err

        provider = GeminiProvider(api_key=self.FAKE_KEY)
        with patch("google.genai.Client", return_value=mock_client):
            with self.assertRaises(LLMRateLimitError):
                provider.generate_text("Hello")

    def test_model_not_found_maps_to_model_not_found_error(self) -> None:
        err = genai_errors.APIError(
            404,
            {"error": {"code": 404, "status": "NOT_FOUND", "message": "Model missing"}},
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = err

        provider = GeminiProvider(api_key=self.FAKE_KEY, model_name="gemini-missing")
        with patch("google.genai.Client", return_value=mock_client):
            with self.assertRaises(LLMModelNotFoundError):
                provider.generate_text("Hello")

    def test_timeout_and_network_error_maps_to_network_error_without_secret(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = httpx.ConnectTimeout(
            f"Timeout calling https://example.com?key={self.FAKE_KEY}"
        )

        provider = GeminiProvider(api_key=self.FAKE_KEY, timeout_seconds=5.0)
        with patch("google.genai.Client", return_value=mock_client):
            with self.assertRaises(LLMNetworkError) as ctx:
                provider.generate_text("Hello")

        self.assertNotIn(self.FAKE_KEY, str(ctx.exception))
        self.assertNotIn(self.FAKE_KEY, self.log_stream.getvalue())

    def test_malformed_and_empty_structured_responses_raise_response_error(self) -> None:
        provider = GeminiProvider(api_key=self.FAKE_KEY)

        # Malformed JSON
        bad_json_resp = MagicMock()
        bad_json_resp.parsed = None
        bad_json_resp.text = "{not valid json"
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = bad_json_resp
        with patch("google.genai.Client", return_value=mock_client):
            with self.assertRaises(LLMResponseError):
                provider.generate_structured("Hello", Roadmap)

        # Empty response
        empty_resp = MagicMock()
        empty_resp.parsed = None
        empty_resp.text = "   "
        mock_client.models.generate_content.return_value = empty_resp
        with patch("google.genai.Client", return_value=mock_client):
            with self.assertRaises(LLMResponseError):
                provider.generate_structured("Hello", Roadmap)


if __name__ == "__main__":
    unittest.main()
