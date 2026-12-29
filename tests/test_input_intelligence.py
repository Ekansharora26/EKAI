import unittest
from unittest.mock import MagicMock

from ekai_core.llm.base import LLMRateLimitError, LLMResponseError
from ekai_core.modules.input_intelligence import analyze_input, is_claim_grounded_in_source
from ekai_core.schemas import ModuleExecutionResult, ProjectProfile


class TestInputIntelligenceV2(unittest.TestCase):
    def test_generic_execution_wrapper_validates_with_pydantic_v2(self) -> None:
        profile = ProjectProfile(
            raw_input="Build a CLI CVE scanner for Dockerfiles",
            category="Cybersecurity",
            summary="CLI scanner for Dockerfiles",
            completeness_score=55,
        )
        wrapped = ModuleExecutionResult[ProjectProfile](
            module_name="input_intelligence",
            result=profile,
            used_fallback=False,
            retry_count=0,
        )
        dumped = wrapped.model_dump()
        restored = ModuleExecutionResult[ProjectProfile].model_validate(dumped)
        self.assertEqual(restored.module_name, "input_intelligence")
        self.assertEqual(restored.result.category, "Cybersecurity")
        self.assertFalse(restored.used_fallback)

    def test_concise_meaningful_input_stays_coherent_with_warning(self) -> None:
        raw = "Build a CLI CVE scanner for Dockerfiles"
        llm_profile = ProjectProfile(
            raw_input=raw,
            mode="idea",
            category="Cybersecurity",
            summary="CLI tool scanning Dockerfiles for CVEs.",
            technologies=["Docker"],
            stated_facts=["CLI CVE scanner for Dockerfiles"],
            missing_information=["Target programming language", "CI integration"],
            completeness_score=80,
            is_coherent=True,
            explicit_scope=True,
        )
        provider = MagicMock()
        provider.generate_structured.return_value = llm_profile

        exec_res = analyze_input(raw, mode="idea", provider=provider)
        self.assertFalse(exec_res.used_fallback)
        self.assertTrue(exec_res.result.is_coherent)
        self.assertLessEqual(exec_res.result.completeness_score, 60)
        self.assertFalse(exec_res.result.explicit_scope)
        self.assertTrue(any("Concise input" in w for w in exec_res.warnings))

    def test_keyword_salad_clamped_even_if_llm_returns_high_completeness(self) -> None:
        salad = "python docker developers modular unit tests readme architecture fast 100 ms"
        inflated = ProjectProfile(
            raw_input=salad,
            mode="idea",
            category="DevOps / Cloud",
            summary="Modular Python Docker app with tests.",
            stated_facts=["Uses Python and Docker", "Has unit tests and README"],
            completeness_score=92,
            is_coherent=True,
            explicit_scope=True,
        )
        provider = MagicMock()
        provider.generate_structured.return_value = inflated

        exec_res = analyze_input(salad, mode="idea", provider=provider)
        self.assertFalse(exec_res.used_fallback)
        self.assertFalse(exec_res.result.is_coherent)
        self.assertFalse(exec_res.result.explicit_scope)
        self.assertLessEqual(exec_res.result.completeness_score, 35)
        self.assertEqual(exec_res.result.stated_facts, [])
        self.assertTrue(any("keyword list" in w.lower() or "coherent" in w.lower() for w in exec_res.warnings))

    def test_fabricated_facts_and_token_overlap_rejected_to_assumptions(self) -> None:
        raw = "Build a Python FastAPI service for teams to schedule reminders with PostgreSQL."
        # Fabricated metric (99.99%), unrelated claim sharing tokens, polarity flip, and valid claim
        self.assertFalse(is_claim_grounded_in_source("Handles 99.99% uptime for teams", raw))
        self.assertFalse(is_claim_grounded_in_source("Python FastAPI microservice deployed on AWS EKS", raw))
        self.assertFalse(
            is_claim_grounded_in_source(
                "Includes user authentication",
                "Build a Python app with no user authentication.",
            )
        )
        self.assertTrue(is_claim_grounded_in_source("Python FastAPI service", raw))

        llm_profile = ProjectProfile(
            raw_input=raw,
            category="Web Development",
            summary="Reminder scheduling API.",
            stated_facts=[
                "Python FastAPI service",
                "Guarantees 99.99% uptime with multi-region failover",
            ],
            contradictions=["No SLA specified yet."],
            missing_information=["Authentication mechanism"],
            completeness_score=65,
        )
        provider = MagicMock()
        provider.generate_structured.return_value = llm_profile

        exec_res = analyze_input(raw, provider=provider)
        self.assertEqual(exec_res.result.stated_facts, ["Python FastAPI service"])
        self.assertTrue(
            any("99.99%" in a for a in exec_res.result.inferred_assumptions)
        )
        self.assertEqual(exec_res.result.contradictions, ["No SLA specified yet."])
        self.assertEqual(exec_res.result.missing_information, ["Authentication mechanism"])

    def test_retry_once_on_malformed_response_then_succeed(self) -> None:
        raw = "Build a Python FastAPI service for developers to audit Dockerfiles."
        good_profile = ProjectProfile(
            raw_input=raw,
            category="Cybersecurity",
            summary="Dockerfile audit API.",
            stated_facts=["Python FastAPI service"],
            completeness_score=60,
        )
        provider = MagicMock()
        provider.generate_structured.side_effect = [
            LLMResponseError("Malformed JSON", status="INVALID_JSON"),
            good_profile,
        ]

        exec_res = analyze_input(raw, provider=provider)
        self.assertFalse(exec_res.used_fallback)
        self.assertEqual(exec_res.retry_count, 1)
        self.assertEqual(provider.generate_structured.call_count, 2)

    def test_zero_retry_fallback_on_rate_limit(self) -> None:
        raw = "Build a Python FastAPI service for developers to audit Dockerfiles."
        provider = MagicMock()
        provider.generate_structured.side_effect = LLMRateLimitError("Quota exceeded", code=429)

        exec_res = analyze_input(raw, provider=provider)
        self.assertTrue(exec_res.used_fallback)
        self.assertEqual(exec_res.module_name, "input_intelligence")
        self.assertEqual(exec_res.error_type, "LLMRateLimitError")
        self.assertEqual(exec_res.retry_count, 0)
        self.assertEqual(provider.generate_structured.call_count, 1)

    def test_empty_input_returns_safe_fallback_without_calling_provider(self) -> None:
        provider = MagicMock()
        exec_res = analyze_input("   ", provider=provider)
        self.assertTrue(exec_res.used_fallback)
        self.assertEqual(exec_res.result.completeness_score, 0)
        provider.generate_structured.assert_not_called()


if __name__ == "__main__":
    unittest.main()
