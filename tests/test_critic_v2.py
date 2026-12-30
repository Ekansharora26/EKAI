import unittest
from unittest.mock import MagicMock

from ekai_core.llm.base import LLMNetworkError, LLMRateLimitError, LLMResponseError
from ekai_core.modules.critic import critique_architecture
from ekai_core.modules.decision_engine import DecisionEngine
from ekai_core.modules.input_intelligence import analyze_input
from ekai_core.modules.strategist import evaluate_strategy
from ekai_core.schemas import (
    CriterionScore,
    CriticReport,
    ProjectProfile,
    RiskFinding,
    StrategistReport,
)


def _make_profile() -> ProjectProfile:
    return ProjectProfile(
        raw_input="Build a Python web API using FastAPI and PostgreSQL for SaaS teams to store billing records.",
        mode="project",
        category="Web Development",
        summary="Billing records REST API.",
        technologies=["Python", "FastAPI", "PostgreSQL"],
        target_users=["SaaS teams"],
        stated_facts=[
            "Python web API using FastAPI and PostgreSQL",
            "for SaaS teams to store billing records",
        ],
        missing_information=["Authentication and RBAC"],
        completeness_score=75,
        explicit_scope=True,
        is_coherent=True,
    )


def _make_live_strategist() -> StrategistReport:
    return StrategistReport(
        technical_feasibility=CriterionScore(
            name="Technical Feasibility",
            score=84,
            rationale="Proven FastAPI + PostgreSQL stack.",
            facts=["Python web API using FastAPI and PostgreSQL"],
        ),
        innovation=CriterionScore(name="Innovation", score=62, rationale="Domain billing API."),
        implementation_complexity=CriterionScore(
            name="Implementation Complexity", score=72, raw_score=28, is_cost_dimension=True, rationale="Standard API."
        ),
        scalability=CriterionScore(name="Scalability", score=80, rationale="PostgreSQL scales well."),
        practical_usefulness=CriterionScore(
            name="Practical Usefulness",
            score=86,
            rationale="Clear SaaS billing need.",
            facts=["for SaaS teams to store billing records"],
        ),
        resource_requirements=CriterionScore(
            name="Resource Requirements", score=78, raw_score=22, is_cost_dimension=True, rationale="Modest cloud cost."
        ),
        problem_solution_alignment="Good alignment for SaaS billing.",
    )


class TestCriticV2(unittest.TestCase):
    def test_security_risk_preservation_and_deterministic_override(self) -> None:
        profile = _make_profile()
        # LLM erroneously reports overall_risk_score=10 despite critical SQLi + duplicate root cause.
        llm_critic = CriticReport(
            overall_risk_score=10,
            risk_findings=[
                RiskFinding(category="security", description="SQL injection risk", severity="critical", root_cause="sqli"),
                RiskFinding(category="architecture", description="Duplicate SQLi note", severity="medium", root_cause="sqli"),
            ],
            security_concerns=["SQL injection risk"],
            strengths=["Clean modular code", "Great README", "Unit tests"],
        )
        provider = MagicMock()
        provider.generate_structured.return_value = llm_critic

        exec_res = critique_architecture(profile, profile.raw_input, provider=provider)
        self.assertFalse(exec_res.used_fallback)
        # Critical security risk (32) cannot be reduced by generic strengths!
        self.assertEqual(exec_res.result.overall_risk_score, 32)
        self.assertTrue(any("Overrode model overall_risk_score" in w for w in exec_res.warnings))

        sent_prompt = provider.generate_structured.call_args.args[0]
        self.assertIn(profile.raw_input, sent_prompt)
        self.assertIn("NOT received a StrategistReport", sent_prompt)

    def test_isolated_critic_fallback_preserves_live_profile_and_strategist(self) -> None:
        profile = _make_profile()
        live_strat = _make_live_strategist()

        input_provider = MagicMock()
        input_provider.generate_structured.return_value = profile
        strat_provider = MagicMock()
        strat_provider.generate_structured.return_value = live_strat
        critic_provider = MagicMock()
        critic_provider.generate_structured.side_effect = LLMRateLimitError("Quota exceeded", code=429)

        # 1. Input Intelligence succeeds
        p_res = analyze_input(profile.raw_input, mode="project", provider=input_provider)
        # 2. Strategist succeeds
        s_res = evaluate_strategy(p_res.result, profile.raw_input, provider=strat_provider)
        strat_snapshot = s_res.result.model_dump()
        # 3. Critic fails -> isolated fallback ONLY on Critic
        c_res = critique_architecture(p_res.result, profile.raw_input, provider=critic_provider)

        self.assertFalse(p_res.used_fallback)
        self.assertFalse(s_res.used_fallback)
        self.assertTrue(c_res.used_fallback)
        self.assertEqual(c_res.module_name, "critic")
        self.assertEqual(c_res.error_type, "LLMRateLimitError")
        self.assertEqual(c_res.retry_count, 0)

        # Verify StrategistReport was NEVER modified or replaced.
        self.assertEqual(s_res.result.model_dump(), strat_snapshot)
        self.assertEqual(s_res.result.problem_solution_alignment, "Good alignment for SaaS billing.")

        # DecisionEngine seamlessly integrates mixed live + isolated fallback results.
        summary = DecisionEngine().evaluate(
            p_res.result,
            s_res.result,
            c_res.result,
            explicit_scope=p_res.result.explicit_scope,
        )
        self.assertIn(summary.verdict, {"BUILD", "PIVOT", "KILL"})
        self.assertGreaterEqual(summary.overall_score, 0)
        self.assertLessEqual(summary.overall_score, 100)

    def test_retry_once_on_malformed_json_and_zero_on_network_error(self) -> None:
        profile = _make_profile()
        provider_bad = MagicMock()
        provider_bad.generate_structured.side_effect = LLMResponseError("Bad JSON", status="INVALID_JSON")
        res_bad = critique_architecture(profile, profile.raw_input, provider=provider_bad)
        self.assertTrue(res_bad.used_fallback)
        self.assertEqual(res_bad.retry_count, 1)
        self.assertEqual(provider_bad.generate_structured.call_count, 2)

        provider_net = MagicMock()
        provider_net.generate_structured.side_effect = LLMNetworkError("Timeout")
        res_net = critique_architecture(profile, profile.raw_input, provider=provider_net)
        self.assertTrue(res_net.used_fallback)
        self.assertEqual(res_net.retry_count, 0)
        self.assertEqual(provider_net.generate_structured.call_count, 1)

    def test_phase_33c_domain_checklists_and_defensive_guidance(self) -> None:
        from ekai_core.modules.critic import (
            DOMAIN_ADVERSARIAL_CHECKLISTS,
            _SYSTEM_INSTRUCTION,
            format_domain_checklist,
            get_domain_checklist,
        )
        from ekai_core.modules.decision_engine import CATEGORY_WEIGHTS

        # Every DecisionEngine category must have a dedicated non-empty checklist
        self.assertEqual(set(DOMAIN_ADVERSARIAL_CHECKLISTS.keys()), set(CATEGORY_WEIGHTS.keys()))
        for cat in CATEGORY_WEIGHTS:
            items = get_domain_checklist(cat)
            self.assertGreaterEqual(len(items), 3)
            self.assertIn(cat, format_domain_checklist(cat))

        # Unknown category falls back cleanly to General Software Engineering
        self.assertEqual(
            get_domain_checklist("Quantum Underwater Basket Weaving"),
            DOMAIN_ADVERSARIAL_CHECKLISTS["General Software Engineering"],
        )

        # Prompt injects the project's category-specific checks and preserves independence
        profile = _make_profile().model_copy(update={"category": "AI/ML"})
        provider = MagicMock()
        provider.generate_structured.return_value = CriticReport(overall_risk_score=10)
        critique_architecture(profile, profile.raw_input, provider=provider)
        sent_prompt = provider.generate_structured.call_args.args[0]
        self.assertIn("Domain-Specific Adversarial Checks (AI/ML):", sent_prompt)
        self.assertIn("Hallucination", sent_prompt)
        self.assertNotIn("Memory safety, undefined behavior", sent_prompt)
        self.assertIn("NOT received a StrategistReport", sent_prompt)

        # System instruction explicitly protects defensive/research/educational security tools
        self.assertIn("defensive security tools", _SYSTEM_INSTRUCTION)
        self.assertIn("Do NOT invent technologies", _SYSTEM_INSTRUCTION)


if __name__ == "__main__":
    unittest.main()
