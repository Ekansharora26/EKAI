import unittest
from unittest.mock import MagicMock

from ekai_core.llm.base import LLMRateLimitError, LLMResponseError
from ekai_core.modules.strategist import evaluate_strategy
from ekai_core.schemas import CriterionScore, ProjectProfile, StrategistReport


def _make_profile() -> ProjectProfile:
    return ProjectProfile(
        raw_input="Build a CLI tool in Python that scans Dockerfiles for CVEs for DevOps engineers.",
        mode="idea",
        category="Cybersecurity",
        summary="CLI Dockerfile CVE scanner.",
        technologies=["Python", "Docker"],
        target_users=["DevOps engineers"],
        stated_facts=["CLI tool in Python", "scans Dockerfiles for CVEs"],
        inferred_assumptions=["Requires internet access for CVE DB"],
        missing_information=["Offline caching strategy"],
        completeness_score=70,
        explicit_scope=True,
        is_coherent=True,
    )


def _make_strategist_report(
    *,
    feas_facts: list[str] | None = None,
    feas_score: int = 85,
    raw_complexity: int = 20,
    raw_resources: int = 10,
) -> StrategistReport:
    return StrategistReport(
        technical_feasibility=CriterionScore(
            name="Technical Feasibility",
            score=feas_score,
            rationale="Well-scoped CLI tool.",
            facts=feas_facts if feas_facts is not None else ["CLI tool in Python"],
        ),
        innovation=CriterionScore(
            name="Innovation",
            score=68,
            rationale="Focused security automation.",
            facts=["scans Dockerfiles for CVEs"],
        ),
        implementation_complexity=CriterionScore(
            name="Implementation Complexity",
            score=100 - raw_complexity,
            raw_score=raw_complexity,
            is_cost_dimension=True,
            rationale="Lean CLI scope.",
        ),
        scalability=CriterionScore(
            name="Scalability",
            score=76,
            rationale="Stateless CLI runs per repo.",
            facts=[],
        ),
        practical_usefulness=CriterionScore(
            name="Practical Usefulness",
            score=84,
            rationale="Useful in CI/CD pipelines.",
            facts=["scans Dockerfiles for CVEs"],
        ),
        resource_requirements=CriterionScore(
            name="Resource Requirements",
            score=100 - raw_resources,
            raw_score=raw_resources,
            is_cost_dimension=True,
            rationale="Runs locally.",
        ),
        problem_solution_alignment="Strong alignment with container security checks.",
        market_user_relevance="Relevant to DevOps engineers.",
        strategic_opportunities=["SARIF output for GitHub Code Scanning"],
    )


class TestStrategistV2(unittest.TestCase):
    def test_independent_execution_and_evidence_reclassification(self) -> None:
        profile = _make_profile()
        report = _make_strategist_report(
            feas_facts=[
                "CLI tool in Python",
                "Uses offline Redis cluster for caching",  # fabricated & touches missing_info
            ],
            feas_score=85,
        )
        provider = MagicMock()
        provider.generate_structured.return_value = report

        exec_res = evaluate_strategy(profile, profile.raw_input, provider=provider)
        self.assertFalse(exec_res.used_fallback)
        self.assertEqual(exec_res.module_name, "strategist")

        # Valid fact retained; unsupported claim moved to assumptions.
        feas = exec_res.result.technical_feasibility
        self.assertEqual(feas.facts, ["CLI tool in Python"])
        self.assertTrue(any("offline Redis cluster" in a for a in feas.assumptions))

        # High score (76) without grounded facts is flagged.
        scale = exec_res.result.scalability
        self.assertTrue(any("without stated facts" in a.lower() for a in scale.assumptions))

        # Cost dimensions preserve raw_score and favorability.
        self.assertEqual(exec_res.result.implementation_complexity.raw_score, 20)
        self.assertEqual(exec_res.result.implementation_complexity.score, 80)

        # Prompt confirms independence (never references CriticReport payload).
        sent_prompt = provider.generate_structured.call_args.args[0]
        self.assertIn(profile.raw_input, sent_prompt)
        self.assertIn("NOT received a CriticReport", sent_prompt)

    def test_retry_limit_on_malformed_structured_output(self) -> None:
        profile = _make_profile()
        provider = MagicMock()
        provider.generate_structured.side_effect = LLMResponseError("Bad JSON", status="INVALID_JSON")

        exec_res = evaluate_strategy(profile, profile.raw_input, provider=provider)
        self.assertTrue(exec_res.used_fallback)
        self.assertEqual(exec_res.retry_count, 1)
        self.assertEqual(provider.generate_structured.call_count, 2)
        self.assertEqual(exec_res.error_type, "LLMResponseError")

    def test_zero_retry_fallback_on_rate_limit(self) -> None:
        profile = _make_profile()
        provider = MagicMock()
        provider.generate_structured.side_effect = LLMRateLimitError("429 Quota", code=429)

        exec_res = evaluate_strategy(profile, profile.raw_input, provider=provider)
        self.assertTrue(exec_res.used_fallback)
        self.assertEqual(exec_res.retry_count, 0)
        self.assertEqual(provider.generate_structured.call_count, 1)
        self.assertEqual(exec_res.error_type, "LLMRateLimitError")


if __name__ == "__main__":
    unittest.main()
