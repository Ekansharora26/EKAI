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

    def test_int006_blocks_short_fact_substring_spoofing_and_added_guarantees(self) -> None:
        profile = _make_profile()
        report = _make_strategist_report(
            feas_facts=[
                "CLI tool in Python",  # exact match -> KEEP
                "Scanning Dockerfiles for CVEs",  # legitimate paraphrase/morphology -> KEEP
                "CLI tool in Python achieving 10x speedup with zero bugs",  # spoofing + metric + guarantee -> REJECT
                "CLI tool in Python guaranteeing 99.99% uptime",  # added guarantee + metric -> REJECT
                "Offline caching strategy with Redis",  # missing_information -> REJECT
                "Includes no Dockerfiles",  # polarity check handled safely
            ],
            feas_score=85,
        )
        provider = MagicMock()
        provider.generate_structured.return_value = report

        exec_res = evaluate_strategy(profile, profile.raw_input, provider=provider)
        feas = exec_res.result.technical_feasibility
        self.assertIn("CLI tool in Python", feas.facts)
        self.assertIn("Scanning Dockerfiles for CVEs", feas.facts)
        self.assertFalse(any("10x speedup" in f for f in feas.facts))
        self.assertFalse(any("99.99%" in f for f in feas.facts))
        self.assertFalse(any("Offline caching" in f for f in feas.facts))
        self.assertTrue(any("10x speedup" in a for a in feas.assumptions))
        self.assertTrue(any("99.99%" in a for a in feas.assumptions))
        self.assertTrue(any("Offline caching" in a for a in feas.assumptions))

        # Polarity flip rejected when source negates a term
        neg_profile = profile.model_copy(
            update={
                "raw_input": "Build a Python CLI tool with no authentication and no caching.",
                "stated_facts": ["Python CLI tool"],
            }
        )
        neg_report = _make_strategist_report(feas_facts=["Includes authentication"])
        provider2 = MagicMock()
        provider2.generate_structured.return_value = neg_report
        neg_res = evaluate_strategy(neg_profile, neg_profile.raw_input, provider=provider2)
        self.assertEqual(neg_res.result.technical_feasibility.facts, [])

    def test_phase_33b_rubric_anchors_consistency_and_boundaries(self) -> None:
        from ekai_core.modules.strategist import (
            EVALUATION_RUBRIC_ANCHORS,
            _SYSTEM_INSTRUCTION,
            format_rubric_anchors,
        )

        expected_dims = {
            "technical_feasibility": "benefit",
            "innovation": "benefit",
            "implementation_complexity": "cost",
            "scalability": "benefit",
            "practical_usefulness": "benefit",
            "resource_requirements": "cost",
        }
        self.assertEqual(set(EVALUATION_RUBRIC_ANCHORS.keys()), set(expected_dims.keys()))
        for dim, expected_dir in expected_dims.items():
            entry = EVALUATION_RUBRIC_ANCHORS[dim]
            self.assertEqual(entry["direction"], expected_dir)
            for band in ("low", "medium", "high"):
                self.assertTrue(entry[band].strip())
            self.assertIn("0-39", entry["low"])
            self.assertIn("40-69", entry["medium"])
            self.assertIn("70-100", entry["high"])

        formatted = format_rubric_anchors()
        for dim in expected_dims:
            self.assertIn(dim, formatted)
        self.assertIn("0-100", _SYSTEM_INSTRUCTION)
        self.assertIn("raw_score", _SYSTEM_INSTRUCTION)
        self.assertIn("MUST NOT receive high scores (70+)", _SYSTEM_INSTRUCTION)

        # Verify system_instruction containing rubric anchors is passed to provider
        profile = _make_profile()
        provider = MagicMock()
        provider.generate_structured.return_value = _make_strategist_report(feas_facts=[], feas_score=80)
        exec_res = evaluate_strategy(profile, profile.raw_input, provider=provider)
        sys_inst = provider.generate_structured.call_args.kwargs["system_instruction"]
        self.assertIn("Scoring Rubric Anchors", sys_inst)
        # Missing evidence on score >= 75 is flagged
        self.assertTrue(
            any("without stated facts" in a.lower() for a in exec_res.result.technical_feasibility.assumptions)
        )
        # Cost normalization remains authoritative even if score wasn't inverted by LLM
        bad_cost_report = _make_strategist_report(raw_complexity=80, raw_resources=75)
        bad_cost_report = bad_cost_report.model_copy(
            update={
                "implementation_complexity": bad_cost_report.implementation_complexity.model_copy(
                    update={"score": 80, "raw_score": 80, "is_cost_dimension": False}
                )
            }
        )
        provider.generate_structured.return_value = bad_cost_report
        cost_res = evaluate_strategy(profile, profile.raw_input, provider=provider)
        self.assertEqual(cost_res.result.implementation_complexity.raw_score, 80)
        self.assertEqual(cost_res.result.implementation_complexity.score, 20)
        self.assertTrue(cost_res.result.implementation_complexity.is_cost_dimension)


if __name__ == "__main__":
    unittest.main()
