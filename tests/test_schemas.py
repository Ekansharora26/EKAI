import unittest

from pydantic import ValidationError

from ekai_core.schemas import (
    CriterionScore,
    CriticReport,
    DecisionSummary,
    EvaluationResult,
    ProjectProfile,
    Roadmap,
    StrategistReport,
)


def _sample_criterion(name: str = "Technical Feasibility", score: int = 80) -> CriterionScore:
    return CriterionScore(
        name=name,
        score=score,
        weight=0.2,
        rationale="Clear architecture and standard dependencies.",
        facts=["Uses Python and FastAPI."],
        assumptions=["Traffic stays under 100 RPS initially."],
    )


def _sample_profile() -> ProjectProfile:
    return ProjectProfile(
        raw_input="Build a CLI tool that audits Python dependencies for CVEs.",
        mode="idea",
        category="Developer Tooling / Security",
        summary="CLI dependency vulnerability auditor for Python projects.",
        objectives=["Scan requirements.txt", "Report CVEs"],
        technologies=["Python", "OSV API"],
        target_users=["Python developers"],
        stated_facts=["Targets Python dependencies"],
        inferred_assumptions=["Requires internet access for CVE lookup"],
        missing_information=["Offline caching requirement"],
        completeness_score=75,
    )


def _sample_strategist() -> StrategistReport:
    return StrategistReport(
        technical_feasibility=_sample_criterion("Technical Feasibility", 85),
        innovation=_sample_criterion("Innovation", 65),
        implementation_complexity=_sample_criterion("Implementation Complexity", 70),
        scalability=_sample_criterion("Scalability", 75),
        practical_usefulness=_sample_criterion("Practical Usefulness", 88),
        resource_requirements=_sample_criterion("Resource Requirements", 82),
        recommended_next_steps=["Define OSV API client"],
        anti_patterns=["Avoid scraping HTML pages"],
    )


def _sample_critic() -> CriticReport:
    return CriticReport(
        overall_risk_score=35,
        strengths=["Focused scope"],
        technical_weaknesses=["No local cache mentioned"],
        architectural_risks=["Single external API dependency"],
        missing_requirements=["CI exit code specification"],
        security_concerns=["Untrusted lockfile parsing"],
        unrealistic_assumptions=["Always-online CI runners"],
        potential_failures=["Rate limiting on large monorepos"],
        strategic_improvements=["Add local vulnerability cache"],
    )


def _sample_decision() -> DecisionSummary:
    return DecisionSummary(
        overall_score=78,
        rating_band="Adequate",
        verdict="BUILD",
        confidence="Medium",
        weighted_breakdown={
            "technical_feasibility": 85.0,
            "practical_usefulness": 88.0,
        },
        calculation_explanation="Weighted average across 6 criteria = 78.",
    )


class TestSchemasValidation(unittest.TestCase):
    def test_full_evaluation_result_validates(self) -> None:
        result = EvaluationResult(
            profile=_sample_profile(),
            strategist=_sample_strategist(),
            critic=_sample_critic(),
            decision=_sample_decision(),
            roadmap=Roadmap(
                suggested_tech_stack=["Python 3.12", "httpx", "packaging"],
                development_milestones=["M1: Parser", "M2: OSV Client"],
                implementation_stages=["Stage 1: CLI"],
                testing_strategy=["Unit tests with mocked OSV responses"],
                future_improvements=["SARIF output"],
            ),
            ai_explanation="Solid focused utility with manageable scope.",
            execution_mode="gemini",
            provider_name="gemini",
            model_name="gemini-3.5-flash-lite",
        )
        self.assertEqual(result.decision.verdict, "BUILD")
        self.assertEqual(result.profile.completeness_score, 75)

    def test_score_bounds_reject_negative_and_over_100(self) -> None:
        with self.assertRaises(ValidationError):
            _sample_criterion(score=-1)

        with self.assertRaises(ValidationError):
            _sample_criterion(score=101)

        with self.assertRaises(ValidationError):
            ProjectProfile(
                raw_input="Test",
                category="Backend",
                summary="Test summary",
                completeness_score=105,
            )

        with self.assertRaises(ValidationError):
            CriticReport(overall_risk_score=-5)

        with self.assertRaises(ValidationError):
            DecisionSummary(
                overall_score=120,
                rating_band="Strong",
                verdict="BUILD",
                confidence="High",
                calculation_explanation="Invalid",
            )

        with self.assertRaises(ValidationError):
            DecisionSummary(
                overall_score=80,
                rating_band="Strong",
                verdict="BUILD",
                confidence="High",
                weighted_breakdown={"feasibility": 105.0},
                calculation_explanation="Invalid breakdown",
            )

    def test_required_fields_enforced(self) -> None:
        with self.assertRaises(ValidationError):
            ProjectProfile(
                raw_input="",
                category="Backend",
                summary="Summary",
                completeness_score=50,
            )

        with self.assertRaises(ValidationError):
            CriterionScore(name="Feasibility", score=80)  # missing rationale

        with self.assertRaises(ValidationError):
            StrategistReport(technical_feasibility=_sample_criterion())  # missing 5 criteria

        with self.assertRaises(ValidationError):
            DecisionSummary(
                overall_score=70,
                rating_band="Adequate",
                verdict="UNKNOWN",  # invalid literal
                confidence="Medium",
                calculation_explanation="Test",
            )

    def test_extra_fields_forbidden(self) -> None:
        with self.assertRaises(ValidationError):
            Roadmap(unexpected_field="nope")


if __name__ == "__main__":
    unittest.main()
