import re
import unittest

from ekai_core.modules.roadmap_generator import generate_roadmap, validate_roadmap_dag
from ekai_core.schemas import (
    CriterionScore,
    CriticReport,
    DecisionSummary,
    MilestoneDependency,
    MilestoneSource,
    ProjectProfile,
    RiskFinding,
    Roadmap,
    RoadmapMilestone,
    StrategistReport,
)


def _sample_profile(mode: str = "idea") -> ProjectProfile:
    return ProjectProfile(
        raw_input="Build a Python CLI CVE scanner for Dockerfiles in CI/CD pipelines.",
        mode=mode,  # type: ignore[arg-type]
        category="Cybersecurity",
        summary="CLI Dockerfile CVE scanner.",
        proposed_solution="Parse Dockerfiles and emit SARIF findings.",
        core_features=["Dockerfile parser", "SARIF output"],
        technologies=["Python", "Docker", "SARIF"],
        target_users=["DevOps engineers", "Security teams"],
        missing_information=["Custom ignore rule syntax"],
        inferred_assumptions=["CI runners have internet access for CVE lookup"],
        completeness_score=78,
        explicit_scope=True,
    )


def _sample_strategist(*, is_clone: bool = False) -> StrategistReport:
    return StrategistReport(
        technical_feasibility=CriterionScore(name="Technical Feasibility", score=88, rationale="ok"),
        innovation=CriterionScore(name="Innovation", score=72, rationale="ok"),
        implementation_complexity=CriterionScore(
            name="Implementation Complexity", score=80, raw_score=20, is_cost_dimension=True, rationale="ok"
        ),
        scalability=CriterionScore(name="Scalability", score=82, rationale="ok"),
        practical_usefulness=CriterionScore(name="Practical Usefulness", score=88, rationale="ok"),
        resource_requirements=CriterionScore(
            name="Resource Requirements", score=90, raw_score=10, is_cost_dimension=True, rationale="ok"
        ),
        strategic_opportunities=["GitHub Code Scanning action integration"],
        recommended_next_steps=["Build Dockerfile instruction parser"],
        anti_patterns=["Avoid regex-only secret scanning"],
        is_commodity_clone=is_clone,
    )


def _sample_critic() -> CriticReport:
    return CriticReport(
        overall_risk_score=32,
        risk_findings=[
            RiskFinding(
                category="security",
                description="Secrets detected may leak into CI logs.",
                severity="high",
                root_cause="log_leakage",
            )
        ],
        security_concerns=["Secrets detected may leak into CI logs."],
        technical_weaknesses=["Automated tests are not detailed."],
        scalability_limitations=["Large monorepo scanning latency."],
        strategic_improvements=["Redact matched secrets before printing."],
    )


def _sample_decision(verdict: str, score: int) -> DecisionSummary:
    band = "Strong" if score >= 80 else ("Adequate" if score >= 60 else "Weak")
    return DecisionSummary(
        overall_score=score,
        rating_band=band,  # type: ignore[arg-type]
        verdict=verdict,  # type: ignore[arg-type]
        confidence="High",
        confidence_score=80,
        calculation_explanation=f"Score={score}, verdict={verdict}.",
    )


class TestRoadmapGenerator(unittest.TestCase):
    def test_build_roadmap_structure_traceability_and_legacy_fields(self) -> None:
        res = generate_roadmap(
            _sample_profile(),
            _sample_strategist(),
            _sample_critic(),
            _sample_decision("BUILD", 83),
        )
        rm = res.result
        self.assertIsInstance(rm, Roadmap)
        self.assertEqual(res.module_name, "roadmap_generator")
        self.assertFalse(res.used_fallback)
        self.assertEqual(rm.verdict, "BUILD")

        # Legacy 5 fields preserved with exact list[str] type and populated
        for field in (
            "suggested_tech_stack",
            "development_milestones",
            "implementation_stages",
            "testing_strategy",
            "future_improvements",
        ):
            val = getattr(rm, field)
            self.assertIsInstance(val, list)
            self.assertTrue(all(isinstance(item, str) for item in val))
            self.assertGreaterEqual(len(val), 1)

        # Short-term and long-term phases present
        phases = {m.phase for m in rm.milestones}
        self.assertEqual(phases, {"short_term", "long_term"})

        # Every milestone has >= 1 traceable source
        for m in rm.milestones:
            self.assertGreaterEqual(len(m.sources), 1)

        # No fabricated dates, weeks, hours, or dollar budgets
        serialized = rm.model_dump_json()
        self.assertIsNone(re.search(r"\b\d+\s*(weeks?|days?|hours?|months?)\b", serialized, re.I))
        self.assertIsNone(re.search(r"\$\s*\d+", serialized))

    def test_pivot_roadmap_prioritizes_gaps_and_reevaluation_gate(self) -> None:
        prof = _sample_profile().model_copy(
            update={"contradictions": ["Zero budget conflicts with dedicated GPU cluster."]}
        )
        res = generate_roadmap(
            prof,
            _sample_strategist(is_clone=True),
            _sample_critic(),
            _sample_decision("PIVOT", 58),
        )
        rm = res.result
        self.assertEqual(rm.verdict, "PIVOT")
        self.assertIn("Zero budget", " ".join(rm.milestones[0].deliverables))
        self.assertTrue(any("Re-Evaluation Gate" in m.title for m in rm.milestones))
        self.assertTrue(any("commodity" in d.lower() for d in rm.milestones[1].deliverables))

    def test_kill_roadmap_has_no_build_plan_or_future_improvements(self) -> None:
        res = generate_roadmap(
            _sample_profile(mode="project"),
            _sample_strategist(is_clone=True),
            _sample_critic(),
            _sample_decision("KILL", 38),
        )
        rm = res.result
        self.assertEqual(rm.verdict, "KILL")
        self.assertEqual(rm.suggested_tech_stack, [])
        self.assertEqual(rm.future_improvements, [])
        self.assertTrue(all(m.phase == "short_term" for m in rm.milestones))
        self.assertGreaterEqual(len(rm.stop_or_reconsider_notes), 1)
        self.assertTrue(any("Halt Implementation" in m.title for m in rm.milestones))
        self.assertTrue(any("Archive Prototype" in m.title for m in rm.milestones))

    def test_standard_prerequisite_is_explicitly_labeled_when_info_absent(self) -> None:
        bare_profile = ProjectProfile(
            raw_input="Build a small internal script.",
            category="General Software Engineering",
            summary="Small script.",
            completeness_score=50,
        )
        bare_critic = CriticReport(overall_risk_score=10)
        res = generate_roadmap(
            bare_profile,
            _sample_strategist(),
            bare_critic,
            _sample_decision("BUILD", 75),
        )
        all_source_types = {s.source_type for m in res.result.milestones for s in m.sources}
        self.assertIn("standard_prerequisite", all_source_types)

    def test_dag_validation_rejects_invalid_graphs(self) -> None:
        src = [MilestoneSource(source_type="standard_prerequisite", source_field="test", detail="d")]

        # Duplicate ID
        with self.assertRaises(ValueError):
            validate_roadmap_dag(
                [
                    RoadmapMilestone(id="M1", title="A", phase="short_term", priority="high", effort="low", objective="o", sources=src),
                    RoadmapMilestone(id="M1", title="B", phase="short_term", priority="high", effort="low", objective="o", sources=src),
                ]
            )

        # Unknown dependency
        with self.assertRaises(ValueError):
            validate_roadmap_dag(
                [
                    RoadmapMilestone(
                        id="M1", title="A", phase="short_term", priority="high", effort="low", objective="o",
                        dependencies=[MilestoneDependency(milestone_id="M99")],
                        sources=src,
                    )
                ]
            )

        # Self-dependency
        with self.assertRaises(ValueError):
            validate_roadmap_dag(
                [
                    RoadmapMilestone(
                        id="M1", title="A", phase="short_term", priority="high", effort="low", objective="o",
                        dependencies=[MilestoneDependency(milestone_id="M1")],
                        sources=src,
                    )
                ]
            )

        # Cycle M1 -> M2 -> M1
        with self.assertRaises(ValueError):
            validate_roadmap_dag(
                [
                    RoadmapMilestone(
                        id="M1", title="A", phase="short_term", priority="high", effort="low", objective="o",
                        dependencies=[MilestoneDependency(milestone_id="M2")],
                        sources=src,
                    ),
                    RoadmapMilestone(
                        id="M2", title="B", phase="short_term", priority="high", effort="low", objective="o",
                        dependencies=[MilestoneDependency(milestone_id="M1")],
                        sources=src,
                    ),
                ]
            )

    def test_determinism(self) -> None:
        p, s, c, d = _sample_profile(), _sample_strategist(), _sample_critic(), _sample_decision("BUILD", 83)
        r1 = generate_roadmap(p, s, c, d)
        r2 = generate_roadmap(p, s, c, d)
        self.assertEqual(r1.model_dump(), r2.model_dump())


if __name__ == "__main__":
    unittest.main()
