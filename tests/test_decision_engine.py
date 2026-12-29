import unittest

from ekai_core.modules.decision_engine import (
    CATEGORY_WEIGHTS,
    DEFAULT_CATEGORY,
    DEFAULT_RISK_PENALTY_WEIGHT,
    DecisionEngine,
    compute_overall_risk_score,
    normalize_cost_criterion,
)
from ekai_core.schemas import (
    CriterionScore,
    CriticReport,
    ProjectProfile,
    RiskFinding,
    StrategistReport,
)


def _make_profile(
    *,
    category: str = "General Software Engineering",
    completeness: int = 80,
    facts: int = 4,
    assumptions: int = 1,
    missing: int = 1,
) -> ProjectProfile:
    return ProjectProfile(
        raw_input="Sample engineering specification",
        mode="idea",
        category=category,
        summary="Sample summary",
        stated_facts=[f"Fact {i}" for i in range(facts)],
        inferred_assumptions=[f"Assumption {i}" for i in range(assumptions)],
        missing_information=[f"Missing {i}" for i in range(missing)],
        completeness_score=completeness,
    )


def _make_strategist(
    *,
    feasibility: int = 80,
    innovation: int = 75,
    raw_complexity: int = 20,
    scalability: int = 80,
    usefulness: int = 85,
    raw_resources: int = 15,
) -> StrategistReport:
    return StrategistReport(
        technical_feasibility=CriterionScore(name="Technical Feasibility", score=feasibility, rationale="ok"),
        innovation=CriterionScore(name="Innovation", score=innovation, rationale="ok"),
        implementation_complexity=CriterionScore(
            name="Implementation Complexity",
            score=100 - raw_complexity,
            raw_score=raw_complexity,
            is_cost_dimension=True,
            rationale="ok",
        ),
        scalability=CriterionScore(name="Scalability", score=scalability, rationale="ok"),
        practical_usefulness=CriterionScore(name="Practical Usefulness", score=usefulness, rationale="ok"),
        resource_requirements=CriterionScore(
            name="Resource Requirements",
            score=100 - raw_resources,
            raw_score=raw_resources,
            is_cost_dimension=True,
            rationale="ok",
        ),
    )


class TestDecisionEngine(unittest.TestCase):
    def test_all_category_weights_sum_to_one(self) -> None:
        self.assertEqual(len(CATEGORY_WEIGHTS), 8)
        for category, weights in CATEGORY_WEIGHTS.items():
            total = sum(weights.values())
            self.assertAlmostEqual(total, 1.0, places=6, msg=f"{category} weights sum to {total}")

    def test_unknown_category_falls_back_to_general(self) -> None:
        resolved, weights = DecisionEngine.get_weights("Quantum Blockchain")
        self.assertEqual(resolved, DEFAULT_CATEGORY)
        self.assertEqual(weights, CATEGORY_WEIGHTS[DEFAULT_CATEGORY])

    def test_worked_example_a_cybersecurity_build_strong_high_confidence(self) -> None:
        profile = _make_profile(category="Cybersecurity", completeness=85, facts=5, assumptions=1, missing=1)
        strategist = _make_strategist(
            feasibility=90, innovation=74, raw_complexity=15, scalability=80, usefulness=90, raw_resources=5
        )
        critic = CriticReport(overall_risk_score=20)
        summary = DecisionEngine().evaluate(profile, strategist, critic)

        self.assertEqual(summary.overall_score, 83)
        self.assertEqual(summary.rating_band, "Strong")
        self.assertEqual(summary.verdict, "BUILD")
        self.assertEqual(summary.confidence_score, 86)
        self.assertEqual(summary.confidence, "High")
        self.assertEqual(summary.risk_penalty, 3.0)
        self.assertEqual(
            summary.cost_adjustments["implementation_complexity"],
            {"raw_cost": 15, "normalized_favorability": 85},
        )
        self.assertEqual(
            summary.cost_adjustments["resource_requirements"],
            {"raw_cost": 5, "normalized_favorability": 95},
        )
        self.assertIn("100-15=85", summary.calculation_explanation)

    def test_worked_example_b_devops_pivot_weak_low_confidence(self) -> None:
        profile = _make_profile(category="DevOps / Cloud", completeness=30, facts=1, assumptions=4, missing=4)
        strategist = _make_strategist(
            feasibility=62, innovation=68, raw_complexity=52, scalability=65, usefulness=72, raw_resources=40
        )
        critic = CriticReport(overall_risk_score=55)
        summary = DecisionEngine().evaluate(profile, strategist, critic)

        self.assertEqual(summary.overall_score, 55)
        self.assertEqual(summary.rating_band, "Weak")
        self.assertEqual(summary.verdict, "PIVOT")
        self.assertEqual(summary.confidence_score, 36)
        self.assertEqual(summary.confidence, "Low")

    def test_worked_example_c_general_kill_weak_high_confidence(self) -> None:
        profile = _make_profile(
            category="General Software Engineering", completeness=75, facts=4, assumptions=1, missing=1
        )
        strategist = _make_strategist(
            feasibility=85, innovation=18, raw_complexity=10, scalability=30, usefulness=22, raw_resources=15
        )
        critic = CriticReport(overall_risk_score=60)
        summary = DecisionEngine().evaluate(profile, strategist, critic, is_commodity_clone=True)

        self.assertEqual(summary.overall_score, 45)
        self.assertEqual(summary.rating_band, "Weak")
        self.assertEqual(summary.verdict, "KILL")
        self.assertEqual(summary.confidence_score, 81)
        self.assertEqual(summary.confidence, "High")

    def test_underspecified_commodity_clone_gets_pivot_not_kill(self) -> None:
        profile = _make_profile(completeness=30, facts=1, assumptions=4, missing=4)
        strategist = _make_strategist(
            feasibility=75, innovation=25, raw_complexity=25, scalability=65, usefulness=38, raw_resources=20
        )
        critic = CriticReport(overall_risk_score=35)
        summary = DecisionEngine().evaluate(
            profile, strategist, critic, is_commodity_clone=True, explicit_scope=False
        )
        self.assertGreaterEqual(summary.overall_score, 45)
        self.assertEqual(summary.verdict, "PIVOT")

    def test_configurable_risk_penalty_weight(self) -> None:
        profile = _make_profile()
        strategist = _make_strategist(feasibility=80, innovation=80, raw_complexity=20, scalability=80, usefulness=80, raw_resources=20)
        critic = CriticReport(overall_risk_score=50)

        default_summary = DecisionEngine(risk_penalty_weight=DEFAULT_RISK_PENALTY_WEIGHT).evaluate(
            profile, strategist, critic
        )
        strict_summary = DecisionEngine(risk_penalty_weight=0.40).evaluate(
            profile, strategist, critic
        )
        self.assertEqual(default_summary.risk_penalty, 7.5)
        self.assertEqual(strict_summary.risk_penalty, 20.0)
        self.assertLess(strict_summary.overall_score, default_summary.overall_score)

    def test_confidence_cumulative_consistency_clamped_and_independent(self) -> None:
        # High overall score + very low completeness + feasibility/risk clash triggers both penalties (-40 and -25)
        profile = _make_profile(completeness=20, facts=0, assumptions=5, missing=10)
        strategist = _make_strategist(feasibility=90)
        critic = CriticReport(overall_risk_score=80)
        conf_score, band, _ = DecisionEngine.calculate_confidence(profile, strategist, critic, overall_score=80)
        self.assertGreaterEqual(conf_score, 0)
        self.assertLessEqual(conf_score, 100)
        self.assertEqual(band, "Low")

    def test_compute_overall_risk_score_from_critic_findings(self) -> None:
        critic = CriticReport(
            overall_risk_score=0,
            strengths=["Good tests"],
            security_concerns=["No auth"],
            architectural_risks=["No persistence"],
        )
        # security (20, non-offsettable) + arch (14 - 4 = 10) = 30
        self.assertEqual(compute_overall_risk_score(critic), 30)

    def test_strengths_cannot_offset_critical_security_risks(self) -> None:
        critic = CriticReport(
            overall_risk_score=0,
            security_concerns=["Plaintext password storage and SQL injection"],
            strengths=["Clean code", "README", "Modular"],
        )
        score = compute_overall_risk_score(critic)
        self.assertGreaterEqual(score, 32)

    def test_severity_aware_and_deduplicated_risk_findings(self) -> None:
        crit = CriticReport(
            overall_risk_score=0,
            risk_findings=[
                RiskFinding(category="security", description="SQL injection", severity="critical", root_cause="sqli"),
                RiskFinding(category="architecture", description="Duplicate SQLi", severity="medium", root_cause="sqli"),
                RiskFinding(category="weakness", description="Minor naming", severity="low", root_cause="naming"),
            ],
            strengths=["Good README", "Unit tests"],
        )
        # sqli deduped to critical (32, non-offsettable) + naming (6 - 8 -> 0) = 32
        self.assertEqual(compute_overall_risk_score(crit), 32)

        # Clamping upper bound
        extreme = CriticReport(
            overall_risk_score=0,
            risk_findings=[
                RiskFinding(category="security", description=f"Issue {i}", severity="critical", root_cause=f"c{i}")
                for i in range(6)
            ],
        )
        self.assertEqual(compute_overall_risk_score(extreme), 100)

    def test_verdict_exact_boundaries_and_guardrails(self) -> None:
        dv = DecisionEngine.determine_verdict
        # overall_score 44 -> KILL, 45 -> PIVOT, 69 -> PIVOT, 70 -> BUILD
        self.assertEqual(dv(overall_score=44, technical_feasibility=70, practical_usefulness=70, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "KILL")
        self.assertEqual(dv(overall_score=45, technical_feasibility=70, practical_usefulness=70, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "PIVOT")
        self.assertEqual(dv(overall_score=69, technical_feasibility=70, practical_usefulness=70, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "PIVOT")
        self.assertEqual(dv(overall_score=70, technical_feasibility=70, practical_usefulness=70, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "BUILD")

        # feasibility 29 -> KILL, 30 -> PIVOT, 54 -> PIVOT, 55 -> BUILD
        self.assertEqual(dv(overall_score=75, technical_feasibility=29, practical_usefulness=70, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "KILL")
        self.assertEqual(dv(overall_score=75, technical_feasibility=30, practical_usefulness=70, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "PIVOT")
        self.assertEqual(dv(overall_score=75, technical_feasibility=54, practical_usefulness=70, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "PIVOT")
        self.assertEqual(dv(overall_score=75, technical_feasibility=55, practical_usefulness=70, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "BUILD")

        # usefulness 29 -> KILL, 30 -> PIVOT, 54 -> PIVOT, 55 -> BUILD
        self.assertEqual(dv(overall_score=75, technical_feasibility=70, practical_usefulness=29, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "KILL")
        self.assertEqual(dv(overall_score=75, technical_feasibility=70, practical_usefulness=30, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "PIVOT")
        self.assertEqual(dv(overall_score=75, technical_feasibility=70, practical_usefulness=54, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "PIVOT")
        self.assertEqual(dv(overall_score=75, technical_feasibility=70, practical_usefulness=55, innovation=60, overall_risk_score=20, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "BUILD")

        # risk 74 -> BUILD, 75 -> PIVOT (BUILD guardrail rejection), 84 -> PIVOT, 85 -> KILL
        self.assertEqual(dv(overall_score=80, technical_feasibility=80, practical_usefulness=80, innovation=70, overall_risk_score=74, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "BUILD")
        self.assertEqual(dv(overall_score=80, technical_feasibility=80, practical_usefulness=80, innovation=70, overall_risk_score=75, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "PIVOT")
        self.assertEqual(dv(overall_score=80, technical_feasibility=80, practical_usefulness=80, innovation=70, overall_risk_score=84, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "PIVOT")
        self.assertEqual(dv(overall_score=80, technical_feasibility=80, practical_usefulness=80, innovation=70, overall_risk_score=85, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=False), "KILL")

        # Simultaneous KILL conditions
        self.assertEqual(dv(overall_score=20, technical_feasibility=15, practical_usefulness=10, innovation=10, overall_risk_score=95, completeness_score=80, stated_facts_count=4, explicit_scope=True, is_commodity_clone=True), "KILL")

    def test_normalize_cost_criterion_when_raw_score_is_none(self) -> None:
        c = CriterionScore(name="Implementation Complexity", score=82, raw_score=None, is_cost_dimension=True, rationale="ok")
        updated, raw_cost, fav = normalize_cost_criterion(c)
        self.assertEqual(raw_cost, 18)
        self.assertEqual(fav, 82)
        self.assertEqual(updated.raw_score, 18)
        self.assertTrue(updated.is_cost_dimension)

    def test_insufficient_evidence_low_overall_gets_pivot_while_evidenced_gets_kill(self) -> None:
        dv = DecisionEngine.determine_verdict
        # Low overall_score (<45) with insufficient evidence -> PIVOT (not unjustified KILL)
        self.assertEqual(
            dv(
                overall_score=42,
                technical_feasibility=48,
                practical_usefulness=40,
                innovation=35,
                overall_risk_score=42,
                completeness_score=35,
                stated_facts_count=0,
                explicit_scope=False,
                is_commodity_clone=False,
            ),
            "PIVOT",
        )
        # Well-specified project with overall_score < 45 -> KILL
        self.assertEqual(
            dv(
                overall_score=42,
                technical_feasibility=48,
                practical_usefulness=40,
                innovation=35,
                overall_risk_score=42,
                completeness_score=75,
                stated_facts_count=4,
                explicit_scope=True,
                is_commodity_clone=False,
            ),
            "KILL",
        )
        # Genuinely critical risk (>= 85) -> KILL even if completeness is low
        self.assertEqual(
            dv(
                overall_score=65,
                technical_feasibility=70,
                practical_usefulness=70,
                innovation=60,
                overall_risk_score=85,
                completeness_score=30,
                stated_facts_count=1,
                explicit_scope=False,
                is_commodity_clone=False,
            ),
            "KILL",
        )


if __name__ == "__main__":
    unittest.main()
