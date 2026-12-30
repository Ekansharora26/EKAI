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

    def test_int009_risk_aggregation_merges_structured_and_legacy_without_double_counting(self) -> None:
        # 1. Empty risk fields
        self.assertEqual(compute_overall_risk_score(CriticReport(overall_risk_score=0)), 0)

        # 2. Structured findings only (high security = 22)
        structured_only = CriticReport(
            overall_risk_score=0,
            risk_findings=[
                RiskFinding(
                    category="security",
                    description="Missing rate limiting on login",
                    severity="high",
                    root_cause="no_rate_limit",
                )
            ],
        )
        self.assertEqual(compute_overall_risk_score(structured_only), 22)

        # 3. Legacy findings only (security_concerns = 20)
        legacy_only = CriticReport(
            overall_risk_score=0,
            security_concerns=["Secrets logged to stdout"],
        )
        self.assertEqual(compute_overall_risk_score(legacy_only), 20)

        # 4. Both fields with DIFFERENT risks -> both preserved (22 + 20 = 42)
        distinct_both = CriticReport(
            overall_risk_score=0,
            risk_findings=[
                RiskFinding(
                    category="security",
                    description="Missing rate limiting on login",
                    severity="high",
                    root_cause="no_rate_limit",
                )
            ],
            security_concerns=["Secrets logged to stdout"],
        )
        self.assertEqual(compute_overall_risk_score(distinct_both), 42)

        # 5. Both fields with EQUIVALENT risks -> deduplicated, max weight kept (22)
        equiv_both = CriticReport(
            overall_risk_score=0,
            risk_findings=[
                RiskFinding(
                    category="security",
                    description="Missing rate limiting on login",
                    severity="high",
                    root_cause="no_rate_limit",
                )
            ],
            security_concerns=["Missing rate limiting on login"],
        )
        self.assertEqual(compute_overall_risk_score(equiv_both), 22)

        # 6. Critical security risk in legacy field while risk_findings has unrelated low item
        #    Must escalate to critical (32) and NEVER be offset by strengths.
        legacy_critical = CriticReport(
            overall_risk_score=0,
            risk_findings=[
                RiskFinding(
                    category="weakness",
                    description="Minor naming inconsistency",
                    severity="low",
                    root_cause="naming",
                )
            ],
            security_concerns=["SQL injection via raw string concatenation"],
            strengths=["Clean code", "README", "Unit tests"],
        )
        # naming (6 - 12 -> 0) + legacy critical SQLi (32, non-offsettable) = 32
        self.assertEqual(compute_overall_risk_score(legacy_critical), 32)

    def test_risk_aggregation_semantic_dedup_and_info_gap_regression(self) -> None:
        from ekai_core.modules.fallback_baseline import evaluate_idea_baseline

        # 1. BM-13 regression: duplicated information gaps must NOT inflate risk into KILL.
        bm13_text = "Mobile app for local farmers to sell produce directly to consumers."
        bm13_res1 = evaluate_idea_baseline(bm13_text)
        bm13_res2 = evaluate_idea_baseline(bm13_text)
        self.assertEqual(bm13_res1.decision.verdict, "PIVOT")
        self.assertLess(bm13_res1.critic.overall_risk_score, 85)
        self.assertEqual(bm13_res1.model_dump(), bm13_res2.model_dump())

        # 2. Explicit structured severity preserved when matched by equivalent legacy text.
        critic_preserves_sev = CriticReport(
            overall_risk_score=0,
            risk_findings=[
                RiskFinding(
                    category="weakness",
                    description="Automated testing or evaluation metrics are not specified.",
                    severity="low",
                    root_cause="no_tests",
                ),
                RiskFinding(
                    category="security",
                    description="Authentication, authorization, or input validation is not specified.",
                    severity="medium",
                    root_cause="missing_auth",
                ),
            ],
            technical_weaknesses=["Automated testing or evaluation metrics are not specified."],
            security_concerns=["Authentication, authorization, or input validation is not specified."],
            missing_requirements=["Testing, validation, or evaluation criteria."],
        )
        # no_tests stays 6 (low, NOT 10) + missing_auth stays 12 (medium, NOT 20)
        # missing_requirements matches no_tests via canonical equivalence -> consolidated!
        self.assertEqual(compute_overall_risk_score(critic_preserves_sev), 18)

        # 3. Multiple generic missing_requirements do NOT auto-become critical/high risk.
        many_missing = CriticReport(
            overall_risk_score=0,
            missing_requirements=[
                "Target user persona.",
                "Deployment target.",
                "Expected traffic volume.",
                "Logging format.",
                "SLI/SLO thresholds.",
                "Rollback procedure.",
            ],
            unrealistic_assumptions=[
                "Assumes zero downtime.",
                "Assumes instant adoption.",
                "Assumes unlimited budget.",
            ],
        )
        # missing_requirements capped at 12 + unrealistic_assumptions capped at 10 = 22
        self.assertEqual(compute_overall_risk_score(many_missing), 22)

        # 4. Distinct concrete engineering risks remain independently counted (no gap cap).
        distinct_concrete = CriticReport(
            overall_risk_score=0,
            security_concerns=["Missing CSRF protection on state-changing endpoint."],
            potential_failures=["Queue overflow drops jobs silently."],
            architectural_risks=["Tightly coupled monolith prevents independent scaling."],
            technical_weaknesses=["Hardcoded timeout values across HTTP clients."],
        )
        # CSRF triggers critical (32) + failure (14) + arch (14) + weakness (10) = 70
        self.assertEqual(compute_overall_risk_score(distinct_concrete), 70)

    def test_phase_33e_contradiction_aware_confidence(self) -> None:
        base_profile = ProjectProfile(
            raw_input="Well-specified backend service with tests and docs for engineering teams.",
            mode="idea",
            category="Web Development",
            summary="Backend service.",
            stated_facts=["Fact 1", "Fact 2", "Fact 3", "Fact 4"],
            inferred_assumptions=[],
            missing_information=[],
            contradictions=[],
            completeness_score=100,
            explicit_scope=True,
            is_coherent=True,
        )
        strat = StrategistReport(
            technical_feasibility=CriterionScore(name="Technical Feasibility", score=70, rationale="Solid."),
            innovation=CriterionScore(name="Innovation", score=70, rationale="Good."),
            implementation_complexity=CriterionScore(
                name="Implementation Complexity", score=70, raw_score=30, is_cost_dimension=True, rationale="Low."
            ),
            scalability=CriterionScore(name="Scalability", score=70, rationale="Good."),
            practical_usefulness=CriterionScore(name="Practical Usefulness", score=70, rationale="High."),
            resource_requirements=CriterionScore(
                name="Resource Requirements", score=70, raw_score=30, is_cost_dimension=True, rationale="Low."
            ),
        )
        critic = CriticReport(overall_risk_score=10)

        # 0 contradictions -> zero artificial penalty (c_cons=100 -> confidence=100)
        c0, _b0, t0 = DecisionEngine.calculate_confidence(base_profile, strat, critic, overall_score=68)
        self.assertEqual(c0, 100)
        self.assertIn("consistency(100)", t0)
        self.assertNotIn("contradictions=", t0)

        # 1 contradiction -> c_cons=80 -> confidence = 40+30+20+8 = 98
        p1 = base_profile.model_copy(update={"contradictions": ["Offline vs cloud API."]})
        c1, _b1, t1 = DecisionEngine.calculate_confidence(p1, strat, critic, overall_score=68)
        self.assertEqual(c1, 98)
        self.assertIn("consistency(80)", t1)
        self.assertIn("contradictions=1", t1)

        # 2 contradictions -> c_cons=60 -> confidence = 40+30+20+6 = 96
        p2 = base_profile.model_copy(
            update={"contradictions": ["Offline vs cloud API.", "HIPAA claim vs no encryption."]}
        )
        c2, _b2, t2 = DecisionEngine.calculate_confidence(p2, strat, critic, overall_score=68)
        self.assertEqual(c2, 96)
        self.assertIn("consistency(60)", t2)
        self.assertIn("contradictions=2", t2)

        # 4 contradictions -> capped at -60 inside c_cons -> c_cons=40 -> confidence = 94
        p4 = base_profile.model_copy(
            update={"contradictions": ["C1", "C2", "C3", "C4"]}
        )
        c4, _b4, t4 = DecisionEngine.calculate_confidence(p4, strat, critic, overall_score=68)
        self.assertEqual(c4, 94)
        self.assertIn("consistency(40)", t4)
        self.assertIn("contradictions=4", t4)

        # Combined severe inconsistency (feas>=80 & risk>=75 -> -40) + 4 contradictions (-60) -> c_cons=0 (clamped)
        high_feas = strat.model_copy(
            update={"technical_feasibility": CriterionScore(name="Technical Feasibility", score=85, rationale="High.")}
        )
        high_risk = CriticReport(overall_risk_score=80)
        cs, _bs, ts = DecisionEngine.calculate_confidence(p4, high_feas, high_risk, overall_score=68)
        self.assertEqual(cs, 90)
        self.assertIn("consistency(0)", ts)


if __name__ == "__main__":
    unittest.main()
