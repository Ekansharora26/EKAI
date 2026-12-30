import unittest

from ekai_core.modules.decision_intelligence import (
    classify_maturity_stage,
    classify_verdict_rule,
    classify_viability_quadrant,
)
from ekai_core.modules.fallback_baseline import (
    critique_project_baseline,
    evaluate_idea_baseline,
)
from ekai_core.schemas import (
    CriterionScore,
    CriticReport,
    DecisionSummary,
    ProjectProfile,
    StrategistReport,
)


class TestDecisionIntelligence(unittest.TestCase):
    def test_all_verdict_branches_and_rule_identifiers(self) -> None:
        base = dict(
            overall_score=65,
            technical_feasibility=65,
            practical_usefulness=65,
            innovation=60,
            overall_risk_score=20,
            completeness_score=70,
            stated_facts_count=4,
            explicit_scope=True,
            is_commodity_clone=False,
        )
        # KILL branches
        self.assertEqual(
            classify_verdict_rule(**{**base, "verdict": "KILL", "overall_risk_score": 85}),
            "kill_critical_risk",
        )
        self.assertEqual(
            classify_verdict_rule(**{**base, "verdict": "KILL", "technical_feasibility": 25}),
            "kill_low_feasibility",
        )
        self.assertEqual(
            classify_verdict_rule(**{**base, "verdict": "KILL", "practical_usefulness": 25}),
            "kill_low_usefulness",
        )
        self.assertEqual(
            classify_verdict_rule(**{**base, "verdict": "KILL", "overall_score": 40}),
            "kill_evidenced_low_score",
        )
        self.assertEqual(
            classify_verdict_rule(
                **{
                    **base,
                    "verdict": "KILL",
                    "overall_score": 50,
                    "innovation": 20,
                    "practical_usefulness": 35,
                    "is_commodity_clone": True,
                }
            ),
            "kill_commodity_clone",
        )
        # BUILD branches
        self.assertEqual(
            classify_verdict_rule(**{**base, "verdict": "BUILD", "overall_score": 72}),
            "build_narrow_margin",
        )
        self.assertEqual(
            classify_verdict_rule(**{**base, "verdict": "BUILD", "overall_score": 82}),
            "build_all_criteria_met",
        )
        # PIVOT branches
        self.assertEqual(
            classify_verdict_rule(
                **{**base, "verdict": "PIVOT", "completeness_score": 30, "stated_facts_count": 0, "explicit_scope": False}
            ),
            "pivot_insufficient_evidence",
        )
        self.assertEqual(
            classify_verdict_rule(**{**base, "verdict": "PIVOT", "overall_score": 69}),
            "pivot_near_build_threshold",
        )
        self.assertEqual(
            classify_verdict_rule(**{**base, "verdict": "PIVOT", "overall_risk_score": 78}),
            "pivot_high_risk",
        )
        self.assertEqual(
            classify_verdict_rule(**{**base, "verdict": "PIVOT", "overall_score": 60}),
            "pivot_below_build_criteria",
        )

    def test_all_four_viability_quadrants(self) -> None:
        self.assertEqual(classify_viability_quadrant(70, 70), "viable_and_feasible")
        self.assertEqual(classify_viability_quadrant(70, 40), "feasible_low_viability")
        self.assertEqual(classify_viability_quadrant(40, 70), "valuable_unproven")
        self.assertEqual(classify_viability_quadrant(40, 40), "weak_both")

    def test_maturity_stage_classification(self) -> None:
        base = ProjectProfile(
            raw_input="Test project",
            mode="idea",
            category="Web Development",
            summary="Test",
            completeness_score=20,
            is_coherent=False,
        )
        self.assertEqual(classify_maturity_stage(base), "underspecified")
        self.assertEqual(
            classify_maturity_stage(base.model_copy(update={"is_coherent": True, "completeness_score": 45})),
            "concept",
        )
        self.assertEqual(
            classify_maturity_stage(
                base.model_copy(update={"is_coherent": True, "explicit_scope": True, "completeness_score": 75})
            ),
            "scoped_idea",
        )
        self.assertEqual(
            classify_maturity_stage(
                base.model_copy(update={"mode": "project", "is_coherent": True, "completeness_score": 60})
            ),
            "prototype_or_project",
        )

    def test_bm04_exact_flip_condition_and_bm25_critical_blockers(self) -> None:
        bm04 = evaluate_idea_baseline(
            "Offline-first Flutter expense tracker mobile app using encrypted SQLite storage "
            "and CSV export for solo travelers, with unit tests and clear schema migration docs."
        )
        self.assertEqual(bm04.decision.verdict, "PIVOT")
        self.assertEqual(bm04.decision.overall_score, 69)
        r04 = bm04.decision.decision_rationale
        self.assertIsNotNone(r04)
        self.assertEqual(r04.verdict_rule, "pivot_near_build_threshold")
        self.assertTrue(
            any("+1" in c and "69 to >= 70" in c for c in r04.conditions_to_change_verdict)
        )

        bm25 = critique_project_baseline(
            "A multi-tenant SaaS password manager storing plaintext credentials in the database "
            "with raw SQL string concatenation, SQL injection exposure, and no authentication, "
            "despite a clean modular README."
        )
        self.assertEqual(bm25.decision.verdict, "KILL")
        r25 = bm25.decision.decision_rationale
        self.assertIsNotNone(r25)
        self.assertEqual(r25.verdict_rule, "kill_critical_risk")
        self.assertGreaterEqual(len(r25.critical_blockers), 3)
        self.assertTrue(any("sql injection" in b.lower() for b in r25.critical_blockers))
        self.assertTrue(any("plaintext" in b.lower() for b in r25.critical_blockers))
        self.assertTrue(any("authentication" in b.lower() for b in r25.critical_blockers))

    def test_narrow_margin_build_and_contradiction_uncertainties(self) -> None:
        bm20 = evaluate_idea_baseline(
            "An AI chatbot for hospital nursing teams integrating HL7 FHIR lookup, RBAC authentication, "
            "encrypted audit logging, citation verification, and evaluation metrics with unit tests."
        )
        self.assertEqual(bm20.decision.verdict, "BUILD")
        self.assertEqual(bm20.decision.overall_score, 70)
        r20 = bm20.decision.decision_rationale
        self.assertIsNotNone(r20)
        self.assertEqual(r20.verdict_rule, "build_narrow_margin")
        self.assertTrue(any("phased mvp" in a.lower() for a in r20.strategic_alternatives))
        self.assertTrue(any("margin=0" in c for c in r20.conditions_to_change_verdict))

        bm14 = evaluate_idea_baseline(
            "A 100% offline air-gapped desktop app for security teams that calls a live cloud LLM API "
            "for every user query with zero network access."
        )
        r14 = bm14.decision.decision_rationale
        self.assertIsNotNone(r14)
        self.assertTrue(any("contradiction" in u.lower() for u in r14.key_uncertainties))
        self.assertTrue(any("offline" in o.lower() for o in r14.opposing_evidence))

    def test_historical_decision_summary_without_rationale_remains_valid(self) -> None:
        legacy = DecisionSummary(
            overall_score=75,
            rating_band="Adequate",
            verdict="BUILD",
            confidence="High",
            confidence_score=85,
            calculation_explanation="Historical evaluation trace.",
        )
        self.assertIsNone(legacy.decision_rationale)

    def test_phase_34d_strategic_alternatives_for_build_pivot_kill(self) -> None:
        # BUILD: phased vs full implementation (BM-01 strong BUILD prefers full; BM-20 narrow prefers phased)
        bm01 = evaluate_idea_baseline(
            "Python CLI Dockerfile CVE and secret scanner outputting SARIF reports in CI/CD pipelines "
            "for DevOps and security teams, with unit tests, modular architecture, and README."
        )
        r01 = bm01.decision.decision_rationale
        self.assertIsNotNone(r01)
        types_01 = {a.strategy_type for a in r01.structured_alternatives}
        self.assertTrue({"phased_implementation", "full_implementation"}.issubset(types_01))
        self.assertTrue(any(a.recommended and a.strategy_type == "full_implementation" for a in r01.structured_alternatives))

        bm20 = evaluate_idea_baseline(
            "An AI chatbot for hospital nursing teams integrating HL7 FHIR lookup, RBAC authentication, "
            "encrypted audit logging, citation verification, and evaluation metrics with unit tests."
        )
        r20 = bm20.decision.decision_rationale
        self.assertTrue(any(a.recommended and a.strategy_type == "phased_implementation" for a in r20.structured_alternatives))

        # PIVOT with sufficient evidence: scope reduction vs technical redesign
        bm04 = evaluate_idea_baseline(
            "Offline-first Flutter expense tracker mobile app using encrypted SQLite storage "
            "and CSV export for solo travelers, with unit tests and clear schema migration docs."
        )
        types_04 = {a.strategy_type for a in bm04.decision.decision_rationale.structured_alternatives}
        self.assertTrue({"scope_reduction", "technical_redesign"}.issubset(types_04))

        # PIVOT with insufficient evidence: discovery_first recommended
        bm09 = evaluate_idea_baseline("Smart platform for productivity using modern cloud technologies.")
        alts_09 = bm09.decision.decision_rationale.structured_alternatives
        self.assertTrue(any(a.recommended and a.strategy_type == "discovery_first" for a in alts_09))

        # KILL: stop/replace recommended, redesign only for reconsideration (never BUILD recommended)
        bm25 = critique_project_baseline(
            "A multi-tenant SaaS password manager storing plaintext credentials in the database "
            "with raw SQL string concatenation, SQL injection exposure, and no authentication, "
            "despite a clean modular README."
        )
        alts_25 = bm25.decision.decision_rationale.structured_alternatives
        self.assertTrue(any(a.recommended and a.strategy_type == "abandon_or_replace" for a in alts_25))
        self.assertFalse(
            any(a.strategy_type in {"full_implementation", "phased_implementation"} for a in alts_25)
        )

    def test_phase_34e_consistency_checks_and_fail_safe(self) -> None:
        from unittest.mock import patch

        from ekai_core.modules.decision_intelligence import validate_decision_consistency
        from ekai_core.schemas import DecisionRationale, StrategicAlternative

        # Valid BUILD, PIVOT, KILL evaluations must report is_consistent=True and no critical findings
        for res in (
            evaluate_idea_baseline(
                "Python CLI Dockerfile CVE and secret scanner outputting SARIF reports in CI/CD pipelines "
                "for DevOps and security teams, with unit tests, modular architecture, and README."
            ),
            evaluate_idea_baseline("Smart platform for productivity using modern cloud technologies."),
            critique_project_baseline(
                "A multi-tenant SaaS password manager storing plaintext credentials in the database "
                "with raw SQL string concatenation, SQL injection exposure, and no authentication, "
                "despite a clean modular README."
            ),
        ):
            self.assertTrue(res.decision.decision_rationale.is_consistent)
            self.assertFalse(
                any(f.severity == "critical" for f in res.decision.decision_rationale.consistency_findings)
            )

        profile = ProjectProfile(
            raw_input="Test app",
            mode="idea",
            category="Web Development",
            summary="Test app",
            contradictions=["Offline requirement vs live cloud API."],
            completeness_score=75,
            stated_facts=["f1", "f2", "f3"],
            explicit_scope=True,
        )

        # Synthetic inconsistent rationale triggering multiple rules at once
        bad_rationale = DecisionRationale(
            verdict_rule="kill_critical_risk",  # mismatch with BUILD
            maturity_stage="scoped_idea",
            viability_quadrant="weak_both",  # disagrees with feas=70, useful=70
            supporting_evidence=["Contains critical vulnerability SQL injection"],
            opposing_evidence=[],
            critical_blockers=["[CRITICAL/security] SQL injection"],
            key_uncertainties=[],  # ignores profile.contradictions
            conditions_to_change_verdict=["To reach BUILD: raise score by +5"],
            trade_offs=[],
            strategic_alternatives=[],
            why_preferred_over_alternative="Synthetic mismatch.",
            structured_alternatives=[
                StrategicAlternative(
                    strategy_type="full_implementation",
                    title="Full",
                    expected_benefit="b",
                    technical_complexity="c",
                    resource_implications="r",
                    risk_exposure="x",
                    feasibility_viability_impact="i",
                    gained="g",
                    sacrificed="s",
                    recommended=False,
                )
            ],
        )
        codes = {
            f.code
            for f in validate_decision_consistency(
                profile=profile,
                verdict="BUILD",
                rationale=bad_rationale,
                overall_score=75,
                feas=70,
                useful=70,
                innov=60,
                risk=20,
                explicit_scope=True,
                is_commodity_clone=False,
            )
        }
        self.assertIn("verdict_rule_mismatch", codes)
        self.assertIn("build_with_critical_blocker", codes)
        self.assertIn("supporting_evidence_contradicts_verdict", codes)
        self.assertIn("invalid_or_unreachable_flip_condition", codes)
        self.assertIn("feasibility_viability_confusion", codes)
        self.assertIn("ignored_contradictions", codes)
        self.assertIn("trade_off_inconsistent_with_alternative", codes)

        # KILL without qualifying condition
        kill_codes = {
            f.code
            for f in validate_decision_consistency(
                profile=profile,
                verdict="KILL",
                rationale=bad_rationale.model_copy(
                    update={"verdict_rule": "kill_guardrail", "critical_blockers": []}
                ),
                overall_score=75,
                feas=70,
                useful=70,
                innov=60,
                risk=20,
                explicit_scope=True,
                is_commodity_clone=False,
            )
        }
        self.assertIn("kill_without_qualifying_condition", kill_codes)

        # Consistency validator crash must fail safely without crashing evaluation
        with patch(
            "ekai_core.modules.decision_intelligence.validate_decision_consistency",
            side_effect=RuntimeError("synthetic boom"),
        ):
            safe_res = evaluate_idea_baseline(
                "Python CLI Dockerfile CVE and secret scanner outputting SARIF reports in CI/CD pipelines "
                "for DevOps and security teams, with unit tests, modular architecture, and README."
            )
        self.assertEqual(safe_res.decision.verdict, "BUILD")
        self.assertTrue(
            any(f.code == "consistency_check_error" for f in safe_res.decision.decision_rationale.consistency_findings)
        )

    def _base_profile(self) -> ProjectProfile:
        return ProjectProfile(
            raw_input="Test web application with documented stack.",
            mode="idea",
            category="Web Development",
            summary="Test web app.",
            completeness_score=75,
            stated_facts=["f1", "f2", "f3"],
            explicit_scope=True,
        )

    def test_rule_recommendation_conflicts_with_risk(self) -> None:
        from ekai_core.modules.decision_intelligence import validate_decision_consistency
        from ekai_core.schemas import DecisionRationale, StrategicAlternative

        rationale = DecisionRationale(
            verdict_rule="kill_critical_risk",
            maturity_stage="scoped_idea",
            viability_quadrant="valuable_unproven",
            opposing_evidence=["Critical security exposure."],
            critical_blockers=["[CRITICAL/security] SQL injection"],
            conditions_to_change_verdict=["To reconsider as PIVOT: reduce overall_risk_score by -16 (from 100 to < 85)."],
            trade_offs=["Risk outweighs benefit."],
            why_preferred_over_alternative="Test.",
            structured_alternatives=[
                StrategicAlternative(
                    strategy_type="phased_implementation",
                    title="Phased MVP",
                    expected_benefit="b",
                    technical_complexity="c",
                    resource_implications="r",
                    risk_exposure="x",
                    feasibility_viability_impact="i",
                    gained="g",
                    sacrificed="s",
                    recommended=True,
                )
            ],
        )
        findings = validate_decision_consistency(
            profile=self._base_profile(),
            verdict="KILL",
            rationale=rationale,
            overall_score=40,
            feas=50,
            useful=70,
            innov=50,
            risk=100,
            explicit_scope=True,
            is_commodity_clone=False,
        )
        hits = [f for f in findings if f.code == "recommendation_conflicts_with_risk"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "critical")

    def test_rule_resolved_uncertainty_still_blocker_normalized(self) -> None:
        from ekai_core.modules.decision_intelligence import validate_decision_consistency
        from ekai_core.schemas import DecisionRationale

        # Prefixed blocker marked resolved in prose -> MUST flag warning
        resolved_rat = DecisionRationale(
            verdict_rule="kill_critical_risk",
            maturity_stage="scoped_idea",
            viability_quadrant="viable_and_feasible",
            supporting_evidence=["Team already resolved SQL injection in the repository."],
            opposing_evidence=["Risk remains elevated."],
            critical_blockers=["[CRITICAL/security] SQL injection"],
            conditions_to_change_verdict=["To reconsider as PIVOT: reduce overall_risk_score by -16 (from 100 to < 85)."],
            trade_offs=["Risk outweighs value."],
            why_preferred_over_alternative="Test.",
        )
        hits = [
            f
            for f in validate_decision_consistency(
                profile=self._base_profile(),
                verdict="KILL",
                rationale=resolved_rat,
                overall_score=45,
                feas=60,
                useful=60,
                innov=50,
                risk=100,
                explicit_scope=True,
                is_commodity_clone=False,
            )
            if f.code == "resolved_uncertainty_still_blocker"
        ]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "warning")

        # Unresolved blocker (no "resolved"/"fixed") or unrelated suffix -> MUST NOT flag
        unresolved_rat = resolved_rat.model_copy(
            update={"supporting_evidence": ["Uses Python and FastAPI.", "Team resolved SQL injection_tests earlier."]}
        )
        no_hits = [
            f
            for f in validate_decision_consistency(
                profile=self._base_profile(),
                verdict="KILL",
                rationale=unresolved_rat,
                overall_score=45,
                feas=60,
                useful=60,
                innov=50,
                risk=100,
                explicit_scope=True,
                is_commodity_clone=False,
            )
            if f.code == "resolved_uncertainty_still_blocker"
        ]
        self.assertEqual(no_hits, [])

    def test_rule_pivot_invalid_flip_condition_branch(self) -> None:
        from ekai_core.modules.decision_intelligence import validate_decision_consistency
        from ekai_core.schemas import DecisionRationale

        rationale = DecisionRationale(
            verdict_rule="pivot_below_build_criteria",
            maturity_stage="scoped_idea",
            viability_quadrant="viable_and_feasible",
            conditions_to_change_verdict=["Clarify target users before building."],
            trade_offs=["Moderate complexity."],
            why_preferred_over_alternative="Test.",
        )
        findings = validate_decision_consistency(
            profile=self._base_profile(),
            verdict="PIVOT",
            rationale=rationale,
            overall_score=62,
            feas=60,
            useful=60,
            innov=50,
            risk=20,
            explicit_scope=True,
            is_commodity_clone=False,
        )
        hits = [f for f in findings if f.code == "invalid_or_unreachable_flip_condition"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "warning")

    def test_rule_kill_supporting_evidence_contradiction_branch(self) -> None:
        from ekai_core.modules.decision_intelligence import validate_decision_consistency
        from ekai_core.schemas import DecisionRationale

        rationale = DecisionRationale(
            verdict_rule="kill_critical_risk",
            maturity_stage="scoped_idea",
            viability_quadrant="viable_and_feasible",
            supporting_evidence=["Strong documentation and tests."],
            opposing_evidence=[],
            critical_blockers=[],
            conditions_to_change_verdict=["To reconsider as PIVOT: reduce overall_risk_score by -6 (from 90 to < 85)."],
            trade_offs=["High risk."],
            why_preferred_over_alternative="Test.",
        )
        findings = validate_decision_consistency(
            profile=self._base_profile(),
            verdict="KILL",
            rationale=rationale,
            overall_score=50,
            feas=60,
            useful=60,
            innov=50,
            risk=90,
            explicit_scope=True,
            is_commodity_clone=False,
        )
        hits = [f for f in findings if f.code == "supporting_evidence_contradicts_verdict"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].severity, "warning")

    def test_resource_adjustment_alternative_when_raw_resource_high(self) -> None:
        from ekai_core.modules.decision_intelligence import build_strategic_alternatives

        alts = build_strategic_alternatives(
            profile=self._base_profile(),
            verdict="PIVOT",
            verdict_rule="pivot_below_build_criteria",
            overall_score=55,
            feas=60,
            useful=65,
            innov=50,
            risk=30,
            comp_raw=40,
            res_raw=75,
            blockers=[],
            is_commodity_clone=False,
        )
        res_alts = [a for a in alts if a.strategy_type == "resource_adjustment"]
        self.assertEqual(len(res_alts), 1)
        self.assertIn("75", res_alts[0].resource_implications)
        self.assertIn("raw_resources=75", res_alts[0].grounded_in)

    def test_consistency_validator_failure_in_critique_project_baseline(self) -> None:
        from unittest.mock import patch

        with patch(
            "ekai_core.modules.decision_intelligence.validate_decision_consistency",
            side_effect=RuntimeError("synthetic project critique boom"),
        ):
            res = critique_project_baseline(
                "A multi-tenant SaaS password manager storing plaintext credentials in the database "
                "with raw SQL string concatenation, SQL injection exposure, and no authentication, "
                "despite a clean modular README."
            )
        self.assertEqual(res.decision.verdict, "KILL")
        self.assertIsNotNone(res.decision.decision_rationale)
        err_findings = [
            f
            for f in res.decision.decision_rationale.consistency_findings
            if f.code == "consistency_check_error"
        ]
        self.assertEqual(len(err_findings), 1)
        self.assertEqual(err_findings[0].severity, "warning")

    def test_legacy_decision_rationale_without_new_optional_fields(self) -> None:
        from ekai_core.schemas import DecisionRationale

        legacy = DecisionRationale(
            verdict_rule="build_all_criteria_met",
            maturity_stage="scoped_idea",
            viability_quadrant="viable_and_feasible",
            why_preferred_over_alternative="All BUILD gates passed.",
        )
        self.assertEqual(legacy.structured_alternatives, [])
        self.assertEqual(legacy.consistency_findings, [])
        self.assertTrue(legacy.is_consistent)


if __name__ == "__main__":
    unittest.main()
