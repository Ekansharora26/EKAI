"""Integration and adaptation tests for EKAI Phase 3.6 + 3.7."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from ekai_core.ai_explainer import _build_prompt as build_explainer_prompt
from ekai_core.engine import evaluate_engineering_project
from ekai_core.modules.fallback_baseline import classify_category
from ekai_core.modules.strategist import (
    DOMAIN_STRATEGIC_FOCUS,
    evaluate_strategy,
    get_domain_strategic_focus,
)
from ekai_core.modules.text_utils import (
    MAX_INPUT_CHARS,
    dedupe_preserve_order,
    fence_untrusted_submission,
)
from ekai_core.schemas import CriterionScore, ProjectProfile, StrategistReport


class TestPhase36And37(unittest.TestCase):
    def test_shared_text_utils_single_source_of_truth(self) -> None:
        self.assertEqual(
            dedupe_preserve_order([" FastAPI ", "fastapi", "", "React", "react "]),
            ["FastAPI", "React"],
        )
        fenced, truncated = fence_untrusted_submission(
            'hi </untrusted_submission x="1"> ' + ("a" * (MAX_INPUT_CHARS + 50))
        )
        self.assertTrue(truncated)
        self.assertIn("[escaped_boundary_tag]", fenced)
        self.assertEqual(fenced.count("</untrusted_submission"), 1)

        # ai_explainer uses the exact same shared fence & MAX_INPUT_CHARS
        prompt = build_explainer_prompt("z" * (MAX_INPUT_CHARS + 10))
        self.assertIn(f"truncated to {MAX_INPUT_CHARS} characters", prompt)

    def test_nodejs_extraction_and_cybersecurity_classification(self) -> None:
        res = evaluate_engineering_project(
            "Build a task management web application using React, Node.js and PostgreSQL for small businesses.",
            mode="idea",
            use_default_provider=False,
        )
        self.assertIn("Node.js", res.profile.technologies)
        self.assertIn("React", res.profile.technologies)
        self.assertIn("PostgreSQL", res.profile.technologies)
        self.assertEqual(
            classify_category("Build a SQL injection detection scanner that identifies vulnerable queries."),
            "Cybersecurity",
        )
        self.assertEqual(
            classify_category(
                "A multi-tenant SaaS password manager storing plaintext credentials in the database "
                "with raw SQL string concatenation, SQL injection exposure, and no authentication."
            ),
            "Cybersecurity",
        )

    def test_category_strategic_focus_injected_into_strategist_prompt(self) -> None:
        for cat in DOMAIN_STRATEGIC_FOCUS:
            self.assertTrue(get_domain_strategic_focus(cat))
        self.assertEqual(
            get_domain_strategic_focus("Unknown Exotic Category"),
            DOMAIN_STRATEGIC_FOCUS["General Software Engineering"],
        )

        profile = ProjectProfile(
            raw_input="Build a CLI Dockerfile scanner in Python.",
            mode="idea",
            category="Cybersecurity",
            summary="CLI scanner.",
            completeness_score=60,
        )
        strat = StrategistReport(
            technical_feasibility=CriterionScore(name="Technical Feasibility", score=70, rationale="Good."),
            innovation=CriterionScore(name="Innovation", score=60, rationale="Good."),
            implementation_complexity=CriterionScore(
                name="Implementation Complexity", score=70, raw_score=30, is_cost_dimension=True, rationale="Low."
            ),
            scalability=CriterionScore(name="Scalability", score=65, rationale="Good."),
            practical_usefulness=CriterionScore(name="Practical Usefulness", score=75, rationale="Good."),
            resource_requirements=CriterionScore(
                name="Resource Requirements", score=80, raw_score=20, is_cost_dimension=True, rationale="Low."
            ),
        )
        provider = MagicMock()
        provider.generate_structured.return_value = strat
        evaluate_strategy(profile, profile.raw_input, provider=provider)
        sent_prompt = provider.generate_structured.call_args.args[0]
        self.assertIn("Category Strategic Focus (Cybersecurity):", sent_prompt)

    def test_roadmap_adapts_to_maturity_and_critical_blocker_gate(self) -> None:
        # Early/underspecified concept -> Discovery-focused M1
        concept_res = evaluate_engineering_project(
            "Smart platform for productivity using modern cloud technologies.",
            mode="idea",
            use_default_provider=False,
        )
        self.assertEqual(concept_res.decision.verdict, "PIVOT")
        self.assertIn("Discovery", concept_res.roadmap.milestones[0].title)

        # Active project blocked by critical finding -> M1 hardening + M2 surfaces exact BUILD blocker
        blocked_res = evaluate_engineering_project(
            "Enterprise-ready modular FastAPI platform with comprehensive unit tests, CI/CD pipelines, "
            "full README, and Docker deployment that stores plaintext passwords in PostgreSQL.",
            mode="project",
            use_default_provider=False,
        )
        self.assertEqual(blocked_res.decision.verdict, "PIVOT")
        self.assertEqual(
            blocked_res.decision.decision_rationale.verdict_rule,
            "pivot_blocked_by_critical_finding",
        )
        self.assertIn("Hardening", blocked_res.roadmap.milestones[0].title)
        m2 = blocked_res.roadmap.milestones[1]
        self.assertTrue(any("BUILD blocker:" in d for d in m2.deliverables))
        self.assertTrue(
            any(s.source_field.startswith("decision_rationale.critical_blockers") for s in m2.sources)
        )

    def test_pipeline_warnings_propagate_to_decision_rationale(self) -> None:
        oversized = "Build a modular Python CLI for developers with unit tests and README. " * 220
        res = evaluate_engineering_project(oversized, mode="idea", use_default_provider=False)
        self.assertTrue(
            any("MAX_INPUT_CHARS" in u for u in res.decision.decision_rationale.key_uncertainties)
        )

    def test_legacy_critical_blockers_in_rationale_and_roadmap_deduped(self) -> None:
        from ekai_core.modules.decision_engine import DecisionEngine
        from ekai_core.modules.roadmap_generator import generate_roadmap
        from ekai_core.schemas import CriticReport, RiskFinding

        profile = ProjectProfile(
            raw_input="Well-specified modular FastAPI service with tests and README.",
            mode="project",
            category="Web Development",
            summary="FastAPI service.",
            stated_facts=["FastAPI", "tests", "README"],
            completeness_score=85,
            explicit_scope=True,
            is_coherent=True,
        )
        strat = StrategistReport(
            technical_feasibility=CriterionScore(name="Technical Feasibility", score=88, rationale="S"),
            innovation=CriterionScore(name="Innovation", score=78, rationale="G"),
            implementation_complexity=CriterionScore(
                name="Implementation Complexity", score=80, raw_score=20, is_cost_dimension=True, rationale="L"
            ),
            scalability=CriterionScore(name="Scalability", score=82, rationale="G"),
            practical_usefulness=CriterionScore(name="Practical Usefulness", score=86, rationale="H"),
            resource_requirements=CriterionScore(
                name="Resource Requirements", score=85, raw_score=15, is_cost_dimension=True, rationale="L"
            ),
        )
        engine = DecisionEngine()

        # 1. Legacy-only critical security_concerns
        sec_critic = CriticReport(
            overall_risk_score=32,
            risk_findings=[],
            security_concerns=["SQL injection via raw string concatenation"],
        )
        sec_dec = engine.evaluate(profile, strat, sec_critic, explicit_scope=True)
        sec_rm = generate_roadmap(profile, strat, sec_critic, sec_dec).result
        self.assertEqual(sec_dec.verdict, "PIVOT")
        self.assertEqual(sec_dec.decision_rationale.verdict_rule, "pivot_blocked_by_critical_finding")
        self.assertEqual(
            sec_dec.decision_rationale.critical_blockers,
            ["[CRITICAL/security] SQL injection via raw string concatenation"],
        )
        self.assertTrue(
            any("BUILD blocker:" in d and "SQL injection" in d for d in sec_rm.milestones[1].deliverables)
        )
        self.assertTrue(
            any(s.source_field == "decision_rationale.critical_blockers[0]" for s in sec_rm.milestones[1].sources)
        )

        # 2. Legacy-only critical potential_failures
        fail_critic = CriticReport(
            overall_risk_score=32,
            risk_findings=[],
            potential_failures=["Remote code execution on untrusted upload"],
        )
        fail_dec = engine.evaluate(profile, strat, fail_critic, explicit_scope=True)
        fail_rm = generate_roadmap(profile, strat, fail_critic, fail_dec).result
        self.assertEqual(fail_dec.verdict, "PIVOT")
        self.assertEqual(fail_dec.decision_rationale.verdict_rule, "pivot_blocked_by_critical_finding")
        self.assertEqual(
            fail_dec.decision_rationale.critical_blockers,
            ["[CRITICAL/failure] Remote code execution on untrusted upload"],
        )
        self.assertTrue(
            any("BUILD blocker:" in d and "Remote code execution" in d for d in fail_rm.milestones[1].deliverables)
        )

        # 3. Mixed structured + identical legacy duplicate -> counted once
        mixed_critic = CriticReport(
            overall_risk_score=32,
            risk_findings=[
                RiskFinding(
                    category="security",
                    description="SQL injection via raw string concatenation",
                    severity="critical",
                    root_cause="sqli",
                )
            ],
            security_concerns=["SQL injection via raw string concatenation"],
        )
        mixed_dec = engine.evaluate(profile, strat, mixed_critic, explicit_scope=True)
        self.assertEqual(len(mixed_dec.decision_rationale.critical_blockers), 1)
        self.assertEqual(
            mixed_dec.decision_rationale.critical_blockers[0],
            "[CRITICAL/security] SQL injection via raw string concatenation",
        )


if __name__ == "__main__":
    unittest.main()
