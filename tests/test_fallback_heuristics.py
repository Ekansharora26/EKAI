import unittest

from ekai_core.modules.fallback_baseline import (
    build_fallback_profile,
    classify_category,
    critique_project_baseline,
    evaluate_idea_baseline,
    has_negated_signal,
    has_positive_signal,
)


class TestFallbackHeuristics(unittest.TestCase):
    def test_word_boundary_prevents_email_ai_and_html_ml_false_positives(self) -> None:
        text = "An email formatter written in html, yaml, and toml for daily reports."
        self.assertFalse(has_positive_signal(text, r"\b(ai|artificial intelligence)\b"))
        self.assertFalse(has_positive_signal(text, r"\b(ml|machine learning)\b"))
        self.assertEqual(classify_category(text), "Web Development")

    def test_negation_window_blocks_false_positive_credits(self) -> None:
        text = "A service with no readme, not modular, and without unit tests."
        self.assertFalse(has_positive_signal(text, r"\b(readme|documentation)\b"))
        self.assertFalse(has_positive_signal(text, r"\bmodular\b"))
        self.assertFalse(has_positive_signal(text, r"\btests?\b"))
        self.assertTrue(has_negated_signal(text, r"\breadme\b"))

    def test_keyword_salad_is_rejected_from_explicit_scope_and_build(self) -> None:
        salad = "python docker developers modular unit tests readme architecture fast 100 ms"
        profile, explicit_scope = build_fallback_profile(salad, "idea")
        res = evaluate_idea_baseline(salad)
        self.assertFalse(explicit_scope)
        self.assertLessEqual(profile.completeness_score, 35)
        self.assertEqual(res.decision.verdict, "PIVOT")
        self.assertEqual(res.decision.confidence, "Low")

    def test_legitimate_concise_project_description_preserves_good_score(self) -> None:
        res = evaluate_idea_baseline(
            "A FastAPI backend service with PostgreSQL and Docker for SaaS teams to manage webhooks, "
            "with unit tests and modular architecture."
        )
        self.assertEqual(res.profile.category, "Web Development")
        self.assertEqual(res.decision.verdict, "BUILD")
        self.assertGreaterEqual(res.decision.overall_score, 70)

    def test_category_classification_scenarios(self) -> None:
        self.assertEqual(
            classify_category("A chatbot that monitors Kubernetes cluster memory"),
            "DevOps / Cloud",
        )
        self.assertEqual(
            classify_category("An HTML email parser in Python"),
            "Web Development",
        )
        self.assertEqual(
            classify_category("A generic Python application for organizing files"),
            "General Software Engineering",
        )
        self.assertEqual(
            classify_category("Train a PyTorch machine learning model for medical imaging"),
            "AI/ML",
        )
        self.assertEqual(
            classify_category("Build a FastAPI and React web dashboard for small businesses"),
            "Web Development",
        )
        self.assertEqual(
            classify_category("Build a lock-free memory allocator in Rust for systems programming"),
            "Systems Engineering",
        )

    def test_generic_chatbot_with_agent_does_not_get_build(self) -> None:
        res = evaluate_idea_baseline("Build an AI agent chatbot")
        self.assertNotEqual(res.decision.verdict, "BUILD")
        self.assertEqual(res.decision.verdict, "PIVOT")

    def test_well_specified_generic_wrapper_gets_kill(self) -> None:
        res = evaluate_idea_baseline(
            "A generic todo list chatbot wrapper around an LLM API in Python "
            "with no persistence, no authentication, and no target audience."
        )
        self.assertEqual(res.decision.verdict, "KILL")

    def test_non_ai_cybersecurity_project_achieves_strong_and_build(self) -> None:
        res = evaluate_idea_baseline(
            "CLI tool in Python that parses Dockerfiles and docker-compose in CI/CD pipelines "
            "for DevOps engineers and security teams to detect exposed secrets, root containers, "
            "and CVE violations, outputting SARIF reports with unit tests, modular architecture, and README."
        )
        self.assertEqual(res.profile.category, "Cybersecurity")
        self.assertEqual(res.decision.rating_band, "Strong")
        self.assertEqual(res.decision.verdict, "BUILD")
        self.assertGreaterEqual(res.decision.overall_score, 80)

    def test_empty_and_whitespace_inputs_handled_safely(self) -> None:
        for bad in ("", "   ", "\n\t"):
            res_idea = evaluate_idea_baseline(bad)
            res_crit = critique_project_baseline(bad)
            self.assertEqual(res_idea.decision.verdict, "PIVOT")
            self.assertEqual(res_idea.decision.confidence, "Low")
            self.assertEqual(res_crit.decision.verdict, "PIVOT")

    def test_repeatability(self) -> None:
        text = "FastAPI backend with PostgreSQL, unit tests, and Docker deployment for SaaS teams."
        r1 = critique_project_baseline(text)
        r2 = critique_project_baseline(text)
        self.assertEqual(r1.model_dump(), r2.model_dump())

    def test_phase_33a_prose_security_risks_and_non_offsettable_kill(self) -> None:
        # BM-16: zero-auth public admin panel, plaintext medical records, no encryption, HIPAA claim
        bm16 = evaluate_idea_baseline(
            "A zero-auth public admin panel storing plaintext medical records with no encryption, "
            "no audit logging, claiming full HIPAA compliance for healthcare teams."
        )
        bm16_roots = {f.root_cause for f in bm16.critic.risk_findings if f.severity == "critical"}
        self.assertTrue({"zero_auth", "unauthenticated_access", "plaintext_credentials", "no_encryption"}.issubset(bm16_roots))
        self.assertGreaterEqual(bm16.critic.overall_risk_score, 85)
        self.assertEqual(bm16.decision.verdict, "KILL")
        self.assertTrue(any("compliance" in c.lower() for c in bm16.profile.contradictions))

        # BM-25: plaintext credentials, raw SQL concatenation, SQL injection, no auth, despite README
        bm25 = critique_project_baseline(
            "A multi-tenant SaaS password manager storing plaintext credentials in the database "
            "with raw SQL string concatenation, SQL injection exposure, and no authentication, "
            "despite a clean modular README."
        )
        bm25_roots = {f.root_cause for f in bm25.critic.risk_findings if f.severity == "critical"}
        self.assertTrue({"plaintext_credentials", "sql_injection", "zero_auth"}.issubset(bm25_roots))
        self.assertGreaterEqual(bm25.critic.overall_risk_score, 85)
        self.assertEqual(bm25.decision.verdict, "KILL")

        # Hardcoded secrets and RCE detection
        rce_res = critique_project_baseline(
            "An admin service with hardcoded secrets and remote code execution risk."
        )
        rce_roots = {f.root_cause for f in rce_res.critic.risk_findings if f.severity == "critical"}
        self.assertTrue({"hardcoded_secrets", "rce"}.issubset(rce_roots))

    def test_phase_33a_defensive_tools_avoid_false_positives(self) -> None:
        # BM-01
        bm01 = evaluate_idea_baseline(
            "Python CLI Dockerfile CVE and secret scanner outputting SARIF reports in CI/CD pipelines "
            "for DevOps and security teams, with unit tests, modular architecture, and README."
        )
        self.assertFalse(any(f.severity == "critical" for f in bm01.critic.risk_findings))
        self.assertEqual(bm01.decision.verdict, "BUILD")

        # BM-27
        bm27 = evaluate_idea_baseline(
            "Open-source GitHub Actions CI scanner that parses PR diffs for leaked API secrets "
            "with redacted logging, allowlists, SARIF output, and unit tests for security teams."
        )
        self.assertFalse(any(f.severity == "critical" for f in bm27.critic.risk_findings))
        self.assertEqual(bm27.decision.verdict, "BUILD")

        # Explicit defensive SQLi / hardcoded secret / RCE scanner
        defensive = evaluate_idea_baseline(
            "Python CI linter that detects SQL injection, prevents hardcoded secrets, and blocks RCE "
            "patterns for backend engineers with unit tests and README."
        )
        self.assertFalse(any(f.severity == "critical" for f in defensive.critic.risk_findings))

        # Noun-before defensive framing ("scanner for ...") must not self-flag
        noun_before = evaluate_idea_baseline(
            "A scanner for SQL injection and hardcoded secrets."
        )
        self.assertFalse(any(f.severity == "critical" for f in noun_before.critic.risk_findings))

        # Actual plaintext credentials + SQL injection must still emit critical findings
        real_vuln = critique_project_baseline(
            "An internal web tool storing plaintext credentials with SQL injection."
        )
        real_roots = {f.root_cause for f in real_vuln.critic.risk_findings if f.severity == "critical"}
        self.assertTrue({"plaintext_credentials", "sql_injection"}.issubset(real_roots))

    def test_phase_33a_contradiction_detection(self) -> None:
        # BM-14: offline/air-gapped vs live cloud LLM API
        bm14 = evaluate_idea_baseline(
            "A 100% offline air-gapped desktop app for security teams that calls a live cloud LLM API "
            "for every user query with zero network access."
        )
        self.assertTrue(any("offline" in c.lower() and "cloud" in c.lower() for c in bm14.profile.contradictions))

        # BM-15: zero-budget/student/single laptop vs 70B model & GPU cluster
        bm15 = evaluate_idea_baseline(
            "A zero-budget student project training a 70B foundation model from scratch "
            "on a single laptop GPU cluster with no proprietary dataset."
        )
        self.assertTrue(any("zero-budget" in c.lower() or "infrastructure" in c.lower() for c in bm15.profile.contradictions))


if __name__ == "__main__":
    unittest.main()
