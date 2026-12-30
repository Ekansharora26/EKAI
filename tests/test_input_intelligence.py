import unittest
from unittest.mock import MagicMock

from ekai_core.llm.base import LLMRateLimitError, LLMResponseError
from ekai_core.modules.input_intelligence import analyze_input, is_claim_grounded_in_source
from ekai_core.schemas import ModuleExecutionResult, ProjectProfile


class TestInputIntelligenceV2(unittest.TestCase):
    def test_generic_execution_wrapper_validates_with_pydantic_v2(self) -> None:
        profile = ProjectProfile(
            raw_input="Build a CLI CVE scanner for Dockerfiles",
            category="Cybersecurity",
            summary="CLI scanner for Dockerfiles",
            completeness_score=55,
        )
        wrapped = ModuleExecutionResult[ProjectProfile](
            module_name="input_intelligence",
            result=profile,
            used_fallback=False,
            retry_count=0,
        )
        dumped = wrapped.model_dump()
        restored = ModuleExecutionResult[ProjectProfile].model_validate(dumped)
        self.assertEqual(restored.module_name, "input_intelligence")
        self.assertEqual(restored.result.category, "Cybersecurity")
        self.assertFalse(restored.used_fallback)

    def test_concise_meaningful_input_stays_coherent_with_warning(self) -> None:
        raw = "Build a CLI CVE scanner for Dockerfiles"
        llm_profile = ProjectProfile(
            raw_input=raw,
            mode="idea",
            category="Cybersecurity",
            summary="CLI tool scanning Dockerfiles for CVEs.",
            technologies=["Docker"],
            stated_facts=["CLI CVE scanner for Dockerfiles"],
            missing_information=["Target programming language", "CI integration"],
            completeness_score=80,
            is_coherent=True,
            explicit_scope=True,
        )
        provider = MagicMock()
        provider.generate_structured.return_value = llm_profile

        exec_res = analyze_input(raw, mode="idea", provider=provider)
        self.assertFalse(exec_res.used_fallback)
        self.assertTrue(exec_res.result.is_coherent)
        self.assertLessEqual(exec_res.result.completeness_score, 60)
        self.assertFalse(exec_res.result.explicit_scope)
        self.assertTrue(any("Concise input" in w for w in exec_res.warnings))

    def test_keyword_salad_clamped_even_if_llm_returns_high_completeness(self) -> None:
        salad = "python docker developers modular unit tests readme architecture fast 100 ms"
        inflated = ProjectProfile(
            raw_input=salad,
            mode="idea",
            category="DevOps / Cloud",
            summary="Modular Python Docker app with tests.",
            stated_facts=["Uses Python and Docker", "Has unit tests and README"],
            completeness_score=92,
            is_coherent=True,
            explicit_scope=True,
        )
        provider = MagicMock()
        provider.generate_structured.return_value = inflated

        exec_res = analyze_input(salad, mode="idea", provider=provider)
        self.assertFalse(exec_res.used_fallback)
        self.assertFalse(exec_res.result.is_coherent)
        self.assertFalse(exec_res.result.explicit_scope)
        self.assertLessEqual(exec_res.result.completeness_score, 35)
        self.assertEqual(exec_res.result.stated_facts, [])
        self.assertTrue(any("keyword list" in w.lower() or "coherent" in w.lower() for w in exec_res.warnings))

    def test_fabricated_facts_and_token_overlap_rejected_to_assumptions(self) -> None:
        raw = "Build a Python FastAPI service for teams to schedule reminders with PostgreSQL."
        # Fabricated metric (99.99%), unrelated claim sharing tokens, polarity flip, and valid claim
        self.assertFalse(is_claim_grounded_in_source("Handles 99.99% uptime for teams", raw))
        self.assertFalse(is_claim_grounded_in_source("Python FastAPI microservice deployed on AWS EKS", raw))
        self.assertFalse(
            is_claim_grounded_in_source(
                "Includes user authentication",
                "Build a Python app with no user authentication.",
            )
        )
        self.assertTrue(is_claim_grounded_in_source("Python FastAPI service", raw))

        llm_profile = ProjectProfile(
            raw_input=raw,
            category="Web Development",
            summary="Reminder scheduling API.",
            stated_facts=[
                "Python FastAPI service",
                "Guarantees 99.99% uptime with multi-region failover",
            ],
            contradictions=["No SLA specified yet."],
            missing_information=["Authentication mechanism"],
            completeness_score=65,
        )
        provider = MagicMock()
        provider.generate_structured.return_value = llm_profile

        exec_res = analyze_input(raw, provider=provider)
        self.assertEqual(exec_res.result.stated_facts, ["Python FastAPI service"])
        self.assertTrue(
            any("99.99%" in a for a in exec_res.result.inferred_assumptions)
        )
        self.assertEqual(exec_res.result.contradictions, ["No SLA specified yet."])
        self.assertEqual(exec_res.result.missing_information, ["Authentication mechanism"])

    def test_retry_once_on_malformed_response_then_succeed(self) -> None:
        raw = "Build a Python FastAPI service for developers to audit Dockerfiles."
        good_profile = ProjectProfile(
            raw_input=raw,
            category="Cybersecurity",
            summary="Dockerfile audit API.",
            stated_facts=["Python FastAPI service"],
            completeness_score=60,
        )
        provider = MagicMock()
        provider.generate_structured.side_effect = [
            LLMResponseError("Malformed JSON", status="INVALID_JSON"),
            good_profile,
        ]

        exec_res = analyze_input(raw, provider=provider)
        self.assertFalse(exec_res.used_fallback)
        self.assertEqual(exec_res.retry_count, 1)
        self.assertEqual(provider.generate_structured.call_count, 2)

    def test_zero_retry_fallback_on_rate_limit(self) -> None:
        raw = "Build a Python FastAPI service for developers to audit Dockerfiles."
        provider = MagicMock()
        provider.generate_structured.side_effect = LLMRateLimitError("Quota exceeded", code=429)

        exec_res = analyze_input(raw, provider=provider)
        self.assertTrue(exec_res.used_fallback)
        self.assertEqual(exec_res.module_name, "input_intelligence")
        self.assertEqual(exec_res.error_type, "LLMRateLimitError")
        self.assertEqual(exec_res.retry_count, 0)
        self.assertEqual(provider.generate_structured.call_count, 1)

    def test_empty_input_returns_safe_fallback_without_calling_provider(self) -> None:
        provider = MagicMock()
        exec_res = analyze_input("   ", provider=provider)
        self.assertTrue(exec_res.used_fallback)
        self.assertEqual(exec_res.result.completeness_score, 0)
        provider.generate_structured.assert_not_called()

    def test_int001_int002_morphological_grounding_and_adversarial_rejection(self) -> None:
        raw = (
            "Build a Python CLI that scans containers in CI/CD pipelines "
            "for security teams with no database."
        )
        # Morphological/plural variations of grounded phrases should pass
        self.assertTrue(is_claim_grounded_in_source("Scanning containers in CI/CD pipeline", raw))
        self.assertTrue(is_claim_grounded_in_source("CLI scans container for security team", raw))
        self.assertTrue(is_claim_grounded_in_source("Built for security teams in pipelines", raw))

        # Adversarial unsupported additions, fabricated metrics, and polarity flips must fail
        self.assertFalse(is_claim_grounded_in_source("Scanning containers in 50ms latency", raw))
        self.assertFalse(
            is_claim_grounded_in_source("Scanning containers with guaranteed zero false positives", raw)
        )
        self.assertFalse(is_claim_grounded_in_source("Stores scan results in database", raw))

    def test_stem_token_preserves_protected_technical_identifiers(self) -> None:
        from ekai_core.modules.input_intelligence import _stem_token

        protected = ("https", "saas", "paas", "iaas", "ddos", "cors", "tls", "grpc", "aws", "k8s")
        for tok in protected:
            self.assertEqual(_stem_token(tok), tok)
            self.assertEqual(_stem_token(tok.upper()), tok)

        # HTTPS and HTTP must remain distinguishable in both directions
        self.assertNotEqual(_stem_token("https"), _stem_token("http"))
        self.assertFalse(is_claim_grounded_in_source("HTTP", "Uses HTTPS only"))
        self.assertFalse(is_claim_grounded_in_source("HTTPS", "Uses HTTP only"))

        # SaaS, PaaS, and IaaS remain distinguishable
        self.assertEqual(len({_stem_token("saas"), _stem_token("paas"), _stem_token("iaas")}), 3)
        self.assertFalse(is_claim_grounded_in_source("PaaS", "Multi-tenant SaaS platform"))
        self.assertFalse(is_claim_grounded_in_source("IaaS", "Multi-tenant SaaS platform"))

        # DDOS does not collapse to DDO
        self.assertEqual(_stem_token("DDOS"), "ddos")
        self.assertNotEqual(_stem_token("DDOS"), "ddo")

        # Technical symbols and legitimate inflections remain preserved
        self.assertEqual(_stem_token("C++"), "c++")
        self.assertEqual(_stem_token("CI/CD"), "ci/cd")
        self.assertEqual(_stem_token("scans"), "scan")
        self.assertEqual(_stem_token("scanning"), "scan")
        self.assertEqual(_stem_token("containers"), "container")

    def test_sentence_boundary_punctuation_and_internal_dots(self) -> None:
        # Confirmed sentence-ending period regressions
        self.assertTrue(is_claim_grounded_in_source("Uses HTTPS.", "Service uses HTTPS, TLS, and CORS!"))
        self.assertTrue(is_claim_grounded_in_source("C++ engine", "Built with C++ engine."))

        # Punctuation marks: commas, semicolons, colons, exclamation, question marks
        self.assertTrue(is_claim_grounded_in_source("TLS, CORS", "Supports: TLS; CORS!"))
        self.assertTrue(is_claim_grounded_in_source("Supports TLS", "Supports: TLS; CORS!"))
        self.assertTrue(is_claim_grounded_in_source("Supports CI/CD", "Supports CI/CD? Yes, automated."))

        # Internal technical periods and decimal notation remain distinguishable
        self.assertFalse(is_claim_grounded_in_source("nodejs", "Built with node.js runtime."))
        self.assertTrue(is_claim_grounded_in_source("node.js", "Built with node.js runtime."))
        self.assertFalse(is_claim_grounded_in_source("Python 3.1", "Requires Python 3.12."))
        self.assertTrue(is_claim_grounded_in_source("Python 3.12", "Requires Python 3.12."))

        # Token-boundary protections remain intact
        self.assertFalse(is_claim_grounded_in_source("HTTP", "Uses HTTPS only."))
        self.assertFalse(is_claim_grounded_in_source("HTTPS", "Uses HTTP only."))
        self.assertFalse(is_claim_grounded_in_source("PaaS", "Multi-tenant SaaS platform."))
        self.assertFalse(is_claim_grounded_in_source("IaaS", "Multi-tenant SaaS platform."))

    def test_phase_33d_structured_extraction_prompt_and_dedup(self) -> None:
        raw_complete = (
            "Build a 100% offline air-gapped CLI scanner that calls a live cloud LLM API "
            "for DevOps teams to detect Dockerfile CVEs and output SARIF reports."
        )
        llm_profile = ProjectProfile(
            raw_input=raw_complete,
            mode="idea",
            category="Cybersecurity",
            summary="Air-gapped Dockerfile scanner.",
            problem_statement="Detect Dockerfile CVEs before deployment.",
            proposed_solution="CLI scanner outputting SARIF reports.",
            core_features=["Dockerfile CVE detection", "SARIF output", "sarif output"],
            technologies=["Docker", "SARIF"],
            target_users=["DevOps teams"],
            stated_facts=["CLI scanner", "output SARIF reports"],
            ambiguities=["Update cadence unspecified", "  update cadence unspecified  "],
            contradictions=[
                "Offline air-gapped requirement conflicts with calling a live cloud LLM API.",
                "offline air-gapped requirement conflicts with calling a live cloud llm api.",
            ],
            completeness_score=75,
            explicit_scope=True,
            is_coherent=True,
        )
        provider = MagicMock()
        provider.generate_structured.return_value = llm_profile

        res = analyze_input(raw_complete, mode="idea", provider=provider)
        sent_prompt = provider.generate_structured.call_args.args[0]
        for field in (
            "problem_statement",
            "proposed_solution",
            "core_features",
            "ambiguities",
            "contradictions",
        ):
            self.assertIn(field, sent_prompt)
        self.assertIn("Do NOT list merely missing information as a contradiction", sent_prompt)

        # Deduplication preserves order and strips whitespace
        self.assertEqual(res.result.core_features, ["Dockerfile CVE detection", "SARIF output"])
        self.assertEqual(res.result.ambiguities, ["Update cadence unspecified"])
        self.assertEqual(len(res.result.contradictions), 1)
        self.assertEqual(res.result.problem_statement, "Detect Dockerfile CVEs before deployment.")
        self.assertEqual(res.result.proposed_solution, "CLI scanner outputting SARIF reports.")
        self.assertTrue(any("contradiction" in w.lower() for w in res.warnings))

        # Incomplete/ambiguous input without contradictions keeps contradictions empty
        incomplete_res = analyze_input("Smart platform for productivity using modern cloud technologies.")
        self.assertEqual(incomplete_res.result.contradictions, [])

        # Contradictory offline fallback input populates contradictions deterministically
        contra_res = analyze_input(raw_complete)
        self.assertTrue(any("offline" in c.lower() and "cloud" in c.lower() for c in contra_res.result.contradictions))


if __name__ == "__main__":
    unittest.main()
