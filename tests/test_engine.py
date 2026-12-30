import threading
import time
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from ekai_core.engine import EKAIEngine, evaluate_engineering_project
from ekai_core.llm.base import LLMProvider, LLMRateLimitError, LLMResponseError
from ekai_core.schemas import (
    CriterionScore,
    CriticReport,
    ExecutionMetadata,
    ModuleExecutionMetadata,
    ProjectProfile,
    RiskFinding,
    StrategistReport,
)

RAW_SAMPLE = (
    "Build a CLI tool in Python that scans Dockerfiles in CI/CD pipelines for "
    "DevOps and security teams to detect root containers and exposed secrets, "
    "outputting SARIF reports with unit tests."
)


def _sample_profile() -> ProjectProfile:
    return ProjectProfile(
        raw_input=RAW_SAMPLE,
        mode="idea",
        category="Cybersecurity",
        summary="CLI Dockerfile CVE scanner.",
        proposed_solution="Scan Dockerfiles and emit SARIF.",
        core_features=["Dockerfile parsing", "SARIF output"],
        technologies=["Python", "Docker", "SARIF"],
        target_users=["DevOps teams", "Security teams"],
        stated_facts=["CLI tool in Python", "scans Dockerfiles in CI/CD pipelines"],
        missing_information=["Custom ignore rule syntax"],
        completeness_score=78,
        explicit_scope=True,
        is_coherent=True,
    )


def _sample_strategist() -> StrategistReport:
    return StrategistReport(
        technical_feasibility=CriterionScore(
            name="Technical Feasibility", score=86, rationale="Solid.", facts=["CLI tool in Python"]
        ),
        innovation=CriterionScore(name="Innovation", score=72, rationale="Focused."),
        implementation_complexity=CriterionScore(
            name="Implementation Complexity", score=80, raw_score=20, is_cost_dimension=True, rationale="Clean."
        ),
        scalability=CriterionScore(name="Scalability", score=82, rationale="Stateless."),
        practical_usefulness=CriterionScore(
            name="Practical Usefulness", score=88, rationale="Strong.", facts=["scans Dockerfiles in CI/CD pipelines"]
        ),
        resource_requirements=CriterionScore(
            name="Resource Requirements", score=92, raw_score=8, is_cost_dimension=True, rationale="Local."
        ),
        problem_solution_alignment="Strong alignment.",
        strategic_opportunities=["GitHub Action wrapper"],
    )


def _sample_critic() -> CriticReport:
    return CriticReport(
        overall_risk_score=22,
        risk_findings=[
            RiskFinding(
                category="security",
                description="Matched secrets may leak into stdout logs.",
                severity="high",
                root_cause="secret_log_leak",
            )
        ],
        security_concerns=["Matched secrets may leak into stdout logs."],
    )


class _StubProvider(LLMProvider):
    provider_name = "gemini"
    model_name = "gemini-3.5-flash-lite"
    timeout_seconds = 5.0

    def __init__(self, handler):
        self._handler = handler

    def generate_text(self, prompt: str, **kwargs) -> str:
        return "stub"

    def generate_structured(self, prompt: str, response_schema, **kwargs):
        return self._handler(prompt, response_schema)


class TestEKAIEngine(unittest.TestCase):
    def test_full_happy_path_execution_mode_and_metadata(self) -> None:
        def handler(_prompt, schema):
            if schema is ProjectProfile:
                return _sample_profile()
            if schema is StrategistReport:
                return _sample_strategist()
            if schema is CriticReport:
                return _sample_critic()
            raise AssertionError(f"Unexpected schema {schema}")

        engine = EKAIEngine(provider=_StubProvider(handler))
        result = engine.evaluate(RAW_SAMPLE, mode="idea")

        self.assertEqual(result.execution_mode, "gemini")
        self.assertIsNotNone(result.execution_metadata)
        self.assertTrue(result.execution_metadata.concurrent_execution)
        self.assertNotIn("execution_mode", ExecutionMetadata.model_fields)
        self.assertEqual(
            set(result.execution_metadata.modules.keys()),
            {"input_intelligence", "strategist", "critic", "roadmap_generator"},
        )
        for mod_meta in result.execution_metadata.modules.values():
            self.assertIsInstance(mod_meta, ModuleExecutionMetadata)
            self.assertFalse(mod_meta.used_fallback)
        self.assertIsNotNone(result.roadmap)
        self.assertEqual(result.roadmap.verdict, result.decision.verdict)

    def test_module_execution_metadata_validation(self) -> None:
        with self.assertRaises(ValidationError):
            ModuleExecutionMetadata(module_name="strategist", duration_ms=-1)
        with self.assertRaises(ValidationError):
            ModuleExecutionMetadata(module_name="strategist", retry_count=-1)
        with self.assertRaises(ValidationError):
            ModuleExecutionMetadata(module_name="strategist", unexpected="x")

    def test_concurrent_execution_and_no_cross_module_leakage(self) -> None:
        barrier = threading.Barrier(2, timeout=3.0)
        seen_prompts: dict[str, str] = {}
        lock = threading.Lock()

        def handler(prompt, schema):
            if schema is ProjectProfile:
                return _sample_profile()
            if schema is StrategistReport:
                with lock:
                    seen_prompts["strategist"] = prompt
                barrier.wait()
                return _sample_strategist()
            if schema is CriticReport:
                with lock:
                    seen_prompts["critic"] = prompt
                barrier.wait()
                return _sample_critic()
            raise AssertionError(schema)

        res = EKAIEngine(provider=_StubProvider(handler), concurrent=True).evaluate(RAW_SAMPLE)
        self.assertEqual(res.execution_mode, "gemini")
        self.assertIn("NOT received a CriticReport", seen_prompts["strategist"])
        self.assertIn("NOT received a StrategistReport", seen_prompts["critic"])

    def test_execution_mode_aggregation_partial_and_full_fallback(self) -> None:
        # 1/3 fails (Critic) -> partial_fallback; live Strategist preserved byte-for-byte
        live_strat = _sample_strategist()

        def critic_fails(_prompt, schema):
            if schema is ProjectProfile:
                return _sample_profile()
            if schema is StrategistReport:
                return live_strat
            if schema is CriticReport:
                raise LLMRateLimitError("429 Quota", code=429)
            raise AssertionError(schema)

        res_c = EKAIEngine(provider=_StubProvider(critic_fails)).evaluate(RAW_SAMPLE)
        self.assertEqual(res_c.execution_mode, "partial_fallback")
        self.assertFalse(res_c.execution_metadata.modules["input_intelligence"].used_fallback)
        self.assertFalse(res_c.execution_metadata.modules["strategist"].used_fallback)
        self.assertTrue(res_c.execution_metadata.modules["critic"].used_fallback)
        self.assertEqual(res_c.execution_metadata.modules["critic"].error_type, "LLMRateLimitError")
        self.assertEqual(res_c.strategist.problem_solution_alignment, "Strong alignment.")

        # 2/3 fail (Strategist + Critic) -> partial_fallback
        def both_fail(_prompt, schema):
            if schema is ProjectProfile:
                return _sample_profile()
            raise LLMRateLimitError("429 Quota", code=429)

        res_both = EKAIEngine(provider=_StubProvider(both_fail)).evaluate(RAW_SAMPLE)
        self.assertEqual(res_both.execution_mode, "partial_fallback")
        self.assertFalse(res_both.execution_metadata.modules["input_intelligence"].used_fallback)
        self.assertTrue(res_both.execution_metadata.modules["strategist"].used_fallback)
        self.assertTrue(res_both.execution_metadata.modules["critic"].used_fallback)

        # 3/3 fail (no provider) -> deterministic_fallback
        res_none = evaluate_engineering_project(RAW_SAMPLE, use_default_provider=False)
        self.assertEqual(res_none.execution_mode, "deterministic_fallback")
        self.assertEqual(res_none.provider_name, "deterministic")

    def test_timeout_preserves_sibling_and_discards_late_result(self) -> None:
        release_slow = threading.Event()
        live_strat = _sample_strategist()

        def critic_times_out(_prompt, schema):
            if schema is ProjectProfile:
                return _sample_profile()
            if schema is StrategistReport:
                return live_strat
            if schema is CriticReport:
                release_slow.wait(timeout=2.0)
                return _sample_critic()
            raise AssertionError(schema)

        start = time.perf_counter()
        res = EKAIEngine(
            provider=_StubProvider(critic_times_out),
            module_timeout_seconds=0.15,
            concurrent=True,
        ).evaluate(RAW_SAMPLE)
        elapsed = time.perf_counter() - start
        snapshot_critic = res.critic.model_dump()

        # Did not block waiting for the 2.0s worker
        self.assertLess(elapsed, 1.0)
        self.assertEqual(res.execution_mode, "partial_fallback")
        self.assertFalse(res.execution_metadata.modules["strategist"].used_fallback)
        self.assertTrue(res.execution_metadata.modules["critic"].used_fallback)
        self.assertTrue(res.execution_metadata.modules["critic"].timed_out)
        self.assertEqual(res.execution_metadata.modules["critic"].error_type, "TimeoutError")
        self.assertEqual(res.strategist.problem_solution_alignment, "Strong alignment.")

        # Release late worker and verify returned EvaluationResult is never mutated
        release_slow.set()
        time.sleep(0.05)
        self.assertEqual(res.critic.model_dump(), snapshot_critic)

    def test_strategist_timeout_preserves_live_critic(self) -> None:
        release_slow = threading.Event()
        live_critic = _sample_critic()

        def strategist_times_out(_prompt, schema):
            if schema is ProjectProfile:
                return _sample_profile()
            if schema is StrategistReport:
                release_slow.wait(timeout=2.0)
                return _sample_strategist()
            if schema is CriticReport:
                return live_critic
            raise AssertionError(schema)

        start = time.perf_counter()
        res = EKAIEngine(
            provider=_StubProvider(strategist_times_out),
            module_timeout_seconds=0.15,
            concurrent=True,
        ).evaluate(RAW_SAMPLE)
        elapsed = time.perf_counter() - start
        snapshot_strat = res.strategist.model_dump()

        self.assertLess(elapsed, 1.0)
        self.assertEqual(res.execution_mode, "partial_fallback")
        self.assertTrue(res.execution_metadata.modules["strategist"].used_fallback)
        self.assertTrue(res.execution_metadata.modules["strategist"].timed_out)
        self.assertEqual(res.execution_metadata.modules["strategist"].error_type, "TimeoutError")
        self.assertFalse(res.execution_metadata.modules["critic"].used_fallback)
        self.assertEqual(res.critic.security_concerns, ["Matched secrets may leak into stdout logs."])

        # Late completion must not mutate returned EvaluationResult
        release_slow.set()
        time.sleep(0.05)
        self.assertEqual(res.strategist.model_dump(), snapshot_strat)

    def test_malformed_json_retry_count_and_roadmap_failure_isolation(self) -> None:
        calls = {"strategist": 0}

        def bad_strat_once(_prompt, schema):
            if schema is ProjectProfile:
                return _sample_profile()
            if schema is StrategistReport:
                calls["strategist"] += 1
                raise LLMResponseError("Malformed JSON", status="INVALID_JSON")
            if schema is CriticReport:
                return _sample_critic()
            raise AssertionError(schema)

        with patch("ekai_core.engine.generate_roadmap", side_effect=RuntimeError("Roadmap boom")):
            res = EKAIEngine(provider=_StubProvider(bad_strat_once)).evaluate(RAW_SAMPLE)

        self.assertEqual(calls["strategist"], 2)
        self.assertEqual(res.execution_metadata.modules["strategist"].retry_count, 1)
        self.assertTrue(res.execution_metadata.modules["strategist"].used_fallback)
        self.assertFalse(res.execution_metadata.modules["critic"].used_fallback)
        self.assertTrue(res.execution_metadata.modules["roadmap_generator"].used_fallback)
        self.assertEqual(res.execution_metadata.modules["roadmap_generator"].error_type, "RuntimeError")
        self.assertIsNotNone(res.roadmap)


if __name__ == "__main__":
    unittest.main()
