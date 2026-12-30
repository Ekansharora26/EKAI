"""EKAI v2.0 Orchestrator (EKAIEngine).

Coordinates:
1. Input Intelligence v2
2. Independent concurrent execution of Strategist v2 and Critic v2
3. Deterministic DecisionEngine (sole verdict/score/confidence authority)
4. Deterministic Roadmap Generator
5. Validated EvaluationResult with typed per-module ExecutionMetadata
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Any, Callable, Literal

from ekai_core.config import DEFAULT_LLM_TIMEOUT_SECONDS, get_settings, redact_secrets
from ekai_core.llm.base import LLMProvider
from ekai_core.llm.gemini_provider import GeminiProvider
from ekai_core.modules.critic import critique_architecture
from ekai_core.modules.decision_engine import DecisionEngine
from ekai_core.modules.fallback_baseline import build_fallback_strategist_and_critic
from ekai_core.modules.input_intelligence import analyze_input
from ekai_core.modules.roadmap_generator import generate_roadmap
from ekai_core.modules.strategist import evaluate_strategy
from ekai_core.modules.text_utils import dedupe_preserve_order
from ekai_core.schemas import (
    CriticReport,
    DecisionSummary,
    EvaluationResult,
    ExecutionMetadata,
    MilestoneSource,
    ModuleExecutionMetadata,
    ModuleExecutionResult,
    ProjectProfile,
    Roadmap,
    RoadmapMilestone,
    StrategistReport,
)

logger = logging.getLogger(__name__)


def _timed_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, int]:
    start = time.perf_counter()
    value = fn(*args, **kwargs)
    elapsed_ms = max(0, int(round((time.perf_counter() - start) * 1000)))
    return value, elapsed_ms


def _minimal_safe_roadmap(decision: DecisionSummary) -> Roadmap:
    milestone = RoadmapMilestone(
        id="M1",
        title="Review Evaluation Findings",
        phase="short_term",
        priority="high",
        effort="low",
        objective=f"Review EKAI {decision.verdict} decision and risk findings manually.",
        deliverables=["Manual engineering review of evaluation summary."],
        sources=[
            MilestoneSource(
                source_type="decision_summary",
                source_field="verdict",
                detail=f"Minimal fallback roadmap for verdict={decision.verdict}.",
            )
        ],
        validation_checkpoint="Manual review completed.",
    )
    return Roadmap(
        development_milestones=[f"{milestone.id}: {milestone.title} — {milestone.objective}"],
        implementation_stages=["Short-term (M1)"],
        verdict=decision.verdict,
        summary=f"Minimal fallback roadmap generated for {decision.verdict} verdict.",
        milestones=[milestone],
        validation_checkpoints=[milestone.validation_checkpoint],
        stop_or_reconsider_notes=(
            ["Do not proceed with implementation until blocking issues are resolved."]
            if decision.verdict == "KILL"
            else []
        ),
    )


def _compute_execution_mode(
    llm_modules: tuple[ModuleExecutionResult[Any], ...],
) -> Literal["gemini", "partial_fallback", "deterministic_fallback"]:
    fallback_count = sum(1 for mod in llm_modules if mod.used_fallback)
    if fallback_count == 0:
        return "gemini"
    if fallback_count == len(llm_modules):
        return "deterministic_fallback"
    return "partial_fallback"


def _to_module_metadata(
    exec_result: ModuleExecutionResult[Any],
    duration_ms: int,
    *,
    timed_out: bool = False,
) -> ModuleExecutionMetadata:
    return ModuleExecutionMetadata(
        module_name=exec_result.module_name,
        used_fallback=exec_result.used_fallback,
        fallback_reason=redact_secrets(exec_result.fallback_reason) if exec_result.fallback_reason else None,
        error_type=exec_result.error_type,
        retry_count=exec_result.retry_count,
        duration_ms=duration_ms,
        timed_out=timed_out,
        warnings=list(exec_result.warnings),
    )


def _isolated_strategist_fallback(
    profile: ProjectProfile,
    raw_input: str,
    *,
    error_type: str,
    reason: str,
) -> ModuleExecutionResult[StrategistReport]:
    fb_strat, _unused_critic, is_clone = build_fallback_strategist_and_critic(raw_input, profile)
    fb_strat = fb_strat.model_copy(update={"is_commodity_clone": is_clone})
    return ModuleExecutionResult[StrategistReport](
        module_name="strategist",
        result=fb_strat,
        used_fallback=True,
        fallback_reason=redact_secrets(reason),
        error_type=error_type,
        retry_count=0,
        warnings=[f"Isolated fallback applied to strategist ({error_type})."],
    )


def _isolated_critic_fallback(
    profile: ProjectProfile,
    raw_input: str,
    *,
    error_type: str,
    reason: str,
) -> ModuleExecutionResult[CriticReport]:
    _unused_strat, fb_critic, _is_clone = build_fallback_strategist_and_critic(raw_input, profile)
    return ModuleExecutionResult[CriticReport](
        module_name="critic",
        result=fb_critic,
        used_fallback=True,
        fallback_reason=redact_secrets(reason),
        error_type=error_type,
        retry_count=0,
        warnings=[f"Isolated fallback applied to critic ({error_type})."],
    )


class EKAIEngine:
    """Orchestrates the end-to-end EKAI v2.0 engineering intelligence pipeline."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        *,
        decision_engine: DecisionEngine | None = None,
        module_timeout_seconds: float | None = None,
        concurrent: bool = True,
    ) -> None:
        self.provider = provider
        self.decision_engine = decision_engine or DecisionEngine()
        self.module_timeout_seconds = module_timeout_seconds
        self.concurrent = concurrent

    def _effective_timeout(self) -> float:
        if self.module_timeout_seconds is not None and self.module_timeout_seconds > 0:
            return self.module_timeout_seconds
        provider_timeout = getattr(self.provider, "timeout_seconds", None)
        if isinstance(provider_timeout, (int, float)) and provider_timeout > 0:
            return float(provider_timeout) + 2.0
        return DEFAULT_LLM_TIMEOUT_SECONDS + 2.0

    def _run_strategist_and_critic(
        self,
        profile: ProjectProfile,
        raw_input: str,
    ) -> tuple[
        ModuleExecutionResult[StrategistReport],
        int,
        bool,
        ModuleExecutionResult[CriticReport],
        int,
        bool,
    ]:
        """Run Strategist and Critic independently (concurrently or sequentially).

        Guarantees:
        - Workers receive immutable inputs and never mutate shared state.
        - Results are collected into isolated local variables.
        - Explicit non-blocking shutdown (`wait=False, cancel_futures=True`) ensures
          a hung worker thread cannot block the orchestrator indefinitely.
        - Completed sibling results are always preserved when the other fails/times out.
        """
        if not self.concurrent:
            s_res, s_ms = _timed_call(evaluate_strategy, profile, raw_input, provider=self.provider)
            c_res, c_ms = _timed_call(critique_architecture, profile, raw_input, provider=self.provider)
            return s_res, s_ms, False, c_res, c_ms, False

        timeout_s = self._effective_timeout()
        executor = ThreadPoolExecutor(max_workers=2)
        s_future: Future[tuple[ModuleExecutionResult[StrategistReport], int]]
        c_future: Future[tuple[ModuleExecutionResult[CriticReport], int]]
        start_wall = time.perf_counter()

        try:
            s_future = executor.submit(
                _timed_call, evaluate_strategy, profile, raw_input, provider=self.provider
            )
            c_future = executor.submit(
                _timed_call, critique_architecture, profile, raw_input, provider=self.provider
            )
            _done, not_done = wait({s_future, c_future}, timeout=timeout_s)
            elapsed_ms = max(0, int(round((time.perf_counter() - start_wall) * 1000)))

            # Collect Strategist independently
            if s_future in not_done:
                s_future.cancel()
                s_res = _isolated_strategist_fallback(
                    profile,
                    raw_input,
                    error_type="TimeoutError",
                    reason=f"Strategist exceeded bounded timeout ({timeout_s:.1f}s).",
                )
                s_ms, s_to = elapsed_ms, True
            else:
                try:
                    s_res, s_ms = s_future.result(timeout=0)
                    s_to = False
                except Exception as exc:
                    logger.warning("Unexpected strategist worker error (%s).", type(exc).__name__)
                    s_res = _isolated_strategist_fallback(
                        profile,
                        raw_input,
                        error_type=type(exc).__name__,
                        reason=f"Unexpected strategist error: {redact_secrets(str(exc))}",
                    )
                    s_ms, s_to = elapsed_ms, False

            # Collect Critic independently (never touches s_res)
            if c_future in not_done:
                c_future.cancel()
                c_res = _isolated_critic_fallback(
                    profile,
                    raw_input,
                    error_type="TimeoutError",
                    reason=f"Critic exceeded bounded timeout ({timeout_s:.1f}s).",
                )
                c_ms, c_to = elapsed_ms, True
            else:
                try:
                    c_res, c_ms = c_future.result(timeout=0)
                    c_to = False
                except Exception as exc:
                    logger.warning("Unexpected critic worker error (%s).", type(exc).__name__)
                    c_res = _isolated_critic_fallback(
                        profile,
                        raw_input,
                        error_type=type(exc).__name__,
                        reason=f"Unexpected critic error: {redact_secrets(str(exc))}",
                    )
                    c_ms, c_to = elapsed_ms, False

            return s_res, s_ms, s_to, c_res, c_ms, c_to
        finally:
            # Never wait indefinitely for a timed-out worker thread.
            executor.shutdown(wait=False, cancel_futures=True)

    def evaluate(
        self,
        raw_input: str,
        mode: Literal["idea", "project"] = "idea",
    ) -> EvaluationResult:
        """Run the full EKAI v2.0 evaluation pipeline and return EvaluationResult."""
        pipeline_start = time.perf_counter()
        cleaned_input = raw_input.strip() if isinstance(raw_input, str) else ""

        # Step 1: Input Intelligence
        p_res, p_ms = _timed_call(analyze_input, raw_input, mode, provider=self.provider)
        profile = p_res.result

        # Step 2: Independent concurrent Strategist & Critic
        s_res, s_ms, s_to, c_res, c_ms, c_to = self._run_strategist_and_critic(
            profile, cleaned_input or profile.raw_input
        )
        strategist = s_res.result
        critic = c_res.result

        # Step 3: Deterministic DecisionEngine (sole verdict/score/confidence authority)
        decision = self.decision_engine.evaluate(
            profile,
            strategist,
            critic,
            is_commodity_clone=strategist.is_commodity_clone,
            explicit_scope=profile.explicit_scope,
        )

        # Step 4: Deterministic Roadmap Generator (isolated from upstream failures)
        rm_start = time.perf_counter()
        try:
            rm_res = generate_roadmap(profile, strategist, critic, decision)
            rm_ms = max(0, int(round((time.perf_counter() - rm_start) * 1000)))
        except Exception as exc:
            rm_ms = max(0, int(round((time.perf_counter() - rm_start) * 1000)))
            logger.warning("Roadmap generation failed safely (%s).", type(exc).__name__)
            rm_res = ModuleExecutionResult[Roadmap](
                module_name="roadmap_generator",
                result=_minimal_safe_roadmap(decision),
                used_fallback=True,
                fallback_reason=redact_secrets(str(exc)),
                error_type=type(exc).__name__,
                retry_count=0,
                warnings=["Minimal fallback roadmap returned due to unexpected error."],
            )

        # Step 5: Aggregate execution metadata (single authoritative execution_mode on EvaluationResult)
        execution_mode = _compute_execution_mode((p_res, s_res, c_res))
        total_ms = max(0, int(round((time.perf_counter() - pipeline_start) * 1000)))

        modules_meta = {
            "input_intelligence": _to_module_metadata(p_res, p_ms),
            "strategist": _to_module_metadata(s_res, s_ms, timed_out=s_to),
            "critic": _to_module_metadata(c_res, c_ms, timed_out=c_to),
            "roadmap_generator": _to_module_metadata(rm_res, rm_ms),
        }

        all_warnings = dedupe_preserve_order(
            list(p_res.warnings)
            + list(s_res.warnings)
            + list(c_res.warnings)
            + list(rm_res.warnings)
        )
        # Propagate upstream execution/grounding/truncation warnings into DecisionRationale
        # key_uncertainties without modifying any score, verdict, or confidence value.
        if decision.decision_rationale is not None and all_warnings:
            merged_uncertainties = dedupe_preserve_order(
                list(decision.decision_rationale.key_uncertainties) + all_warnings
            )
            decision = decision.model_copy(
                update={
                    "decision_rationale": decision.decision_rationale.model_copy(
                        update={"key_uncertainties": merged_uncertainties}
                    )
                }
            )
        metadata = ExecutionMetadata(
            total_duration_ms=total_ms,
            concurrent_execution=self.concurrent,
            modules=modules_meta,
            warnings=all_warnings,
        )

        provider_name = (
            self.provider.provider_name
            if self.provider is not None and execution_mode != "deterministic_fallback"
            else "deterministic"
        )
        model_name = (
            getattr(self.provider, "model_name", "")
            if self.provider is not None and execution_mode != "deterministic_fallback"
            else "fallback-v2"
        )

        return EvaluationResult(
            profile=profile,
            strategist=strategist,
            critic=critic,
            decision=decision,
            roadmap=rm_res.result,
            ai_explanation="",
            execution_mode=execution_mode,
            execution_metadata=metadata,
            provider_name=provider_name,
            model_name=model_name,
        )


def evaluate_engineering_project(
    raw_input: str,
    mode: Literal["idea", "project"] = "idea",
    *,
    provider: LLMProvider | None = None,
    use_default_provider: bool = True,
    module_timeout_seconds: float | None = None,
    concurrent: bool = True,
) -> EvaluationResult:
    """Convenience entry point to execute the full EKAI v2.0 evaluation pipeline."""
    resolved_provider = provider
    if resolved_provider is None and use_default_provider:
        settings = get_settings()
        if settings.has_valid_gemini_key:
            resolved_provider = GeminiProvider(settings=settings)

    engine = EKAIEngine(
        provider=resolved_provider,
        module_timeout_seconds=module_timeout_seconds,
        concurrent=concurrent,
    )
    return engine.evaluate(raw_input, mode=mode)
