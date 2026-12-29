"""Critic v2 module for EKAI.

Independently challenges the proposed project using a validated ProjectProfile
and original raw_input. Never receives StrategistReport. Preserves the
severity-aware, deduplicated RiskFinding model and always recomputes
overall_risk_score deterministically via compute_overall_risk_score().
"""

from __future__ import annotations

import logging

from ekai_core.config import redact_secrets
from ekai_core.llm.base import LLMError, LLMProvider, LLMResponseError
from ekai_core.modules.decision_engine import compute_overall_risk_score
from ekai_core.modules.fallback_baseline import build_fallback_strategist_and_critic
from ekai_core.schemas import CriticReport, ModuleExecutionResult, ProjectProfile

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are EKAI's adversarial senior engineering Critic. Independently challenge "
    "the project using ONLY the provided ProjectProfile and original raw_input.\n"
    "Rules:\n"
    "1. Identify concrete technical weaknesses, architectural risks, security concerns, "
    "scalability limitations, complexity risks, dependency risks, operational risks, "
    "missing requirements, unrealistic assumptions, and potential failures.\n"
    "2. Populate `risk_findings` with structured severity (`critical`, `high`, `medium`, `low`) "
    "and a normalized `root_cause` key so duplicate root causes are deduplicated.\n"
    "3. Do NOT soften or offset security or critical failure findings with strengths.\n"
    "4. Do NOT emit a BUILD/PIVOT/KILL verdict; DecisionEngine computes final risk, "
    "scores, confidence, and verdict."
)

_RETRY_REMINDER = (
    "\n\nIMPORTANT: Your previous response failed schema validation. "
    "Return ONLY valid JSON matching the CriticReport schema with valid "
    "RiskFinding severities (`critical`, `high`, `medium`, `low`) and "
    "`overall_risk_score` in 0-100."
)


def _finalize_critic_report(report: CriticReport) -> tuple[CriticReport, list[str]]:
    """Recompute overall_risk_score deterministically so strengths never offset critical/security risks."""
    warnings: list[str] = []
    deterministic_risk = compute_overall_risk_score(report)
    if deterministic_risk != report.overall_risk_score:
        warnings.append(
            f"Overrode model overall_risk_score ({report.overall_risk_score}) "
            f"with deterministic severity-aware score ({deterministic_risk})."
        )
    return report.model_copy(update={"overall_risk_score": deterministic_risk}), warnings


def _build_prompt(profile: ProjectProfile, raw_input: str) -> str:
    return (
        "Critique the following engineering project using the CriticReport schema.\n"
        "You have NOT received a StrategistReport — form an independent adversarial critique.\n\n"
        f"Original raw_input:\n{raw_input.strip()}\n\n"
        f"Validated ProjectProfile JSON:\n{profile.model_dump_json(indent=2)}"
    )


def critique_architecture(
    profile: ProjectProfile,
    raw_input: str,
    *,
    provider: LLMProvider | None = None,
) -> ModuleExecutionResult[CriticReport]:
    """Run Critic v2 independently of Strategist v2.

    Fallback isolation guarantee: when falling back via
    `build_fallback_strategist_and_critic()`, extracts and returns ONLY the
    CriticReport — never modifying or regenerating any StrategistReport.
    """
    cleaned_input = (raw_input or profile.raw_input).strip()

    if provider is None:
        _unused_strat, fallback_critic, _is_clone = build_fallback_strategist_and_critic(
            cleaned_input, profile
        )
        final_critic, _ = _finalize_critic_report(fallback_critic)
        return ModuleExecutionResult[CriticReport](
            module_name="critic",
            result=final_critic,
            used_fallback=True,
            fallback_reason="No LLM provider configured.",
            error_type=None,
            retry_count=0,
            warnings=["Used deterministic fallback for Critic."],
        )

    prompt = _build_prompt(profile, cleaned_input)
    retries = 0
    last_error: LLMError | None = None

    for attempt in range(2):
        active_prompt = prompt if attempt == 0 else prompt + _RETRY_REMINDER
        try:
            raw_report = provider.generate_structured(
                active_prompt,
                CriticReport,
                system_instruction=_SYSTEM_INSTRUCTION,
                temperature=0.2,
                max_output_tokens=2048,
            )
            final_report, warnings = _finalize_critic_report(raw_report)
            return ModuleExecutionResult[CriticReport](
                module_name="critic",
                result=final_report,
                used_fallback=False,
                fallback_reason=None,
                error_type=None,
                retry_count=retries,
                warnings=warnings,
            )
        except LLMResponseError as exc:
            last_error = exc
            if attempt == 0:
                retries += 1
                logger.warning("Critic schema/JSON error; retrying once.")
                continue
            break
        except LLMError as exc:
            last_error = exc
            break

    error_type = type(last_error).__name__ if last_error else "LLMError"
    reason = redact_secrets(str(last_error)) if last_error else "Unknown provider error."
    logger.warning("Critic falling back to deterministic baseline (%s): %s", error_type, reason)

    _unused_strat, fallback_critic, _is_clone = build_fallback_strategist_and_critic(
        cleaned_input, profile
    )
    final_critic, _ = _finalize_critic_report(fallback_critic)
    return ModuleExecutionResult[CriticReport](
        module_name="critic",
        result=final_critic,
        used_fallback=True,
        fallback_reason=reason,
        error_type=error_type,
        retry_count=retries,
        warnings=["Used deterministic fallback for Critic."],
    )
