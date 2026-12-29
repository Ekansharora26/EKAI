"""Strategist v2 module for EKAI.

Independently evaluates strategic viability, differentiation, architecture fit,
and cost-normalized dimensions using a validated ProjectProfile and original
raw_input. Never receives CriticReport.
"""

from __future__ import annotations

import logging

from ekai_core.config import redact_secrets
from ekai_core.llm.base import LLMError, LLMProvider, LLMResponseError
from ekai_core.modules.decision_engine import normalize_cost_criterion
from ekai_core.modules.fallback_baseline import build_fallback_strategist_and_critic
from ekai_core.modules.input_intelligence import is_claim_grounded_in_source
from ekai_core.schemas import (
    CriterionScore,
    ModuleExecutionResult,
    ProjectProfile,
    StrategistReport,
)

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are EKAI's senior engineering Strategist. Evaluate the project's strategic "
    "merit and technical viability objectively using ONLY the provided ProjectProfile "
    "and original raw_input.\n"
    "Rules:\n"
    "1. For every CriterionScore, cite verified facts from `ProjectProfile.stated_facts` "
    "inside `facts`, and place any unverified premise inside `assumptions`.\n"
    "2. Never fabricate facts or treat missing information as positive evidence.\n"
    "3. For cost dimensions (`implementation_complexity`, `resource_requirements`), "
    "provide `raw_score` (0=minimal burden, 100=prohibitive burden), set "
    "`is_cost_dimension=true`, and set `score = 100 - raw_score`.\n"
    "4. Do NOT emit a final BUILD/PIVOT/KILL verdict — the deterministic DecisionEngine "
    "owns final scoring, confidence, and verdicts."
)

_RETRY_REMINDER = (
    "\n\nIMPORTANT: Your previous response failed schema validation. "
    "Return ONLY valid JSON matching the StrategistReport schema with all 6 "
    "CriterionScore objects and integer scores strictly in 0-100."
)


def _is_fact_grounded(
    fact: str,
    profile: ProjectProfile,
    raw_input: str,
) -> bool:
    """Verify a Strategist fact claim against ProjectProfile.stated_facts or raw_input."""
    norm_fact = fact.strip().lower()
    if not norm_fact:
        return False

    # First check exact/verbatim match against validated ProjectProfile.stated_facts.
    for stated in profile.stated_facts:
        stated_norm = stated.strip().lower()
        if norm_fact == stated_norm or norm_fact in stated_norm or stated_norm in norm_fact:
            return True

    # Secondary conservative check directly against immutable raw_input
    # (never allows items from missing_information to pass as facts).
    return is_claim_grounded_in_source(fact, raw_input, profile.missing_information)


def validate_evidence_grounding(
    report: StrategistReport,
    profile: ProjectProfile,
    raw_input: str,
) -> tuple[StrategistReport, list[str]]:
    """Reclassify unsupported CriterionScore.facts as assumptions and flag unevidenced high scores."""
    warnings: list[str] = []
    updated_criteria: dict[str, CriterionScore] = {}

    criterion_names = (
        "technical_feasibility",
        "innovation",
        "implementation_complexity",
        "scalability",
        "practical_usefulness",
        "resource_requirements",
    )

    total_reclassified = 0
    for field_name in criterion_names:
        criterion: CriterionScore = getattr(report, field_name)
        verified_facts: list[str] = []
        assumptions = list(criterion.assumptions)
        seen_assumptions = {a.strip().lower() for a in assumptions}

        for fact in criterion.facts:
            if _is_fact_grounded(fact, profile, raw_input):
                verified_facts.append(fact)
            else:
                total_reclassified += 1
                if fact.strip().lower() not in seen_assumptions:
                    assumptions.append(f"[Unverified claim] {fact}")
                    seen_assumptions.add(fact.strip().lower())

        # Ensure cost dimensions preserve raw_score and favorability inversion.
        if field_name in {"implementation_complexity", "resource_requirements"}:
            normalized, _raw, _fav = normalize_cost_criterion(
                criterion.model_copy(update={"facts": verified_facts, "assumptions": assumptions})
            )
            criterion = normalized
        else:
            criterion = criterion.model_copy(
                update={"facts": verified_facts, "assumptions": assumptions}
            )

        # Flag high scores lacking any grounded facts.
        if criterion.score >= 75 and not criterion.facts:
            flag_note = "High score without stated facts; relies on assumptions."
            if flag_note.lower() not in seen_assumptions:
                criterion = criterion.model_copy(
                    update={"assumptions": list(criterion.assumptions) + [flag_note]}
                )
            warnings.append(f"{criterion.name}: score {criterion.score} lacks grounded facts.")

        updated_criteria[field_name] = criterion

    if total_reclassified:
        warnings.append(
            f"Reclassified {total_reclassified} unsupported Strategist fact(s) as assumptions."
        )

    return report.model_copy(update=updated_criteria), warnings


def _build_prompt(profile: ProjectProfile, raw_input: str) -> str:
    return (
        "Evaluate the following engineering project using the StrategistReport schema.\n"
        "You have NOT received a CriticReport — form an independent strategic assessment.\n\n"
        f"Original raw_input:\n{raw_input.strip()}\n\n"
        f"Validated ProjectProfile JSON:\n{profile.model_dump_json(indent=2)}"
    )


def evaluate_strategy(
    profile: ProjectProfile,
    raw_input: str,
    *,
    provider: LLMProvider | None = None,
) -> ModuleExecutionResult[StrategistReport]:
    """Run Strategist v2 evaluation independently of Critic v2.

    Falls back safely to deterministic baseline StrategistReport on provider error.
    """
    cleaned_input = (raw_input or profile.raw_input).strip()

    if provider is None:
        fallback_strat, _unused_critic, is_clone = build_fallback_strategist_and_critic(
            cleaned_input, profile
        )
        fallback_strat = fallback_strat.model_copy(update={"is_commodity_clone": is_clone})
        return ModuleExecutionResult[StrategistReport](
            module_name="strategist",
            result=fallback_strat,
            used_fallback=True,
            fallback_reason="No LLM provider configured.",
            error_type=None,
            retry_count=0,
            warnings=["Used deterministic fallback for Strategist."],
        )

    prompt = _build_prompt(profile, cleaned_input)
    retries = 0
    last_error: LLMError | None = None

    for attempt in range(2):
        active_prompt = prompt if attempt == 0 else prompt + _RETRY_REMINDER
        try:
            raw_report = provider.generate_structured(
                active_prompt,
                StrategistReport,
                system_instruction=_SYSTEM_INSTRUCTION,
                temperature=0.2,
                max_output_tokens=2048,
            )
            validated_report, warnings = validate_evidence_grounding(
                raw_report, profile, cleaned_input
            )
            return ModuleExecutionResult[StrategistReport](
                module_name="strategist",
                result=validated_report,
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
                logger.warning("Strategist schema/JSON error; retrying once.")
                continue
            break
        except LLMError as exc:
            last_error = exc
            break

    error_type = type(last_error).__name__ if last_error else "LLMError"
    reason = redact_secrets(str(last_error)) if last_error else "Unknown provider error."
    logger.warning("Strategist falling back to deterministic baseline (%s): %s", error_type, reason)

    fallback_strat, _unused_critic, is_clone = build_fallback_strategist_and_critic(
        cleaned_input, profile
    )
    fallback_strat = fallback_strat.model_copy(update={"is_commodity_clone": is_clone})
    return ModuleExecutionResult[StrategistReport](
        module_name="strategist",
        result=fallback_strat,
        used_fallback=True,
        fallback_reason=reason,
        error_type=error_type,
        retry_count=retries,
        warnings=["Used deterministic fallback for Strategist."],
    )
