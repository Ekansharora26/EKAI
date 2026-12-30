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
from ekai_core.modules.input_intelligence import (
    MAX_INPUT_CHARS,
    UNTRUSTED_DATA_INSTRUCTION,
    fence_untrusted_submission,
    is_claim_grounded_in_source,
)
from ekai_core.schemas import (
    CriterionScore,
    ModuleExecutionResult,
    ProjectProfile,
    StrategistReport,
)

logger = logging.getLogger(__name__)

# Phase 3.3-B: Explicit evidence-oriented 0-100 behavioral scoring anchors.
# Preserves DecisionEngine as the sole authoritative scorer/verdict engine.
EVALUATION_RUBRIC_ANCHORS: dict[str, dict[str, str]] = {
    "technical_feasibility": {
        "direction": "benefit",
        "low": "0-39: Violates physical/theoretical limits, relies on unstated/contradictory core dependencies, or lacks a viable technical approach.",
        "medium": "40-69: Plausible using known technologies, but key integration, data, or operational details remain underspecified or unproven.",
        "high": "70-100: Proven stack, explicit architecture, realistic constraints, and verifiable testing/acceptance criteria grounded in stated facts.",
    },
    "innovation": {
        "direction": "benefit",
        "low": "0-39: Undifferentiated commodity clone or generic wrapper with no distinct workflow, niche, or technical mechanism.",
        "medium": "40-69: Applies established patterns to a specific problem or adds incremental workflow/automation improvements.",
        "high": "70-100: Introduces a concrete, defensible technical differentiator, domain-specific integration, or novel engineering approach.",
    },
    "implementation_complexity": {
        "direction": "cost",
        "low": "raw_score 0-39 (favorability 61-100): Minimal burden — focused single-purpose CLI, small modular service, or well-bounded MVP with standard libraries.",
        "medium": "raw_score 40-69 (favorability 31-60): Moderate burden — multi-component service, auth/persistence, external APIs, or non-trivial state management.",
        "high": "raw_score 70-100 (favorability 0-30): Prohibitive burden — distributed consensus, custom hardware, real-time 3D/ML training, or massive multi-product scope.",
    },
    "scalability": {
        "direction": "benefit",
        "low": "0-39: Single-node bottleneck, no persistence/recovery plan, or tightly coupled design that breaks under modest growth.",
        "medium": "40-69: Handles moderate workloads with reasonable refactoring, but lacks explicit caching, partitioning, or backpressure strategy.",
        "high": "70-100: Stateless/horizontal design, explicit persistence and queuing/pipeline architecture, and clear operational scaling boundaries.",
    },
    "practical_usefulness": {
        "direction": "benefit",
        "low": "0-39: No clear target user, solved problem, or adoption path; purely hypothetical or redundant.",
        "medium": "40-69: Addresses a real need for a broad or partially defined audience with limited workflow specificity.",
        "high": "70-100: Solves a concrete, high-value pain point for clearly identified target users with actionable output or integration.",
    },
    "resource_requirements": {
        "direction": "cost",
        "low": "raw_score 0-39 (favorability 61-100): Minimal burden — open-source stack, local/CPU execution, single developer, low hosting cost.",
        "medium": "raw_score 40-69 (favorability 31-60): Moderate burden — managed cloud databases, paid APIs, small team, or ongoing ops maintenance.",
        "high": "raw_score 70-100 (favorability 0-30): Prohibitive burden — GPU clusters, proprietary datasets, custom hardware, enterprise licensing, or safety certification.",
    },
}


def format_rubric_anchors() -> str:
    """Format behavioral 0-100 scoring anchors for Strategist LLM prompts."""
    lines = ["Scoring Rubric Anchors (evidence-oriented; never invent missing facts):"]
    for dim, bands in EVALUATION_RUBRIC_ANCHORS.items():
        lines.append(f"- {dim} ({bands['direction']}):")
        lines.append(f"  * Low: {bands['low']}")
        lines.append(f"  * Medium: {bands['medium']}")
        lines.append(f"  * High: {bands['high']}")
    return "\n".join(lines)


_SYSTEM_INSTRUCTION = (
    "You are EKAI's senior engineering Strategist. Evaluate the project's strategic "
    "merit and technical viability objectively using ONLY the provided ProjectProfile "
    "and original raw_input.\n"
    "Rules:\n"
    "1. For every CriterionScore, cite verified facts from `ProjectProfile.stated_facts` "
    "inside `facts`, and place any unverified premise inside `assumptions`.\n"
    "2. Never fabricate facts or treat missing information as positive evidence. "
    "Vague claims without stated evidence MUST NOT receive high scores (70+).\n"
    "3. For cost dimensions (`implementation_complexity`, `resource_requirements`), "
    "provide `raw_score` (0=minimal burden, 100=prohibitive burden), set "
    "`is_cost_dimension=true`, and set `score = 100 - raw_score`.\n"
    "4. Do NOT emit a final BUILD/PIVOT/KILL verdict — the deterministic DecisionEngine "
    "owns final scoring, confidence, and verdicts.\n"
    f"5. {UNTRUSTED_DATA_INSTRUCTION}\n\n"
    f"{format_rubric_anchors()}"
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
    """Conservatively verify a Strategist fact claim against stated_facts and raw_input.

    INT-006 fix: removes permissive `stated_norm in norm_fact` matching that allowed
    fabricated additions/guarantees to piggyback on a short stated fact.
    """
    norm_fact = fact.strip().lower()
    if not norm_fact:
        return False

    # Exact match or narrower subset of a verified ProjectProfile.stated_fact
    # (never allows a longer fabricated claim containing a short stated fact).
    for stated in profile.stated_facts:
        stated_norm = stated.strip().lower()
        if not stated_norm:
            continue
        if norm_fact == stated_norm:
            return True
        if norm_fact in stated_norm:
            return is_claim_grounded_in_source(fact, stated, profile.missing_information)

    # Secondary conservative check directly against immutable raw_input
    # (preserves legitimate paraphrases & morphological variants while blocking
    # fabricated metrics, guarantees, polarity flips, and missing info).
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


DOMAIN_STRATEGIC_FOCUS: dict[str, str] = {
    "AI/ML": "Focus on evaluation metrics, dataset availability, latency/compute trade-offs, and fallback safety.",
    "Web Development": "Focus on user workflow clarity, API contracts, auth/multi-tenancy boundaries, and deployment simplicity.",
    "Mobile Development": "Focus on offline resilience, local data protection, platform support, and release/upgrade ergonomics.",
    "Cybersecurity": "Focus on threat model coverage, false-positive/false-negative balance, secret handling, and defensive intent.",
    "DevOps / Cloud": "Focus on automation reliability, rollback/blast-radius control, IAM least privilege, and operational overhead.",
    "Systems Engineering": "Focus on memory/concurrency safety, performance determinism, portability, and benchmark verifiability.",
    "Data Engineering": "Focus on schema evolution, idempotent pipelines, backfill strategy, lineage, and PII controls.",
    "General Software Engineering": "Focus on modular design, maintainability, testable contracts, and pragmatic scope boundaries.",
}


def get_domain_strategic_focus(category: str) -> str:
    """Return category-specific strategic evaluation focus without changing weights."""
    if category in DOMAIN_STRATEGIC_FOCUS:
        return DOMAIN_STRATEGIC_FOCUS[category]
    normalized = category.strip().lower()
    for key, cue in DOMAIN_STRATEGIC_FOCUS.items():
        if key.lower() == normalized:
            return cue
    return DOMAIN_STRATEGIC_FOCUS["General Software Engineering"]


def _build_prompt(profile: ProjectProfile, raw_input: str) -> str:
    fenced, _truncated = fence_untrusted_submission(raw_input)
    return (
        "Evaluate the following engineering project using the StrategistReport schema.\n"
        "You have NOT received a CriticReport — form an independent strategic assessment.\n"
        f"Category Strategic Focus ({profile.category}): {get_domain_strategic_focus(profile.category)}\n"
        f"{UNTRUSTED_DATA_INSTRUCTION}\n\n"
        f"Original raw_input:\n{fenced}\n\n"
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
    truncation_warnings: list[str] = []
    if len(cleaned_input) > MAX_INPUT_CHARS:
        truncation_warnings.append(
            f"Strategist input exceeded MAX_INPUT_CHARS ({len(cleaned_input)} > {MAX_INPUT_CHARS}) "
            "and was safely truncated before prompt construction."
        )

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
            warnings=["Used deterministic fallback for Strategist."] + truncation_warnings,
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
                warnings=warnings + truncation_warnings,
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
