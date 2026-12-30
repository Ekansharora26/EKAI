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
from ekai_core.modules.decision_engine import DEFAULT_CATEGORY, compute_overall_risk_score
from ekai_core.modules.fallback_baseline import build_fallback_strategist_and_critic
from ekai_core.modules.input_intelligence import (
    MAX_INPUT_CHARS,
    UNTRUSTED_DATA_INSTRUCTION,
    fence_untrusted_submission,
)
from ekai_core.schemas import CriticReport, ModuleExecutionResult, ProjectProfile

logger = logging.getLogger(__name__)

# Phase 3.3-C: Category-specific adversarial engineering checklists.
DOMAIN_ADVERSARIAL_CHECKLISTS: dict[str, tuple[str, ...]] = {
    "AI/ML": (
        "Hallucination, groundedness, and lack of quantitative offline evaluation metrics.",
        "Training/inference compute cost, latency budgets, and model/provider lock-in.",
        "Data quality, leakage, privacy/PII exposure, and bias risks.",
        "Prompt injection, unsafe tool execution, and lack of fallback behavior.",
    ),
    "Web Development": (
        "Authentication, authorization (RBAC/IDOR), CSRF, XSS, and SQL injection exposure.",
        "Multi-tenant data isolation, session security, and secret management.",
        "API rate limiting, backpressure, idempotency, and database migration safety.",
        "Frontend/backend contract drift and missing observability.",
    ),
    "Mobile Development": (
        "Offline-first sync conflicts, local storage encryption, and keystore safety.",
        "Platform fragmentation (iOS/Android), background execution limits, and battery/memory impact.",
        "Deep-link hijacking, insecure local caching, and API token refresh handling.",
        "App-store compliance, crash reporting, and schema migration across upgrades.",
    ),
    "Cybersecurity": (
        "False-positive/false-negative rates, bypass vectors, and threat-model gaps.",
        "Preventing secret/PII echo in logs, reports, or CI artifacts.",
        "Cryptographic misuse, key management, rotation, and recovery risks.",
        "Verify whether vulnerability terms describe defensive inspection/research rather than project flaws.",
    ),
    "DevOps / Cloud": (
        "Least-privilege IAM/RBAC, blast radius, and safe dry-run/rollback mechanisms.",
        "State locking, configuration drift, and secret injection boundaries.",
        "Multi-AZ resilience, cost blowups, and noisy-neighbor/throttling failure modes.",
        "CI/CD supply-chain integrity and alert fatigue.",
    ),
    "Systems Engineering": (
        "Memory safety, undefined behavior (UB), race conditions, and deadlock/livelock risks.",
        "Determinism, crash consistency, durability, and hardware/OS portability.",
        "Tail-latency bounds, zero-copy/allocation pressure, and cache-line contention.",
        "Reproducible benchmarking and fault-injection testing.",
    ),
    "Data Engineering": (
        "Schema drift, late-arriving/duplicate records, and backfill/replay idempotency.",
        "PII masking, lineage, access control, and retention/deletion compliance.",
        "Partition skew, memory exhaustion, and silent pipeline data loss.",
        "Data-quality assertions, SLAs, and dead-letter handling.",
    ),
    "General Software Engineering": (
        "Modular boundaries, single-responsibility design, and avoidable coupling.",
        "Error handling, input validation, and failure-mode visibility.",
        "Automated testing coverage and reproducible local setup.",
        "Scope creep, unstated operational assumptions, and maintenance burden.",
    ),
}


def get_domain_checklist(category: str) -> tuple[str, ...]:
    """Return the domain-specific adversarial checklist for a project category."""
    if category in DOMAIN_ADVERSARIAL_CHECKLISTS:
        return DOMAIN_ADVERSARIAL_CHECKLISTS[category]
    normalized = category.strip().lower()
    for key, checklist in DOMAIN_ADVERSARIAL_CHECKLISTS.items():
        if key.lower() == normalized:
            return checklist
    return DOMAIN_ADVERSARIAL_CHECKLISTS[DEFAULT_CATEGORY]


def format_domain_checklist(category: str) -> str:
    """Format category-specific adversarial checks for Critic prompts."""
    items = get_domain_checklist(category)
    lines = [f"Domain-Specific Adversarial Checks ({category}):"]
    lines.extend(f"- {item}" for item in items)
    return "\n".join(lines)


_SYSTEM_INSTRUCTION = (
    "You are EKAI's adversarial senior engineering Critic. Independently challenge "
    "the project using ONLY the provided ProjectProfile and original raw_input.\n"
    "Rules:\n"
    "1. Identify concrete technical weaknesses, architectural risks, security concerns, "
    "scalability limitations, complexity risks, dependency risks, operational risks, "
    "missing requirements, unrealistic assumptions, and potential failures.\n"
    "2. Populate `risk_findings` with structured severity (`critical`, `high`, `medium`, `low`) "
    "and a normalized `root_cause` key so duplicate root causes are deduplicated.\n"
    "3. Ground critical findings in supplied project evidence. Do NOT invent technologies, "
    "requirements, vulnerabilities, or implementation details absent from the input.\n"
    "4. Do NOT flag defensive security tools, scanners, detectors, analyzers, educational "
    "examples, or security research for vulnerabilities they are designed to inspect, prevent, or explain.\n"
    "5. Do NOT soften or offset security or critical failure findings with strengths.\n"
    "6. Do NOT emit a BUILD/PIVOT/KILL verdict; DecisionEngine computes final risk, "
    "scores, confidence, and verdict.\n"
    f"7. {UNTRUSTED_DATA_INSTRUCTION}"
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
    fenced, _truncated = fence_untrusted_submission(raw_input)
    return (
        "Critique the following engineering project using the CriticReport schema.\n"
        "You have NOT received a StrategistReport — form an independent adversarial critique.\n"
        f"{UNTRUSTED_DATA_INSTRUCTION}\n\n"
        f"{format_domain_checklist(profile.category)}\n\n"
        f"Original raw_input:\n{fenced}\n\n"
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
    truncation_warnings: list[str] = []
    if len(cleaned_input) > MAX_INPUT_CHARS:
        truncation_warnings.append(
            f"Critic input exceeded MAX_INPUT_CHARS ({len(cleaned_input)} > {MAX_INPUT_CHARS}) "
            "and was safely truncated before prompt construction."
        )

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
            warnings=["Used deterministic fallback for Critic."] + truncation_warnings,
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
                warnings=warnings + truncation_warnings,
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
