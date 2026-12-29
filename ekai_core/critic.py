"""Compatibility adapter for Project Critique workflow."""

from __future__ import annotations

from ekai_core.modules.fallback_baseline import critique_project_baseline


def critique_project(
    description: str,
) -> tuple[int, int, int, int, int, str, list[str], list[str], list[str]]:
    """Critique a project description using the v2 deterministic baseline & DecisionEngine.

    Preserves the legacy 9-tuple signature for app.py compatibility:
    (overall, code_quality, architecture, ml_depth, documentation,
     confidence, strengths, weaknesses, suggestions).

    Note: In the legacy UI (`app.py`), the 4th and 5th metric slots are labeled
    "ML Depth" and "Documentation". This Phase 2.3 compatibility adapter maps
    `strategist.innovation.score` (domain depth) and `profile.completeness_score`
    into those slots without penalizing non-ML projects; the UI labels will be
    aligned with v2 schemas in Phase 2.6.
    """
    result = critique_project_baseline(description)
    overall = result.decision.overall_score
    code_quality = result.strategist.technical_feasibility.score
    architecture = result.strategist.scalability.score
    domain_depth = result.strategist.innovation.score
    documentation = result.profile.completeness_score
    confidence = result.decision.confidence

    strengths = list(result.critic.strengths)
    weaknesses = list(
        result.critic.technical_weaknesses
        + result.critic.architectural_risks
        + result.critic.security_concerns
    )
    suggestions = list(result.critic.strategic_improvements)
    return (
        overall,
        code_quality,
        architecture,
        domain_depth,
        documentation,
        confidence,
        strengths,
        weaknesses,
        suggestions,
    )
