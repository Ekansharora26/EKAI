"""Compatibility adapter for Idea Evaluation workflow."""

from __future__ import annotations

from ekai_core.modules.fallback_baseline import evaluate_idea_baseline

_VERDICT_DISPLAY = {
    "BUILD": "BUILD ✅",
    "PIVOT": "PIVOT ⚠️",
    "KILL": "KILL ❌",
}


def evaluate_idea(text: str) -> tuple[str, int, int, int, list[str], list[str]]:
    """Evaluate a project idea using the v2 deterministic baseline & DecisionEngine.

    Preserves the legacy 6-tuple signature for app.py compatibility:
    (verdict, viability, differentiation, resume_impact, do_next, avoid).
    """
    result = evaluate_idea_baseline(text)
    verdict = _VERDICT_DISPLAY[result.decision.verdict]
    viability = result.strategist.technical_feasibility.score
    differentiation = result.strategist.innovation.score
    resume_impact = result.strategist.practical_usefulness.score
    do_next = list(result.strategist.recommended_next_steps)
    avoid = list(result.strategist.anti_patterns)
    return verdict, viability, differentiation, resume_impact, do_next, avoid
