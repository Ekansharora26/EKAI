"""Deterministic Decision Intelligence builder for EKAI Phase 3.4.

Synthesizes structured, explainable DecisionRationale from existing evaluation
artifacts without modifying scores, weights, thresholds, risk, confidence, or
verdicts. Never fabricates evidence, costs, timelines, or capabilities.
"""

from __future__ import annotations

import re
from typing import Literal

from ekai_core.modules.risk_rules import (
    collect_critical_blockers,
    has_critical_blocker_finding,
)
from ekai_core.modules.text_utils import dedupe_preserve_order
from ekai_core.schemas import (
    ConsistencyFinding,
    CriticReport,
    DecisionRationale,
    ProjectProfile,
    StrategicAlternative,
    StrategistReport,
)

MaturityStage = Literal[
    "underspecified",
    "concept",
    "scoped_idea",
    "prototype_or_project",
]
ViabilityQuadrant = Literal[
    "viable_and_feasible",
    "feasible_low_viability",
    "valuable_unproven",
    "weak_both",
]


_dedupe = dedupe_preserve_order


def classify_verdict_rule(
    *,
    verdict: Literal["BUILD", "PIVOT", "KILL"],
    overall_score: int,
    technical_feasibility: int,
    practical_usefulness: int,
    innovation: int,
    overall_risk_score: int,
    completeness_score: int,
    stated_facts_count: int,
    explicit_scope: bool,
    is_commodity_clone: bool,
    has_critical_blocker: bool = False,
) -> str:
    """Identify the exact DecisionEngine rule branch that produced the verdict."""
    has_sufficient_evidence = completeness_score >= 50 and (
        stated_facts_count >= 3 or explicit_scope
    )

    if verdict == "KILL":
        if overall_risk_score >= 85:
            return "kill_critical_risk"
        if technical_feasibility < 30:
            return "kill_low_feasibility"
        if practical_usefulness < 30:
            return "kill_low_usefulness"
        if overall_score < 45 and has_sufficient_evidence:
            return "kill_evidenced_low_score"
        if is_commodity_clone and has_sufficient_evidence and innovation < 35 and practical_usefulness < 40:
            return "kill_commodity_clone"
        return "kill_guardrail"

    if verdict == "BUILD":
        if 70 <= overall_score <= 74:
            return "build_narrow_margin"
        return "build_all_criteria_met"

    # PIVOT branches
    if has_critical_blocker:
        return "pivot_blocked_by_critical_finding"
    if not has_sufficient_evidence:
        return "pivot_insufficient_evidence"
    if (
        overall_score >= 65
        and overall_score < 70
        and technical_feasibility >= 55
        and practical_usefulness >= 55
        and overall_risk_score < 75
    ):
        return "pivot_near_build_threshold"
    if overall_risk_score >= 75:
        return "pivot_high_risk"
    return "pivot_below_build_criteria"


def classify_maturity_stage(profile: ProjectProfile) -> MaturityStage:
    """Classify project maturity deterministically from existing profile signals."""
    if not profile.is_coherent or profile.completeness_score < 35:
        return "underspecified"
    if profile.mode == "project" and profile.completeness_score >= 50:
        return "prototype_or_project"
    if profile.explicit_scope and profile.completeness_score >= 60:
        return "scoped_idea"
    return "concept"


def classify_viability_quadrant(
    technical_feasibility: int,
    practical_usefulness: int,
) -> ViabilityQuadrant:
    """Separate technical feasibility from practical/business viability."""
    feasible = technical_feasibility >= 55
    viable = practical_usefulness >= 55
    if feasible and viable:
        return "viable_and_feasible"
    if feasible:
        return "feasible_low_viability"
    if viable:
        return "valuable_unproven"
    return "weak_both"


def _compute_flip_conditions(
    *,
    verdict: Literal["BUILD", "PIVOT", "KILL"],
    verdict_rule: str = "",
    overall_score: int,
    technical_feasibility: int,
    practical_usefulness: int,
    innovation: int,
    overall_risk_score: int,
    completeness_score: int,
    stated_facts_count: int,
    explicit_scope: bool,
    is_commodity_clone: bool,
    critical_blockers: list[str],
) -> list[str]:
    conditions: list[str] = []
    has_sufficient_evidence = completeness_score >= 50 and (
        stated_facts_count >= 3 or explicit_scope
    )

    if verdict == "PIVOT" and verdict_rule == "pivot_blocked_by_critical_finding":
        conditions.append(
            "To reach BUILD: resolve all unresolved critical security/failure blocker(s) first."
        )
    if verdict == "PIVOT":
        if overall_score < 70:
            gap = 70 - overall_score
            conditions.append(
                f"To reach BUILD: increase overall_score by +{gap} (from {overall_score} to >= 70)."
            )
        if technical_feasibility < 55:
            gap = 55 - technical_feasibility
            conditions.append(
                f"To reach BUILD: increase technical_feasibility by +{gap} (from {technical_feasibility} to >= 55)."
            )
        if practical_usefulness < 55:
            gap = 55 - practical_usefulness
            conditions.append(
                f"To reach BUILD: increase practical_usefulness by +{gap} (from {practical_usefulness} to >= 55)."
            )
        if overall_risk_score >= 75:
            delta = overall_risk_score - 74
            conditions.append(
                f"To reach BUILD: reduce overall_risk_score by -{delta} (from {overall_risk_score} to < 75)."
            )
        if not has_sufficient_evidence:
            conditions.append(
                "Provide clearer scope, target users, and architecture details to reach sufficient evidence "
                "(completeness >= 50 and either >= 3 stated facts or explicit scope)."
            )
        if not conditions:
            conditions.append(
                "Exact flip condition cannot be isolated from available evidence; reassess after clarifying project details."
            )
        return conditions

    if verdict == "KILL":
        if overall_risk_score >= 85:
            delta = overall_risk_score - 84
            conditions.append(
                f"To reconsider as PIVOT: reduce overall_risk_score by -{delta} (from {overall_risk_score} to < 85)."
            )
        if technical_feasibility < 30:
            gap = 30 - technical_feasibility
            conditions.append(
                f"To reconsider as PIVOT: raise technical_feasibility by +{gap} (from {technical_feasibility} to >= 30)."
            )
        if practical_usefulness < 30:
            gap = 30 - practical_usefulness
            conditions.append(
                f"To reconsider as PIVOT: raise practical_usefulness by +{gap} (from {practical_usefulness} to >= 30)."
            )
        if overall_score < 45 and has_sufficient_evidence:
            gap = 45 - overall_score
            conditions.append(
                f"To reconsider as PIVOT: raise overall_score by +{gap} (from {overall_score} to >= 45)."
            )
        if is_commodity_clone and has_sufficient_evidence and innovation < 35 and practical_usefulness < 40:
            conditions.append(
                "To reconsider as PIVOT: differentiate beyond a generic wrapper "
                "(innovation >= 35 or practical_usefulness >= 40)."
            )
        if critical_blockers:
            conditions.append(
                f"Resolve all {len(critical_blockers)} critical blocker(s) before any re-evaluation."
            )
        return conditions

    # BUILD: report decision margins so fragile BUILD verdicts are transparent.
    score_margin = overall_score - 70
    feas_margin = technical_feasibility - 55
    useful_margin = practical_usefulness - 55
    risk_margin = 74 - overall_risk_score
    conditions.append(
        f"Verdict drops from BUILD to PIVOT if overall_score falls by {score_margin + 1}+ (margin={score_margin} above 70)."
    )
    conditions.append(
        f"Verdict drops to PIVOT if overall_risk_score rises by {risk_margin + 1}+ (margin={risk_margin} below 75)."
    )
    if feas_margin <= 10 or useful_margin <= 10:
        conditions.append(
            f"Narrow criterion margin: feasibility margin={feas_margin}, usefulness margin={useful_margin} above 55."
        )
    return conditions


def build_strategic_alternatives(
    *,
    profile: ProjectProfile,
    verdict: Literal["BUILD", "PIVOT", "KILL"],
    verdict_rule: str,
    overall_score: int,
    feas: int,
    useful: int,
    innov: int,
    risk: int,
    comp_raw: int,
    res_raw: int,
    blockers: list[str],
    is_commodity_clone: bool,
) -> list[StrategicAlternative]:
    """Build grounded, non-generic strategic alternatives comparing trade-offs."""
    alts: list[StrategicAlternative] = []
    grounding_base = [
        f"overall_score={overall_score}",
        f"feasibility={feas}",
        f"usefulness={useful}",
        f"risk={risk}",
        f"raw_complexity={comp_raw}",
        f"raw_resources={res_raw}",
    ]

    if verdict == "BUILD":
        prefer_phased = verdict_rule == "build_narrow_margin" or risk >= 30 or comp_raw >= 50
        alts.append(
            StrategicAlternative(
                strategy_type="phased_implementation",
                title="Phased MVP Implementation",
                expected_benefit=f"Captures core utility ({useful}/100) while verifying assumptions before full investment.",
                technical_complexity=f"Lower initial complexity than full raw burden ({comp_raw}/100).",
                resource_implications=f"Stages current resource burden ({res_raw}/100) behind measurable checkpoints.",
                risk_exposure=f"Contains current risk ({risk}/100) to a narrow initial slice.",
                feasibility_viability_impact="Preserves feasibility while validating practical usefulness incrementally.",
                gained="Early risk reduction and verified user feedback before scaling scope.",
                sacrificed="Delays secondary features and full-system integration.",
                grounded_in=grounding_base + [f"verdict_rule={verdict_rule}"],
                recommended=prefer_phased,
            )
        )
        alts.append(
            StrategicAlternative(
                strategy_type="full_implementation",
                title="Full Scoped Implementation",
                expected_benefit=f"Delivers complete described scope targeting usefulness={useful}/100.",
                technical_complexity=f"Takes on full raw complexity burden ({comp_raw}/100) upfront.",
                resource_implications=f"Commits full raw resource burden ({res_raw}/100) immediately.",
                risk_exposure=f"Exposes the entire build to current risk ({risk}/100) at once.",
                feasibility_viability_impact=f"Relies on feasibility={feas}/100 holding across all components.",
                gained="Single unified delivery without staging overhead.",
                sacrificed="Flexibility to adjust scope cheaply if risks or assumptions fail.",
                grounded_in=grounding_base,
                recommended=not prefer_phased,
            )
        )
    elif verdict == "PIVOT":
        if verdict_rule == "pivot_insufficient_evidence":
            alts.append(
                StrategicAlternative(
                    strategy_type="discovery_first",
                    title="Discovery & Specification First",
                    expected_benefit="Closes critical information gaps before committing engineering effort.",
                    technical_complexity="Minimal technical commitment while clarifying architecture.",
                    resource_implications="Avoids wasting effort on unverified assumptions.",
                    risk_exposure=f"Prevents amplifying current risk ({risk}/100) from underspecified scope.",
                    feasibility_viability_impact="Establishes reliable evidence for both feasibility and usefulness.",
                    gained="Clear target users, concrete stack, and defensible scope.",
                    sacrificed="Immediate feature implementation velocity.",
                    grounded_in=grounding_base + [f"completeness={profile.completeness_score}"],
                    recommended=True,
                )
            )
        alts.append(
            StrategicAlternative(
                strategy_type="scope_reduction",
                title="Scope-Reduced Narrow MVP",
                expected_benefit="Preserves highest-value core workflow while removing lower-priority features.",
                technical_complexity=f"Targets reduction from raw complexity={comp_raw}/100.",
                resource_implications=f"Reduces raw resource exposure ({res_raw}/100) by deferring optional integrations.",
                risk_exposure=f"Lowers surface area driving risk ({risk}/100).",
                feasibility_viability_impact="Improves feasibility and cost favorability; focuses practical value.",
                gained="Faster path to crossing BUILD gates with lower operational burden.",
                sacrificed="Breadth of features and secondary user segments.",
                grounded_in=grounding_base + (["commodity_clone=True"] if is_commodity_clone else []),
                recommended=(verdict_rule != "pivot_insufficient_evidence" and (comp_raw >= res_raw or comp_raw >= 50)),
            )
        )
        alts.append(
            StrategicAlternative(
                strategy_type="technical_redesign",
                title="Technical Redesign / Re-Architecture",
                expected_benefit="Addresses architectural, security, or contradiction weaknesses at the root.",
                technical_complexity=f"May temporarily increase design effort beyond raw complexity={comp_raw}/100.",
                resource_implications=f"Requires targeted engineering focus within resource burden ({res_raw}/100).",
                risk_exposure=f"Directly targets drivers of risk={risk}/100 and any unresolved contradictions.",
                feasibility_viability_impact=f"Aims to raise feasibility (currently {feas}/100) and remove structural blockers.",
                gained="Sound architectural foundation suitable for future scaling.",
                sacrificed="Short-term speed compared with incremental patching.",
                grounded_in=grounding_base + [f"contradictions={len(profile.contradictions)}"],
                recommended=(verdict_rule != "pivot_insufficient_evidence" and not (comp_raw >= res_raw or comp_raw >= 50)),
            )
        )
    else:  # KILL
        alts.append(
            StrategicAlternative(
                strategy_type="abandon_or_replace",
                title="Stop / Replace Current Approach",
                expected_benefit="Prevents sunk-cost investment in a blocked or unviable design.",
                technical_complexity="Eliminates ongoing implementation burden.",
                resource_implications=f"Preserves resources that would be consumed by raw burden={res_raw}/100.",
                risk_exposure=f"Avoids exposing users/systems to current critical risk ({risk}/100).",
                feasibility_viability_impact="Redirects effort toward viable engineering alternatives.",
                gained="Immediate risk avoidance and preserved engineering capacity.",
                sacrificed="Current concept/design as written unless redesigned from first principles.",
                grounded_in=grounding_base + [f"blockers={len(blockers)}"],
                recommended=True,
            )
        )
        alts.append(
            StrategicAlternative(
                strategy_type="technical_redesign",
                title="Evidence-Based Reconsideration After Redesign",
                expected_benefit="Re-opens evaluation ONLY after all blocking security/feasibility defects are eliminated.",
                technical_complexity=f"Substantial redesign required beyond current raw complexity={comp_raw}/100.",
                resource_implications=f"Requires fresh resource justification relative to raw burden={res_raw}/100.",
                risk_exposure=f"Must reduce risk from {risk}/100 below the KILL threshold (< 85).",
                feasibility_viability_impact=f"Requires demonstrating feasibility>=30, usefulness>=30, and resolved blockers.",
                gained="Potential path to salvage underlying domain value under a safe design.",
                sacrificed="Cannot proceed with ordinary feature execution under current evidence.",
                grounded_in=grounding_base + [f"verdict_rule={verdict_rule}"],
                recommended=False,
            )
        )

    if res_raw >= 60:
        alts.append(
            StrategicAlternative(
                strategy_type="resource_adjustment",
                title="Resource / Infrastructure Adjustment",
                expected_benefit="Replaces heavy infrastructure or licensing assumptions with leaner tooling.",
                technical_complexity="Modest migration/adapter effort.",
                resource_implications=f"Directly targets high raw resource burden ({res_raw}/100).",
                risk_exposure="Reduces budget, dependency, and operational failure risk.",
                feasibility_viability_impact="Improves normalized resource favorability without removing core utility.",
                gained="More sustainable operational profile.",
                sacrificed="May trade peak throughput or turnkey managed features.",
                grounded_in=[f"raw_resources={res_raw}"],
                recommended=False,
            )
        )

    return alts


def validate_decision_consistency(
    *,
    profile: ProjectProfile,
    verdict: Literal["BUILD", "PIVOT", "KILL"],
    rationale: DecisionRationale,
    overall_score: int,
    feas: int,
    useful: int,
    innov: int,
    risk: int,
    explicit_scope: bool,
    is_commodity_clone: bool,
) -> list[ConsistencyFinding]:
    """Deterministically check DecisionRationale for internal contradictions."""
    findings: list[ConsistencyFinding] = []
    has_sufficient_evidence = profile.completeness_score >= 50 and (
        len(profile.stated_facts) >= 3 or explicit_scope
    )

    # 1. Verdict conflicts with machine-readable verdict_rule prefix
    expected_prefix = f"{verdict.lower()}_"
    if not rationale.verdict_rule.startswith(expected_prefix):
        findings.append(
            ConsistencyFinding(
                code="verdict_rule_mismatch",
                severity="critical",
                message=(
                    f"Verdict '{verdict}' conflicts with verdict_rule '{rationale.verdict_rule}' "
                    f"(expected prefix '{expected_prefix}')."
                ),
                field_path="verdict_rule",
            )
        )

    # 2. BUILD verdict accompanied by unresolved critical blockers or hard FAIL thresholds
    if verdict == "BUILD":
        has_critical_blocker = any(
            b.strip().upper().startswith("[CRITICAL/") for b in rationale.critical_blockers
        )
        if has_critical_blocker or risk >= 85 or feas < 30 or useful < 30:
            findings.append(
                ConsistencyFinding(
                    code="build_with_critical_blocker",
                    severity="critical",
                    message=(
                        f"BUILD verdict conflicts with unresolved critical blocker(s) "
                        f"or hard KILL threshold (risk={risk}, feas={feas}, useful={useful})."
                    ),
                    field_path="critical_blockers",
                )
            )

    # 3. KILL verdict without a qualifying KILL condition
    if verdict == "KILL":
        valid_kill = (
            risk >= 85
            or feas < 30
            or useful < 30
            or (overall_score < 45 and has_sufficient_evidence)
            or (is_commodity_clone and has_sufficient_evidence and innov < 35 and useful < 40)
        )
        if not valid_kill:
            findings.append(
                ConsistencyFinding(
                    code="kill_without_qualifying_condition",
                    severity="critical",
                    message=(
                        f"KILL verdict has no qualifying KILL condition "
                        f"(overall={overall_score}, feas={feas}, useful={useful}, risk={risk}, "
                        f"sufficient_evidence={has_sufficient_evidence})."
                    ),
                    field_path="verdict",
                )
            )

    # 4. Supporting evidence contradicting the verdict
    if verdict == "BUILD" and any(
        token in item.lower()
        for item in rationale.supporting_evidence
        for token in ("critical vulnerability", "sql injection", "unviable", "plaintext credentials")
    ):
        findings.append(
            ConsistencyFinding(
                code="supporting_evidence_contradicts_verdict",
                severity="warning",
                message="BUILD supporting_evidence references a severe defect or unviable phrasing.",
                field_path="supporting_evidence",
            )
        )
    if verdict == "KILL" and rationale.supporting_evidence and not rationale.opposing_evidence and not rationale.critical_blockers:
        findings.append(
            ConsistencyFinding(
                code="supporting_evidence_contradicts_verdict",
                severity="warning",
                message="KILL verdict lists supporting_evidence without any opposing_evidence or critical_blockers.",
                field_path="supporting_evidence",
            )
        )

    # 5. Recommendation contradicting identified risks / KILL verdict
    if verdict == "KILL" and any(
        alt.recommended and alt.strategy_type in {"full_implementation", "phased_implementation"}
        for alt in rationale.structured_alternatives
    ):
        findings.append(
            ConsistencyFinding(
                code="recommendation_conflicts_with_risk",
                severity="critical",
                message="KILL verdict recommends ordinary implementation strategy.",
                field_path="structured_alternatives",
            )
        )

    # 6. Resolved uncertainty still appearing as a critical blocker
    for blocker in rationale.critical_blockers:
        stripped = re.sub(r"^\[[a-z]+/[a-z_]+\]\s*", "", blocker.strip(), flags=re.IGNORECASE)
        b_norm = re.sub(r"\s+", " ", stripped).strip().lower()
        if len(b_norm) >= 4:
            resolved_re = re.compile(
                rf"\b(?:resolved|fixed)\s+{re.escape(b_norm)}(?![a-z0-9_])",
                re.IGNORECASE,
            )
            if any(resolved_re.search(s) for s in rationale.supporting_evidence):
                findings.append(
                    ConsistencyFinding(
                        code="resolved_uncertainty_still_blocker",
                        severity="warning",
                        message=f"Blocker '{blocker}' is marked resolved in supporting_evidence.",
                        field_path="critical_blockers",
                    )
                )

    # 7. Trade-offs / alternatives consistency
    if rationale.structured_alternatives:
        if not any(alt.recommended for alt in rationale.structured_alternatives):
            findings.append(
                ConsistencyFinding(
                    code="trade_off_inconsistent_with_alternative",
                    severity="warning",
                    message="structured_alternatives exist but none is marked recommended.",
                    field_path="structured_alternatives",
                )
            )
        if not rationale.trade_offs:
            findings.append(
                ConsistencyFinding(
                    code="trade_off_inconsistent_with_alternative",
                    severity="warning",
                    message="structured_alternatives exist but trade_offs list is empty.",
                    field_path="trade_offs",
                )
            )

    # 8. Invalid or unreachable flip conditions
    if verdict == "BUILD" and any(
        "to reach build:" in c.lower() for c in rationale.conditions_to_change_verdict
    ):
        findings.append(
            ConsistencyFinding(
                code="invalid_or_unreachable_flip_condition",
                severity="warning",
                message="BUILD verdict lists a flip condition phrased as 'To reach BUILD:'.",
                field_path="conditions_to_change_verdict",
            )
        )
    if verdict == "PIVOT" and overall_score < 70 and not any(
        "overall_score" in c and ">= 70" in c for c in rationale.conditions_to_change_verdict
    ):
        findings.append(
            ConsistencyFinding(
                code="invalid_or_unreachable_flip_condition",
                severity="warning",
                message=f"PIVOT verdict (overall={overall_score}) omits the required overall_score >= 70 flip condition.",
                field_path="conditions_to_change_verdict",
            )
        )

    # 9. Technical feasibility confused with practical/business viability
    expected_quadrant = classify_viability_quadrant(feas, useful)
    if rationale.viability_quadrant != expected_quadrant:
        findings.append(
            ConsistencyFinding(
                code="feasibility_viability_confusion",
                severity="warning",
                message=(
                    f"viability_quadrant '{rationale.viability_quadrant}' disagrees with "
                    f"expected '{expected_quadrant}' (feas={feas}, useful={useful})."
                ),
                field_path="viability_quadrant",
            )
        )

    # 10. Contradiction findings ignored in the rationale
    non_empty_contras = [c.strip() for c in profile.contradictions if c.strip()]
    if non_empty_contras:
        combined_text = " ".join(rationale.opposing_evidence + rationale.key_uncertainties).lower()
        if not any(c.lower() in combined_text for c in non_empty_contras):
            findings.append(
                ConsistencyFinding(
                    code="ignored_contradictions",
                    severity="warning",
                    message="Input contradictions exist on ProjectProfile but are omitted from rationale evidence/uncertainties.",
                    field_path="opposing_evidence",
                )
            )

    return findings


def build_decision_rationale(
    *,
    profile: ProjectProfile,
    strategist: StrategistReport,
    critic: CriticReport,
    verdict: Literal["BUILD", "PIVOT", "KILL"],
    overall_score: int,
    scores: dict[str, int],
    cost_adjustments: dict[str, dict[str, int]],
    explicit_scope: bool,
    is_commodity_clone: bool,
    has_critical_blocker: bool | None = None,
) -> DecisionRationale:
    """Build structured, evidence-grounded DecisionRationale without altering scores/verdicts."""
    feas = scores["technical_feasibility"]
    useful = scores["practical_usefulness"]
    innov = scores["innovation"]
    risk = critic.overall_risk_score
    comp_raw = cost_adjustments["implementation_complexity"]["raw_cost"]
    res_raw = cost_adjustments["resource_requirements"]["raw_cost"]

    resolved_has_blocker = (
        has_critical_blocker_finding(critic)
        if has_critical_blocker is None
        else has_critical_blocker
    )
    verdict_rule = classify_verdict_rule(
        verdict=verdict,
        overall_score=overall_score,
        technical_feasibility=feas,
        practical_usefulness=useful,
        innovation=innov,
        overall_risk_score=risk,
        completeness_score=profile.completeness_score,
        stated_facts_count=len(profile.stated_facts),
        explicit_scope=explicit_scope,
        is_commodity_clone=is_commodity_clone,
        has_critical_blocker=resolved_has_blocker,
    )
    maturity_stage = classify_maturity_stage(profile)
    viability_quadrant = classify_viability_quadrant(feas, useful)

    # Supporting evidence (grounded facts, strengths, strong criteria)
    supporting: list[str] = []
    if feas >= 70:
        supporting.append(f"Technical feasibility is strong ({feas}/100).")
    if useful >= 70:
        supporting.append(f"Practical usefulness is strong ({useful}/100).")
    if innov >= 70:
        supporting.append(f"Innovation shows clear differentiation ({innov}/100).")
    supporting.extend(profile.stated_facts[:3])
    supporting.extend(critic.strengths[:3])
    supporting = _dedupe(supporting)

    # Opposing evidence (weak criteria, contradictions, notable non-critical risks)
    opposing: list[str] = []
    if feas < 55:
        opposing.append(f"Technical feasibility is below the BUILD threshold ({feas}/100 < 55).")
    if useful < 55:
        opposing.append(f"Practical usefulness is below the BUILD threshold ({useful}/100 < 55).")
    if innov < 40:
        opposing.append(f"Innovation is low ({innov}/100), indicating limited differentiation.")
    if comp_raw >= 60:
        opposing.append(f"Raw implementation complexity burden is high ({comp_raw}/100).")
    if res_raw >= 60:
        opposing.append(f"Raw resource burden is high ({res_raw}/100).")
    opposing.extend(profile.contradictions)
    opposing = _dedupe(opposing)

    # Critical blockers (structured + legacy critical security/failure risks & hard guardrails)
    blockers: list[str] = collect_critical_blockers(critic)
    if risk >= 85 and not blockers:
        blockers.append(f"Aggregate risk score ({risk}/100) exceeds the KILL threshold (>= 85).")
    if feas < 30:
        blockers.append(f"Technical feasibility ({feas}/100) is below the hard viability floor (30).")
    if useful < 30:
        blockers.append(f"Practical usefulness ({useful}/100) is below the hard viability floor (30).")
    blockers = _dedupe(blockers)

    # Key uncertainties (missing info, ambiguities, contradictions)
    uncertainties = _dedupe(
        list(profile.missing_information[:4])
        + list(profile.ambiguities[:2])
        + ([f"Unresolved contradiction: {c}" for c in profile.contradictions[:2]])
    )

    flip_conditions = _compute_flip_conditions(
        verdict=verdict,
        verdict_rule=verdict_rule,
        overall_score=overall_score,
        technical_feasibility=feas,
        practical_usefulness=useful,
        innovation=innov,
        overall_risk_score=risk,
        completeness_score=profile.completeness_score,
        stated_facts_count=len(profile.stated_facts),
        explicit_scope=explicit_scope,
        is_commodity_clone=is_commodity_clone,
        critical_blockers=blockers,
    )

    # Trade-offs grounded in actual criteria & cost scores
    trade_offs: list[str] = []
    if comp_raw >= 55 or res_raw >= 55:
        trade_offs.append(
            f"Higher engineering burden (complexity={comp_raw}/100, resources={res_raw}/100) "
            f"vs. potential value (usefulness={useful}/100)."
        )
    if risk >= 40 and useful >= 60:
        trade_offs.append(
            f"Strong user utility ({useful}/100) is currently offset by elevated risk ({risk}/100)."
        )
    if feas >= 70 and innov < 50:
        trade_offs.append(
            f"Reliable execution (feasibility={feas}/100) comes with limited differentiation (innovation={innov}/100)."
        )
    if not trade_offs and verdict == "BUILD":
        trade_offs.append(
            f"Balanced execution profile (feasibility={feas}/100, usefulness={useful}/100, risk={risk}/100)."
        )

    # Strategic alternatives (never fabricate timelines/budgets)
    alternatives: list[str] = []
    if verdict == "BUILD" and verdict_rule == "build_narrow_margin":
        alternatives.append(
            "Consider a phased MVP rollout before full commitment because overall_score is near the 70 threshold."
        )
    if comp_raw >= 60 or res_raw >= 60:
        alternatives.append(
            "Scope-reduced alternative: strip non-core features or external infrastructure to lower raw complexity/resource burden."
        )
    if verdict == "PIVOT" and verdict_rule == "pivot_insufficient_evidence":
        alternatives.append(
            "Discovery-first alternative: define target users, concrete stack, and acceptance criteria before building."
        )
    if verdict == "PIVOT" and verdict_rule == "pivot_near_build_threshold":
        alternatives.append(
            "Targeted hardening alternative: resolve the smallest score or risk gap to qualify for BUILD."
        )
    if verdict == "KILL" and blockers:
        alternatives.append(
            "Redesign alternative: address critical security/feasibility blockers in a clean architecture before restarting."
        )
    if is_commodity_clone:
        alternatives.append(
            "Niche-differentiation alternative: narrow to a specific user workflow with measurable technical advantage."
        )

    # Concise comparison explaining why chosen verdict beats the nearest alternative
    if verdict == "BUILD":
        why = (
            f"BUILD is preferred over PIVOT because all BUILD gates pass "
            f"(overall={overall_score}>=70, feasibility={feas}>=55, usefulness={useful}>=55, risk={risk}<75)."
        )
    elif verdict == "KILL":
        why = (
            f"KILL is preferred over PIVOT under rule '{verdict_rule}' "
            f"(overall={overall_score}, feasibility={feas}, usefulness={useful}, risk={risk}) "
            f"because blocking defects or evidenced low viability exceed salvageable PIVOT bounds."
        )
    else:
        why = (
            f"PIVOT is preferred over BUILD because BUILD gates are not all met "
            f"(overall={overall_score}, risk={risk}), and over KILL because no unconditional "
            f"KILL guardrail triggered under available evidence."
        )

    structured_alts = build_strategic_alternatives(
        profile=profile,
        verdict=verdict,
        verdict_rule=verdict_rule,
        overall_score=overall_score,
        feas=feas,
        useful=useful,
        innov=innov,
        risk=risk,
        comp_raw=comp_raw,
        res_raw=res_raw,
        blockers=blockers,
        is_commodity_clone=is_commodity_clone,
    )

    rationale = DecisionRationale(
        verdict_rule=verdict_rule,
        maturity_stage=maturity_stage,
        viability_quadrant=viability_quadrant,
        supporting_evidence=supporting,
        opposing_evidence=opposing,
        critical_blockers=blockers,
        key_uncertainties=uncertainties,
        conditions_to_change_verdict=flip_conditions,
        trade_offs=trade_offs,
        strategic_alternatives=alternatives,
        why_preferred_over_alternative=why,
        structured_alternatives=structured_alts,
    )

    # Fail-safe consistency validation: never crash evaluation or hide findings.
    try:
        consistency_findings = validate_decision_consistency(
            profile=profile,
            verdict=verdict,
            rationale=rationale,
            overall_score=overall_score,
            feas=feas,
            useful=useful,
            innov=innov,
            risk=risk,
            explicit_scope=explicit_scope,
            is_commodity_clone=is_commodity_clone,
        )
    except Exception as exc:  # pragma: no cover - defensive fail-safe
        consistency_findings = [
            ConsistencyFinding(
                code="consistency_check_error",
                severity="warning",
                message=f"Consistency validation encountered an error ({type(exc).__name__}).",
                field_path="decision_rationale",
            )
        ]

    is_consistent = not any(f.severity == "critical" for f in consistency_findings)
    return rationale.model_copy(
        update={
            "consistency_findings": consistency_findings,
            "is_consistent": is_consistent,
        }
    )
