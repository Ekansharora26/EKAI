"""Deterministic, traceable Roadmap Generator for EKAI v2.0.

Translates (ProjectProfile, StrategistReport, CriticReport, DecisionSummary)
into a verdict-appropriate, dependency-validated Roadmap without LLM calls or
fabricated timelines/budgets.
"""

from __future__ import annotations

from collections import deque

from ekai_core.modules.text_utils import dedupe_preserve_order
from ekai_core.schemas import (
    CriticReport,
    DecisionSummary,
    MilestoneDependency,
    MilestoneSource,
    ModuleExecutionResult,
    ProjectProfile,
    Roadmap,
    RoadmapMilestone,
    StrategistReport,
)


def validate_roadmap_dag(milestones: list[RoadmapMilestone]) -> None:
    """Validate milestone IDs and dependencies form a valid DAG (Kahn's algorithm).

    Raises ValueError on duplicate IDs, unknown dependency IDs, self-dependencies,
    or dependency cycles.
    """
    ids: list[str] = []
    seen: set[str] = set()
    for m in milestones:
        if m.id in seen:
            raise ValueError(f"Duplicate milestone ID detected: '{m.id}'.")
        seen.add(m.id)
        ids.append(m.id)

    in_degree: dict[str, int] = {mid: 0 for mid in ids}
    adjacency: dict[str, list[str]] = {mid: [] for mid in ids}

    for m in milestones:
        for dep in m.dependencies:
            if dep.milestone_id == m.id:
                raise ValueError(f"Self-dependency detected on milestone '{m.id}'.")
            if dep.milestone_id not in seen:
                raise ValueError(
                    f"Milestone '{m.id}' depends on unknown milestone '{dep.milestone_id}'."
                )
            adjacency[dep.milestone_id].append(m.id)
            in_degree[m.id] += 1

    queue = deque(mid for mid in ids if in_degree[mid] == 0)
    visited = 0
    while queue:
        current = queue.popleft()
        visited += 1
        for neighbor in adjacency[current]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    if visited != len(ids):
        raise ValueError("Circular dependency detected in roadmap milestones.")


_dedupe = dedupe_preserve_order


def _high_risk_sources_and_mitigations(critic: CriticReport) -> tuple[list[MilestoneSource], list[str]]:
    sources: list[MilestoneSource] = []
    mitigations: list[str] = []

    for idx, rf in enumerate(critic.risk_findings):
        if rf.severity in {"critical", "high"} or rf.category in {"security", "failure"}:
            sources.append(
                MilestoneSource(
                    source_type="critic",
                    source_field=f"risk_findings[{idx}]",
                    detail=rf.description,
                )
            )
            mitigations.append(f"[{rf.severity.upper()}/{rf.category}] {rf.description}")

    for idx, sec in enumerate(critic.security_concerns):
        sources.append(
            MilestoneSource(
                source_type="critic",
                source_field=f"security_concerns[{idx}]",
                detail=sec,
            )
        )
        mitigations.append(f"[SECURITY] {sec}")

    for idx, fail in enumerate(critic.potential_failures):
        sources.append(
            MilestoneSource(
                source_type="critic",
                source_field=f"potential_failures[{idx}]",
                detail=fail,
            )
        )
        mitigations.append(f"[FAILURE] {fail}")

    return sources, _dedupe(mitigations)


def _build_legacy_fields(
    profile: ProjectProfile,
    strategist: StrategistReport,
    critic: CriticReport,
    decision: DecisionSummary,
    milestones: list[RoadmapMilestone],
    testing_items: list[str],
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    tech_stack = _dedupe(list(profile.technologies)) if decision.verdict != "KILL" else []
    dev_milestones = [f"{m.id}: {m.title} — {m.objective}" for m in milestones]

    stages: list[str] = []
    if any(m.phase == "short_term" for m in milestones):
        short_titles = [m.id for m in milestones if m.phase == "short_term"]
        stages.append(f"Short-term ({', '.join(short_titles)})")
    if any(m.phase == "long_term" for m in milestones):
        long_titles = [m.id for m in milestones if m.phase == "long_term"]
        stages.append(f"Long-term ({', '.join(long_titles)})")

    if decision.verdict == "KILL":
        future_improvements: list[str] = []
    else:
        future_improvements = _dedupe(
            list(strategist.strategic_opportunities)
            + list(critic.strategic_improvements[:3])
        )

    return tech_stack, dev_milestones, stages, _dedupe(testing_items), future_improvements


def _build_verdict_roadmap_for_build(
    profile: ProjectProfile,
    strategist: StrategistReport,
    critic: CriticReport,
    decision: DecisionSummary,
) -> Roadmap:
    milestones: list[RoadmapMilestone] = []

    # M1: Lock scope & resolve missing information
    m1_sources: list[MilestoneSource] = [
        MilestoneSource(
            source_type="decision_summary",
            source_field="verdict",
            detail=f"Verdict={decision.verdict}, overall_score={decision.overall_score} ({decision.rating_band}).",
        )
    ]
    for idx, miss in enumerate(profile.missing_information):
        m1_sources.append(
            MilestoneSource(
                source_type="project_profile",
                source_field=f"missing_information[{idx}]",
                detail=miss,
            )
        )
    if not profile.missing_information:
        m1_sources.append(
            MilestoneSource(
                source_type="standard_prerequisite",
                source_field="scope_definition",
                detail="Confirm MVP boundary, interfaces, and acceptance criteria before coding.",
            )
        )
    milestones.append(
        RoadmapMilestone(
            id="M1",
            title="Finalize Scope & Requirements",
            phase="short_term",
            priority="critical",
            effort="low",
            objective="Resolve open specification gaps and lock MVP module contracts.",
            deliverables=_dedupe(list(profile.missing_information) or ["Signed-off MVP scope specification."]),
            dependencies=[],
            acceptance_criteria=["All critical MVP requirements and interfaces are documented."],
            validation_checkpoint="Scope review complete with zero unresolved blockers.",
            sources=m1_sources,
        )
    )

    # M2: Mitigate critical/high security & failure risks
    risk_sources, risk_mitigations = _high_risk_sources_and_mitigations(critic)
    if not risk_sources:
        risk_sources = [
            MilestoneSource(
                source_type="standard_prerequisite",
                source_field="baseline_security_check",
                detail="Verify basic input validation, secret handling, and error boundaries.",
            )
        ]
        risk_mitigations = ["Establish baseline input validation and secret-handling checks."]
    milestones.append(
        RoadmapMilestone(
            id="M2",
            title="Risk & Security Foundations",
            phase="short_term",
            priority="critical",
            effort="medium" if len(risk_mitigations) <= 2 else "high",
            objective="Address critical/high security and failure risks before feature expansion.",
            deliverables=risk_mitigations,
            dependencies=[MilestoneDependency(milestone_id="M1", reason="Scope determines threat surface.")],
            acceptance_criteria=["Each identified high/critical risk has an implemented mitigation or explicit guard."],
            risk_mitigations=risk_mitigations,
            validation_checkpoint="Security and failure-mode controls verified by targeted checks.",
            sources=risk_sources,
        )
    )

    # M3: Core MVP implementation
    m3_sources: list[MilestoneSource] = []
    deliverables: list[str] = []
    for idx, feat in enumerate(profile.core_features):
        m3_sources.append(
            MilestoneSource(source_type="project_profile", source_field=f"core_features[{idx}]", detail=feat)
        )
        deliverables.append(feat)
    if profile.proposed_solution:
        m3_sources.append(
            MilestoneSource(
                source_type="project_profile",
                source_field="proposed_solution",
                detail=profile.proposed_solution,
            )
        )
        if not deliverables:
            deliverables.append(profile.proposed_solution)
    if strategist.recommended_next_steps:
        m3_sources.append(
            MilestoneSource(
                source_type="strategist",
                source_field="recommended_next_steps[0]",
                detail=strategist.recommended_next_steps[0],
            )
        )
        deliverables.append(strategist.recommended_next_steps[0])
    if not m3_sources:
        m3_sources.append(
            MilestoneSource(
                source_type="standard_prerequisite",
                source_field="mvp_implementation",
                detail="Implement core end-to-end user workflow with clean module boundaries.",
            )
        )
        deliverables.append("Core end-to-end MVP workflow.")
    milestones.append(
        RoadmapMilestone(
            id="M3",
            title="Build Core MVP",
            phase="short_term",
            priority="high",
            effort="high" if strategist.implementation_complexity.raw_score and strategist.implementation_complexity.raw_score >= 50 else "medium",
            objective="Implement the highest-value user workflow using the validated design.",
            deliverables=_dedupe(deliverables),
            dependencies=[
                MilestoneDependency(milestone_id="M1", reason="Requires locked scope."),
                MilestoneDependency(milestone_id="M2", reason="Requires foundational risk controls."),
            ],
            acceptance_criteria=["Primary user workflow executes end-to-end with clean error handling."],
            validation_checkpoint="Core MVP demo passes happy-path and key edge-case checks.",
            sources=m3_sources,
        )
    )

    # M4: Testing & verification strategy
    testing_items = _dedupe(
        [
            item
            for item in critic.technical_weaknesses + critic.missing_requirements
            if any(k in item.lower() for k in ("test", "metric", "evaluat", "verif", "validat"))
        ]
    )
    m4_sources: list[MilestoneSource] = []
    for item in testing_items:
        m4_sources.append(MilestoneSource(source_type="critic", source_field="technical_weaknesses", detail=item))
    if not testing_items:
        testing_items = [
            "Automated unit tests for core logic and boundary conditions.",
            "Integration tests covering primary end-to-end workflow and failure handling.",
        ]
        m4_sources.append(
            MilestoneSource(
                source_type="standard_prerequisite",
                source_field="automated_testing",
                detail="Standard automated unit and integration testing before release.",
            )
        )
    milestones.append(
        RoadmapMilestone(
            id="M4",
            title="Automated Testing & Verification",
            phase="short_term",
            priority="high",
            effort="medium",
            objective="Establish automated tests and measurable quality checks for the MVP.",
            deliverables=testing_items,
            dependencies=[MilestoneDependency(milestone_id="M3", reason="Tests verify implemented MVP.")],
            acceptance_criteria=["All unit and integration tests pass deterministically."],
            validation_checkpoint="Green test suite covering happy paths and critical failure modes.",
            sources=m4_sources,
        )
    )

    # M5: Long-term hardening & scalability
    hardening_items = _dedupe(
        list(critic.scalability_limitations)
        + list(critic.operational_risks)
        + list(critic.dependency_risks)
    )
    m5_sources: list[MilestoneSource] = []
    for item in hardening_items:
        m5_sources.append(MilestoneSource(source_type="critic", source_field="operational_and_scale_risks", detail=item))
    if not hardening_items:
        hardening_items = ["Add operational documentation, logging, and monitoring baselines."]
        m5_sources.append(
            MilestoneSource(
                source_type="standard_prerequisite",
                source_field="operational_readiness",
                detail="Baseline documentation, observability, and deployment readiness.",
            )
        )
    milestones.append(
        RoadmapMilestone(
            id="M5",
            title="Hardening & Scalability",
            phase="long_term",
            priority="medium",
            effort="medium",
            objective="Harden reliability, observability, and scalability beyond initial MVP.",
            deliverables=hardening_items,
            dependencies=[MilestoneDependency(milestone_id="M4", reason="Harden only after MVP tests pass.")],
            acceptance_criteria=["Identified scalability and operational risks are mitigated or monitored."],
            validation_checkpoint="Operational readiness review completed.",
            sources=m5_sources,
        )
    )

    # M6: Strategic extensions (only when opportunities exist)
    if strategist.strategic_opportunities:
        m6_sources = [
            MilestoneSource(
                source_type="strategist",
                source_field=f"strategic_opportunities[{i}]",
                detail=opp,
            )
            for i, opp in enumerate(strategist.strategic_opportunities)
        ]
        milestones.append(
            RoadmapMilestone(
                id="M6",
                title="Strategic Extensions",
                phase="long_term",
                priority="low",
                effort="medium",
                objective="Expand high-leverage capabilities after core MVP adoption.",
                deliverables=_dedupe(list(strategist.strategic_opportunities)),
                dependencies=[MilestoneDependency(milestone_id="M5", reason="Extend after hardening.")],
                acceptance_criteria=["Extensions do not regress core MVP reliability."],
                validation_checkpoint="Each extension validated against user need before release.",
                sources=m6_sources,
            )
        )

    validate_roadmap_dag(milestones)
    tech_stack, dev_ms, stages, test_strat, future_imp = _build_legacy_fields(
        profile, strategist, critic, decision, milestones, testing_items
    )
    return Roadmap(
        suggested_tech_stack=tech_stack,
        development_milestones=dev_ms,
        implementation_stages=stages,
        testing_strategy=test_strat,
        future_improvements=future_imp,
        verdict="BUILD",
        summary=f"BUILD roadmap focused on mitigating risks, shipping a scoped {profile.category} MVP, and hardening.",
        milestones=milestones,
        validation_checkpoints=[m.validation_checkpoint for m in milestones if m.validation_checkpoint],
        risk_mitigations=risk_mitigations,
        stop_or_reconsider_notes=[],
    )


def _build_verdict_roadmap_for_pivot(
    profile: ProjectProfile,
    strategist: StrategistReport,
    critic: CriticReport,
    decision: DecisionSummary,
) -> Roadmap:
    milestones: list[RoadmapMilestone] = []

    # M1: Resolve contradictions, ambiguities, and missing information
    gap_items = _dedupe(
        list(profile.contradictions)
        + list(profile.ambiguities)
        + list(profile.missing_information)
    )
    m1_sources: list[MilestoneSource] = [
        MilestoneSource(
            source_type="decision_summary",
            source_field="verdict",
            detail=f"Verdict={decision.verdict}, confidence={decision.confidence} ({decision.confidence_score}).",
        )
    ]
    for idx, item in enumerate(gap_items):
        m1_sources.append(
            MilestoneSource(source_type="project_profile", source_field=f"gaps[{idx}]", detail=item)
        )
    if not gap_items:
        gap_items = ["Clarify target user pain point, measurable goal, and MVP boundary."]
        m1_sources.append(
            MilestoneSource(
                source_type="standard_prerequisite",
                source_field="problem_clarification",
                detail="Sharpen problem statement and constraints before investing in implementation.",
            )
        )
    rationale = decision.decision_rationale
    maturity = rationale.maturity_stage if rationale is not None else "concept"
    if maturity in {"underspecified", "concept"}:
        m1_title = "Discovery: Clarify Problem, Users & Scope"
        m1_objective = (
            "Early-stage maturity detected: resolve missing details, contradictions, "
            "and ambiguities before committing to architecture or code."
        )
    elif maturity == "prototype_or_project":
        m1_title = "Close Architecture & Hardening Gaps"
        m1_objective = (
            "Active project maturity detected: resolve specification, security, "
            "and contradiction gaps blocking production readiness."
        )
    else:
        m1_title = "Resolve Specification Gaps & Ambiguities"
        m1_objective = "Eliminate missing details, contradictions, and ambiguities identified in intake."

    milestones.append(
        RoadmapMilestone(
            id="M1",
            title=m1_title,
            phase="short_term",
            priority="critical",
            effort="low",
            objective=m1_objective,
            deliverables=gap_items,
            dependencies=[],
            acceptance_criteria=["Problem, target user, constraints, and non-goals are explicitly documented."],
            validation_checkpoint="Revised description passes completeness and coherence review.",
            sources=m1_sources,
        )
    )

    # M2: Resolve strategic blockers & top risks
    risk_sources, risk_mitigations = _high_risk_sources_and_mitigations(critic)
    blocker_items = list(risk_mitigations)
    m2_sources = list(risk_sources)
    if rationale is not None and rationale.verdict_rule == "pivot_blocked_by_critical_finding":
        for idx, blocker in enumerate(rationale.critical_blockers):
            blocker_items.insert(0, f"BUILD blocker: {blocker}")
            m2_sources.append(
                MilestoneSource(
                    source_type="decision_summary",
                    source_field=f"decision_rationale.critical_blockers[{idx}]",
                    detail=blocker,
                )
            )
    if strategist.is_commodity_clone:
        detail = "Project resembles a commodity pattern; define concrete technical or domain differentiation."
        blocker_items.insert(0, detail)
        m2_sources.append(
            MilestoneSource(source_type="strategist", source_field="is_commodity_clone", detail=detail)
        )
    if strategist.anti_patterns:
        m2_sources.append(
            MilestoneSource(
                source_type="strategist",
                source_field="anti_patterns[0]",
                detail=strategist.anti_patterns[0],
            )
        )
    if not m2_sources:
        blocker_items = ["Document how the pivoted design addresses primary architectural and usefulness weaknesses."]
        m2_sources.append(
            MilestoneSource(
                source_type="standard_prerequisite",
                source_field="pivot_risk_review",
                detail="Address key strategic and technical blockers prior to prototyping.",
            )
        )
    milestones.append(
        RoadmapMilestone(
            id="M2",
            title="Address Strategic Blockers & High Risks",
            phase="short_term",
            priority="critical",
            effort="medium",
            objective="Resolve the core weaknesses preventing a BUILD recommendation.",
            deliverables=_dedupe(blocker_items),
            dependencies=[MilestoneDependency(milestone_id="M1", reason="Requires clarified problem and scope.")],
            acceptance_criteria=["Each blocking risk or differentiation gap has a concrete design revision."],
            risk_mitigations=_dedupe(risk_mitigations),
            validation_checkpoint="Updated architecture eliminates unmitigated critical blockers.",
            sources=m2_sources,
        )
    )

    # M3: Minimal validation spike
    assumption_items = _dedupe(list(profile.inferred_assumptions[:3]) + list(critic.unrealistic_assumptions[:3]))
    m3_sources = [
        MilestoneSource(source_type="project_profile", source_field=f"inferred_assumptions[{i}]", detail=a)
        for i, a in enumerate(assumption_items[:3])
    ]
    if not m3_sources:
        assumption_items = ["Validate the single riskiest technical assumption with a minimal spike."]
        m3_sources.append(
            MilestoneSource(
                source_type="standard_prerequisite",
                source_field="validation_spike",
                detail="Small throwaway experiment to test feasibility before full build.",
            )
        )
    milestones.append(
        RoadmapMilestone(
            id="M3",
            title="Run Minimal Validation Spike",
            phase="short_term",
            priority="high",
            effort="low",
            objective="Test the riskiest unverified assumption using a focused prototype.",
            deliverables=assumption_items,
            dependencies=[MilestoneDependency(milestone_id="M2", reason="Spike targets revised approach.")],
            acceptance_criteria=["Assumption is confirmed or refuted with observable evidence."],
            validation_checkpoint="Spike findings documented with go/no-go evidence.",
            sources=m3_sources,
        )
    )

    # M4: EKAI re-evaluation gate
    milestones.append(
        RoadmapMilestone(
            id="M4",
            title="Re-Evaluation Gate",
            phase="short_term",
            priority="high",
            effort="low",
            objective="Re-run EKAI evaluation with revised scope and spike evidence before full MVP build.",
            deliverables=["Updated project specification", "Re-evaluated DecisionSummary"],
            dependencies=[MilestoneDependency(milestone_id="M3", reason="Requires spike evidence.")],
            acceptance_criteria=["Re-evaluation achieves BUILD thresholds before committing full effort."],
            validation_checkpoint="Explicit BUILD/PIVOT/KILL decision recorded.",
            sources=[
                MilestoneSource(
                    source_type="decision_summary",
                    source_field="overall_score",
                    detail=f"Initial score={decision.overall_score} ({decision.rating_band}) requires re-evaluation after pivot.",
                )
            ],
        )
    )

    # M5: Conditional long-term MVP planning
    milestones.append(
        RoadmapMilestone(
            id="M5",
            title="Conditional MVP Planning",
            phase="long_term",
            priority="low",
            effort="medium",
            objective="Draft full MVP implementation plan only after passing the re-evaluation gate.",
            deliverables=["Scoped MVP roadmap triggered upon achieving BUILD."],
            dependencies=[MilestoneDependency(milestone_id="M4", reason="Blocked until re-evaluation succeeds.")],
            acceptance_criteria=["Gate M4 passed with verified evidence."],
            validation_checkpoint="Transition to BUILD roadmap.",
            sources=[
                MilestoneSource(
                    source_type="standard_prerequisite",
                    source_field="conditional_gate",
                    detail="Full build planning is deferred until pivot criteria are validated.",
                )
            ],
        )
    )

    validate_roadmap_dag(milestones)
    testing_items = ["Focused validation checks for the riskiest assumption tested in M3."]
    tech_stack, dev_ms, stages, test_strat, future_imp = _build_legacy_fields(
        profile, strategist, critic, decision, milestones, testing_items
    )
    return Roadmap(
        suggested_tech_stack=tech_stack,
        development_milestones=dev_ms,
        implementation_stages=stages,
        testing_strategy=test_strat,
        future_improvements=future_imp,
        verdict="PIVOT",
        summary="PIVOT roadmap prioritizing gap resolution, blocker mitigation, and assumption validation before building.",
        milestones=milestones,
        validation_checkpoints=[m.validation_checkpoint for m in milestones if m.validation_checkpoint],
        risk_mitigations=risk_mitigations,
        stop_or_reconsider_notes=[],
    )


def _build_verdict_roadmap_for_kill(
    profile: ProjectProfile,
    strategist: StrategistReport,
    critic: CriticReport,
    decision: DecisionSummary,
) -> Roadmap:
    risk_sources, risk_mitigations = _high_risk_sources_and_mitigations(critic)

    reconsider_notes = _dedupe(
        [
            "Identify a concrete, underserved user problem with measurable differentiation."
            if strategist.is_commodity_clone
            else "Resolve the primary feasibility, usefulness, or critical risk blocker before re-submitting.",
            "Re-run EKAI evaluation only after material changes to problem scope, security posture, or architecture.",
        ]
        + list(strategist.anti_patterns)
    )

    m1_sources: list[MilestoneSource] = [
        MilestoneSource(
            source_type="decision_summary",
            source_field="calculation_explanation",
            detail=decision.calculation_explanation,
        )
    ] + risk_sources[:3]

    milestones: list[RoadmapMilestone] = [
        RoadmapMilestone(
            id="M1",
            title="Halt Implementation & Document Rejection",
            phase="short_term",
            priority="critical",
            effort="low",
            objective="Stop feature development and record the evidence-backed reasons for the KILL verdict.",
            deliverables=[
                f"Decision record capturing verdict=KILL, overall_score={decision.overall_score} ({decision.rating_band})."
            ]
            + risk_mitigations[:3],
            dependencies=[],
            acceptance_criteria=["Decision rationale and blocking risks are documented for future reference."],
            risk_mitigations=risk_mitigations,
            validation_checkpoint="Stakeholders acknowledge stop decision.",
            sources=m1_sources,
        )
    ]

    if profile.mode == "project":
        milestones.append(
            RoadmapMilestone(
                id="M2",
                title="Archive Prototype & Capture Learnings",
                phase="short_term",
                priority="high",
                effort="low",
                objective="Preserve reusable lessons and cleanly retire or archive the project.",
                deliverables=["Short retrospective summarizing reusable components and pitfalls to avoid."],
                dependencies=[MilestoneDependency(milestone_id="M1", reason="Follows stop decision.")],
                acceptance_criteria=["Retrospective recorded and active development halted."],
                validation_checkpoint="Archive complete.",
                sources=[
                    MilestoneSource(
                        source_type="project_profile",
                        source_field="mode",
                        detail="Existing project mode warrants clean archival and retrospective.",
                    )
                ],
            )
        )

    reconsider_id = "M3" if profile.mode == "project" else "M2"
    milestones.append(
        RoadmapMilestone(
            id=reconsider_id,
            title="Define Reconsideration Criteria",
            phase="short_term",
            priority="medium",
            effort="low",
            objective="Specify the concrete evidence or pivot required to revisit this concept.",
            deliverables=reconsider_notes,
            dependencies=[MilestoneDependency(milestone_id="M1", reason="Criteria address rejection causes.")],
            acceptance_criteria=["Clear stop/reconsider checklist is documented."],
            validation_checkpoint="No further work proceeds unless criteria are met.",
            sources=[
                MilestoneSource(
                    source_type="decision_summary",
                    source_field="verdict",
                    detail="KILL verdict prevents issuing an ordinary implementation roadmap.",
                )
            ],
        )
    )

    validate_roadmap_dag(milestones)
    tech_stack, dev_ms, stages, test_strat, future_imp = _build_legacy_fields(
        profile, strategist, critic, decision, milestones, []
    )
    return Roadmap(
        suggested_tech_stack=tech_stack,
        development_milestones=dev_ms,
        implementation_stages=stages,
        testing_strategy=test_strat,
        future_improvements=future_imp,
        verdict="KILL",
        summary="KILL recommendation — do not build as proposed. Focus only on stopping, archiving learnings, and defining reconsideration criteria.",
        milestones=milestones,
        validation_checkpoints=[m.validation_checkpoint for m in milestones if m.validation_checkpoint],
        risk_mitigations=risk_mitigations,
        stop_or_reconsider_notes=reconsider_notes,
    )


def generate_roadmap(
    profile: ProjectProfile,
    strategist: StrategistReport,
    critic: CriticReport,
    decision: DecisionSummary,
) -> ModuleExecutionResult[Roadmap]:
    """Generate a deterministic, DAG-validated Roadmap aligned with DecisionSummary.verdict."""
    if decision.verdict == "BUILD":
        roadmap = _build_verdict_roadmap_for_build(profile, strategist, critic, decision)
    elif decision.verdict == "PIVOT":
        roadmap = _build_verdict_roadmap_for_pivot(profile, strategist, critic, decision)
    else:
        roadmap = _build_verdict_roadmap_for_kill(profile, strategist, critic, decision)

    return ModuleExecutionResult[Roadmap](
        module_name="roadmap_generator",
        result=roadmap,
        used_fallback=False,
        fallback_reason=None,
        error_type=None,
        retry_count=0,
        warnings=[],
    )
