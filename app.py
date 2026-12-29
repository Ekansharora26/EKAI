"""EKAI — Engineering Knowledge & Intelligence Agent (Streamlit UI)."""

from __future__ import annotations

import streamlit as st

from ekai_core.ai_explainer import explain_decision
from ekai_core.config import redact_secrets
from ekai_core.engine import evaluate_engineering_project
from ekai_core.schemas import CriterionScore, EvaluationResult

# ================= SESSION STATE =================
if "history" not in st.session_state:
    st.session_state.history = []
if "last_results" not in st.session_state:
    st.session_state.last_results = {"idea": None, "project": None}
if "selected_history_index" not in st.session_state:
    st.session_state.selected_history_index = None
if "narrative_summaries" not in st.session_state:
    st.session_state.narrative_summaries = {}

# ================= GLOBAL CSS =================
st.set_page_config(page_title="EKAI | Engineering Knowledge & Intelligence Agent", layout="wide")

st.markdown(
    """
<style>
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

.badge-build { color: #22c55e; font-weight: 700; font-size: 1.15rem; }
.badge-pivot { color: #facc15; font-weight: 700; font-size: 1.15rem; }
.badge-kill  { color: #ef4444; font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)


# ================= HELPERS =================
def _render_bullets(title: str, items: list[str]) -> None:
    cleaned = [item.strip() for item in items if isinstance(item, str) and item.strip()]
    if not cleaned:
        return
    st.markdown(f"**{title}**")
    for item in cleaned:
        st.markdown(f"- {item}")


def _verdict_badge(verdict: str) -> None:
    if verdict == "BUILD":
        st.markdown("<p class='badge-build'>Verdict: BUILD</p>", unsafe_allow_html=True)
    elif verdict == "PIVOT":
        st.markdown("<p class='badge-pivot'>Verdict: PIVOT</p>", unsafe_allow_html=True)
    else:
        st.markdown("<p class='badge-kill'>Verdict: KILL</p>", unsafe_allow_html=True)


def _record_history(result: EvaluationResult, mode_key: str) -> int:
    entry = {
        "type": "Idea" if mode_key == "idea" else "Project",
        "verdict": result.decision.verdict,
        "score": result.decision.overall_score,
        "confidence": result.decision.confidence,
        "execution_mode": result.execution_mode,
        "category": result.profile.category,
        "summary": result.profile.summary,
        "result": result,
    }
    st.session_state.history.append(entry)
    return len(st.session_state.history) - 1


def _render_execution_status(result: EvaluationResult) -> None:
    meta = result.execution_metadata
    model_info = f"{result.provider_name}"
    if result.model_name:
        model_info += f" / {result.model_name}"

    if result.execution_mode == "gemini":
        st.success(f"Execution Status: Gemini Live ({model_info}) | Category: {result.profile.category}")
    elif result.execution_mode == "partial_fallback":
        fallback_mods: list[str] = []
        if meta:
            for mname, mdata in meta.modules.items():
                if mdata.used_fallback and mname != "roadmap_generator":
                    fallback_mods.append(mname)
        mod_text = ", ".join(fallback_mods) if fallback_mods else "one or more modules"
        st.warning(
            f"Execution Status: Partial Fallback ({model_info}) — fallback applied to: {mod_text}. "
            f"Successful module results were preserved."
        )
    else:
        st.info(
            f"Execution Status: Deterministic Fallback (Offline / No Live Gemini) | "
            f"Category: {result.profile.category}"
        )


def _render_criterion(criterion: CriterionScore) -> None:
    with st.container(border=True):
        if criterion.is_cost_dimension and criterion.raw_score is not None:
            st.metric(
                criterion.name,
                f"{criterion.score}/100",
                help=f"Cost dimension — raw burden: {criterion.raw_score}/100; normalized favorability: 100 - {criterion.raw_score} = {criterion.score}.",
            )
            st.caption(
                f"Raw cost burden: {criterion.raw_score}/100 | Normalized favorability: {criterion.score}/100"
            )
        else:
            st.metric(criterion.name, f"{criterion.score}/100")

        st.write(criterion.rationale)
        _render_bullets("Grounded Facts", criterion.facts)
        _render_bullets("Assumptions", criterion.assumptions)


def _build_narrative_context(result: EvaluationResult) -> str:
    d = result.decision
    p = result.profile
    return (
        f"Project Summary: {p.summary}\n"
        f"Category: {p.category}\n"
        f"Verdict: {d.verdict}\n"
        f"Overall Score: {d.overall_score} ({d.rating_band})\n"
        f"Confidence: {d.confidence} ({d.confidence_score})\n"
        f"Overall Risk Score: {result.critic.overall_risk_score}/100\n"
        f"Calculation: {d.calculation_explanation}\n"
        f"Recommended Next Steps: {result.strategist.recommended_next_steps}\n"
        f"Key Security Concerns: {result.critic.security_concerns}\n"
        f"Key Architectural Risks: {result.critic.architectural_risks}\n"
    )


def _render_profile_tab(result: EvaluationResult) -> None:
    p = result.profile
    with st.container(border=True):
        st.subheader("Project Profile")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Category", p.category)
        col2.metric("Completeness", f"{p.completeness_score}/100")
        col3.metric("Coherent", "Yes" if p.is_coherent else "No")
        col4.metric("Explicit Scope", "Yes" if p.explicit_scope else "No")

        if p.domain:
            st.caption(f"Domain: {p.domain}")
        st.write(p.summary)
        if p.problem_statement:
            st.markdown(f"**Problem Statement:** {p.problem_statement}")
        if p.proposed_solution:
            st.markdown(f"**Proposed Solution:** {p.proposed_solution}")
        if p.scope_summary:
            st.markdown(f"**Scope Summary:** {p.scope_summary}")

        _render_bullets("Objectives", p.objectives)
        _render_bullets("Core Features", p.core_features)
        _render_bullets("Technologies", p.technologies)
        _render_bullets("Target Users", p.target_users)
        _render_bullets("Technical Constraints", p.technical_constraints)
        _render_bullets("Resource Constraints", p.resource_constraints)
        _render_bullets("Stated Facts", p.stated_facts)
        _render_bullets("Inferred Assumptions", p.inferred_assumptions)
        _render_bullets("Missing Information", p.missing_information)
        _render_bullets("Ambiguities", p.ambiguities)
        _render_bullets("Contradictions", p.contradictions)


def _render_strategy_tab(result: EvaluationResult) -> None:
    s = result.strategist
    st.subheader("Six Engineering Criteria")

    row1 = st.columns(3)
    with row1[0]:
        _render_criterion(s.technical_feasibility)
    with row1[1]:
        _render_criterion(s.innovation)
    with row1[2]:
        _render_criterion(s.implementation_complexity)

    row2 = st.columns(3)
    with row2[0]:
        _render_criterion(s.scalability)
    with row2[1]:
        _render_criterion(s.practical_usefulness)
    with row2[2]:
        _render_criterion(s.resource_requirements)

    with st.container(border=True):
        st.subheader("Strategist Findings")
        if s.problem_solution_alignment:
            st.markdown(f"**Problem-Solution Alignment:** {s.problem_solution_alignment}")
        if s.market_user_relevance:
            st.markdown(f"**Market / User Relevance:** {s.market_user_relevance}")
        if s.technical_approach:
            st.markdown(f"**Technical Approach:** {s.technical_approach}")
        if s.architecture_suitability:
            st.markdown(f"**Architecture Suitability:** {s.architecture_suitability}")
        if s.is_commodity_clone:
            st.caption("Flagged as resembling a commodity/wrapper pattern.")
        _render_bullets("Strategic Opportunities", s.strategic_opportunities)
        _render_bullets("Recommended Next Steps", s.recommended_next_steps)
        _render_bullets("What to Avoid (Anti-Patterns)", s.anti_patterns)


def _render_critic_tab(result: EvaluationResult) -> None:
    c = result.critic
    with st.container(border=True):
        st.subheader("Critic & Risk Analysis")
        st.metric("Overall Risk Score", f"{c.overall_risk_score}/100")

        if c.risk_findings:
            st.markdown("**Severity-Aware Risk Findings**")
            severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
            for rf in sorted(c.risk_findings, key=lambda x: severity_order.get(x.severity, 99)):
                label = f"[{rf.severity.upper()} | {rf.category}] {rf.description}"
                if rf.root_cause:
                    label += f" (root cause: {rf.root_cause})"
                st.markdown(f"- {label}")

        _render_bullets("Strengths", c.strengths)
        _render_bullets("Security Concerns", c.security_concerns)
        _render_bullets("Architectural Risks", c.architectural_risks)
        _render_bullets("Potential Failures", c.potential_failures)
        _render_bullets("Scalability Limitations", c.scalability_limitations)
        _render_bullets("Complexity Risks", c.complexity_risks)
        _render_bullets("Dependency Risks", c.dependency_risks)
        _render_bullets("Operational Risks", c.operational_risks)
        _render_bullets("Technical Weaknesses", c.technical_weaknesses)
        _render_bullets("Missing Requirements", c.missing_requirements)
        _render_bullets("Unrealistic Assumptions", c.unrealistic_assumptions)
        _render_bullets("Strategic Improvements", c.strategic_improvements)


def _render_roadmap_tab(result: EvaluationResult) -> None:
    rm = result.roadmap
    with st.container(border=True):
        st.subheader("Structured Engineering Roadmap")
        if rm is None:
            st.caption("No roadmap was generated for this evaluation.")
            return

        if rm.summary:
            st.write(rm.summary)
        if rm.verdict == "KILL":
            st.warning("KILL verdict: no ordinary feature-development roadmap is issued.")
        _render_bullets("Stop / Reconsideration Notes", rm.stop_or_reconsider_notes)
        _render_bullets("Suggested Tech Stack", rm.suggested_tech_stack)

        if rm.milestones:
            st.markdown("**Milestones**")
            for m in rm.milestones:
                header = f"{m.id}: {m.title} [{m.phase} | {m.priority} | effort: {m.effort}]"
                with st.expander(header, expanded=(m.priority == "critical")):
                    st.markdown(f"**Objective:** {m.objective}")
                    if m.dependencies:
                        dep_text = ", ".join(
                            f"{d.milestone_id} ({d.reason})" if d.reason else d.milestone_id
                            for d in m.dependencies
                        )
                        st.markdown(f"**Dependencies:** {dep_text}")
                    _render_bullets("Deliverables", m.deliverables)
                    _render_bullets("Acceptance Criteria", m.acceptance_criteria)
                    _render_bullets("Risk Mitigations", m.risk_mitigations)
                    if m.validation_checkpoint:
                        st.markdown(f"**Validation Checkpoint:** {m.validation_checkpoint}")
                    if m.sources:
                        st.markdown("**Evidence Sources**")
                        for src in m.sources:
                            st.caption(f"- [{src.source_type}] {src.source_field}: {src.detail}")

        _render_bullets("Testing Strategy", rm.testing_strategy)
        _render_bullets("Future Improvements", rm.future_improvements)


def _render_metadata_tab(result: EvaluationResult) -> None:
    meta = result.execution_metadata
    with st.container(border=True):
        st.subheader("Execution Metadata")
        st.markdown(f"**Authoritative Execution Mode:** `{result.execution_mode}`")
        st.markdown(f"**Provider:** `{result.provider_name}` | **Model:** `{result.model_name or 'n/a'}`")

        if meta is None:
            st.caption("No detailed module execution metadata available.")
            return

        c1, c2 = st.columns(2)
        c1.metric("Total Duration", f"{meta.total_duration_ms} ms")
        c2.metric("Concurrent Execution", "Yes" if meta.concurrent_execution else "No")

        if meta.modules:
            rows = []
            for mname, mdata in meta.modules.items():
                rows.append(
                    {
                        "Module": mname,
                        "Fallback": "Yes" if mdata.used_fallback else "No",
                        "Timed Out": "Yes" if mdata.timed_out else "No",
                        "Retries": mdata.retry_count,
                        "Duration (ms)": mdata.duration_ms,
                        "Error Type": mdata.error_type or "",
                        "Fallback Reason": mdata.fallback_reason or "",
                    }
                )
            st.dataframe(rows, width="stretch", hide_index=True)

        _render_bullets("Pipeline Warnings", meta.warnings)


def render_evaluation_result(result: EvaluationResult, *, result_key: str = "current") -> None:
    """Shared renderer displaying the complete EKAI v2.0 EvaluationResult."""
    _render_execution_status(result)

    # Decision Summary Card
    d = result.decision
    with st.container(border=True):
        st.subheader("EKAI Decision Summary")
        _verdict_badge(d.verdict)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Overall Score", f"{d.overall_score} ({d.rating_band})")
        conf_label = f"{d.confidence} ({d.confidence_score})" if d.confidence_score is not None else d.confidence
        col2.metric("Evaluation Confidence", conf_label)
        col3.metric("Overall Risk", f"{result.critic.overall_risk_score}/100")
        col4.metric("Risk Penalty", f"-{d.risk_penalty:.2f}")

        st.markdown("**Decision Rationale**")
        st.write(d.calculation_explanation)

        # Optional user-triggered narrative summary (never auto-invoked)
        if st.button("Generate Narrative Summary", key=f"narrative_btn_{result_key}"):
            with st.spinner("Generating optional narrative summary..."):
                st.session_state.narrative_summaries[result_key] = explain_decision(
                    _build_narrative_context(result)
                )
        existing_narrative = st.session_state.narrative_summaries.get(result_key)
        if existing_narrative:
            st.info(existing_narrative)

    tab_profile, tab_strategy, tab_critic, tab_roadmap, tab_meta = st.tabs(
        [
            "Overview & Profile",
            "Criteria & Strategy",
            "Critic & Risk Analysis",
            "Roadmap",
            "Execution Metadata",
        ]
    )
    with tab_profile:
        _render_profile_tab(result)
    with tab_strategy:
        _render_strategy_tab(result)
    with tab_critic:
        _render_critic_tab(result)
    with tab_roadmap:
        _render_roadmap_tab(result)
    with tab_meta:
        _render_metadata_tab(result)


# ================= HEADER =================
st.markdown(
    """
<h1 style="text-align:center;">
EKAI <span style="color:#2563eb;">| Engineering Knowledge & Intelligence Agent</span>
</h1>
<p style="text-align:center; color:#94a3b8;">
Structured engineering evaluation, critique, and roadmap intelligence
</p>
""",
    unsafe_allow_html=True,
)

st.divider()

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("## EKAI Control Panel")

    mode = st.radio(
        "Mode",
        ["Idea Evaluation", "Project Critique"],
    )
    use_live_gemini = st.toggle(
        "Use Live Gemini",
        value=True,
        help="When disabled, EKAI runs strictly in offline deterministic fallback mode with zero network requests.",
    )

    st.divider()
    st.caption("Session History")

    if st.session_state.history:
        if st.button("Back to Latest Evaluation", key="clear_history_selection"):
            st.session_state.selected_history_index = None

        for idx in range(len(st.session_state.history) - 1, max(-1, len(st.session_state.history) - 6), -1):
            item = st.session_state.history[idx]
            label = f"{item['type']} | {item['verdict']} | {item['score']} ({item.get('execution_mode', 'n/a')})"
            if st.button(label, key=f"hist_btn_{idx}"):
                st.session_state.selected_history_index = idx
    else:
        st.caption("No evaluations yet.")

# ================= MAIN WORKFLOW =================
mode_key = "idea" if mode == "Idea Evaluation" else "project"

if mode_key == "idea":
    st.subheader("Idea Evaluation")
    st.caption("Evaluate an engineering idea before investing time building it.")
    user_text = st.text_area("Describe your project idea:", key="idea_input")
    submitted = st.button("Evaluate Idea", key="evaluate_idea_btn")
    empty_warning = "Please enter an idea first."
else:
    st.subheader("Project Critique")
    st.caption("Objective review of an existing or in-progress project.")
    user_text = st.text_area("Describe your project:", key="project_input")
    submitted = st.button("Critique Project", key="critique_project_btn")
    empty_warning = "Please describe the project first."

if submitted:
    if not user_text.strip():
        st.warning(empty_warning)
    else:
        with st.spinner("Running EKAI v2 evaluation..."):
            try:
                eval_result = evaluate_engineering_project(
                    user_text,
                    mode=mode_key,
                    use_default_provider=use_live_gemini,
                )
            except Exception as exc:
                safe_msg = redact_secrets(str(exc))
                st.error(f"Evaluation failed safely ({type(exc).__name__}): {safe_msg}")
            else:
                st.session_state.last_results[mode_key] = eval_result
                new_idx = _record_history(eval_result, mode_key)
                st.session_state.selected_history_index = new_idx

# Display either selected historical evaluation (no re-execution) or latest for current mode
selected_idx = st.session_state.selected_history_index
if selected_idx is not None and 0 <= selected_idx < len(st.session_state.history):
    hist_entry = st.session_state.history[selected_idx]
    st.caption(
        f"Viewing saved {hist_entry['type']} evaluation #{selected_idx + 1} "
        f"(category: {hist_entry.get('category', 'n/a')}) — no provider re-run."
    )
    render_evaluation_result(hist_entry["result"], result_key=f"history_{selected_idx}")
else:
    latest_for_mode = st.session_state.last_results.get(mode_key)
    if latest_for_mode is not None:
        render_evaluation_result(latest_for_mode, result_key=f"latest_{mode_key}")

# ================= ABOUT =================
st.divider()
with st.expander("About EKAI"):
    st.markdown(
        """
**EKAI (Engineering Knowledge & Intelligence Agent)** is a decision-first system
designed to evaluate engineering ideas and critique projects with senior-level judgment.

**Core Principles**
- Strategy before execution
- Signal over noise
- Honest, calm evaluation
- Real-world engineering impact

EKAI does not aim to impress — it aims to be correct.
"""
    )
