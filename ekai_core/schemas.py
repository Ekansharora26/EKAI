"""Typed Pydantic v2 data contracts for EKAI Engineering Intelligence Engine v2.0."""

from __future__ import annotations

from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

TModel = TypeVar("TModel", bound=BaseModel)


class _EKAIModel(BaseModel):
    """Base model enforcing strict field validation across EKAI schemas."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


class ProjectProfile(_EKAIModel):
    """Structured representation of a user's engineering idea or project description."""

    raw_input: str = Field(..., min_length=1, description="Original user submission.")
    mode: Literal["idea", "project"] = "idea"
    category: str = Field(..., min_length=1, description="Engineering domain or project category.")
    domain: str = ""
    summary: str = Field(..., min_length=1, description="Concise normalized summary of the project.")
    problem_statement: str = ""
    proposed_solution: str = ""
    objectives: list[str] = Field(default_factory=list)
    core_features: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    target_users: list[str] = Field(default_factory=list)
    technical_constraints: list[str] = Field(default_factory=list)
    resource_constraints: list[str] = Field(default_factory=list)
    scope_summary: str = ""
    explicit_scope: bool = False
    is_coherent: bool = True
    stated_facts: list[str] = Field(default_factory=list)
    inferred_assumptions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    completeness_score: int = Field(..., ge=0, le=100)


class CriterionScore(_EKAIModel):
    """Normalized evaluation score for a single engineering dimension."""

    name: str = Field(..., min_length=1)
    score: int = Field(..., ge=0, le=100)
    raw_score: int | None = Field(
        default=None,
        ge=0,
        le=100,
        description="Optional raw cost/burden score (0-100) before favorability inversion.",
    )
    is_cost_dimension: bool = Field(
        default=False,
        description="True when score is normalized via 100 - raw_score.",
    )
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = Field(..., min_length=1)
    facts: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class StrategistReport(_EKAIModel):
    """Strategic engineering assessment across six core dimensions."""

    technical_feasibility: CriterionScore
    innovation: CriterionScore
    implementation_complexity: CriterionScore
    scalability: CriterionScore
    practical_usefulness: CriterionScore
    resource_requirements: CriterionScore
    problem_solution_alignment: str = ""
    market_user_relevance: str = ""
    technical_approach: str = ""
    architecture_suitability: str = ""
    strategic_opportunities: list[str] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)
    anti_patterns: list[str] = Field(default_factory=list)
    is_commodity_clone: bool = False


class RiskFinding(_EKAIModel):
    """Structured severity-aware risk finding with optional root-cause key for deduplication."""

    category: Literal[
        "security",
        "architecture",
        "failure",
        "weakness",
        "assumption",
        "missing_requirement",
    ]
    description: str = Field(..., min_length=1)
    severity: Literal["critical", "high", "medium", "low"] = "medium"
    root_cause: str = ""


class CriticReport(_EKAIModel):
    """Adversarial engineering critique covering risks, gaps, and failure modes."""

    overall_risk_score: int = Field(..., ge=0, le=100, description="0 = minimal risk, 100 = severe risk.")
    risk_findings: list[RiskFinding] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    technical_weaknesses: list[str] = Field(default_factory=list)
    architectural_risks: list[str] = Field(default_factory=list)
    scalability_limitations: list[str] = Field(default_factory=list)
    complexity_risks: list[str] = Field(default_factory=list)
    dependency_risks: list[str] = Field(default_factory=list)
    operational_risks: list[str] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)
    security_concerns: list[str] = Field(default_factory=list)
    unrealistic_assumptions: list[str] = Field(default_factory=list)
    potential_failures: list[str] = Field(default_factory=list)
    strategic_improvements: list[str] = Field(default_factory=list)


class StrategicAlternative(_EKAIModel):
    """Structured comparison of a strategic option grounded in evaluation data."""

    strategy_type: Literal[
        "phased_implementation",
        "scope_reduction",
        "technical_redesign",
        "resource_adjustment",
        "abandon_or_replace",
        "full_implementation",
        "discovery_first",
    ]
    title: str = Field(..., min_length=1)
    expected_benefit: str = Field(..., min_length=1)
    technical_complexity: str = Field(..., min_length=1)
    resource_implications: str = Field(..., min_length=1)
    risk_exposure: str = Field(..., min_length=1)
    feasibility_viability_impact: str = Field(..., min_length=1)
    gained: str = Field(..., min_length=1)
    sacrificed: str = Field(..., min_length=1)
    grounded_in: list[str] = Field(default_factory=list)
    recommended: bool = False


class ConsistencyFinding(_EKAIModel):
    """Structured finding produced by deterministic decision-consistency checks."""

    code: str = Field(..., min_length=1)
    severity: Literal["critical", "warning"]
    message: str = Field(..., min_length=1)
    field_path: str = ""


class DecisionRationale(_EKAIModel):
    """Structured deterministic rationale explaining why a verdict was reached."""

    verdict_rule: str = Field(..., min_length=1)
    maturity_stage: Literal[
        "underspecified",
        "concept",
        "scoped_idea",
        "prototype_or_project",
    ]
    viability_quadrant: Literal[
        "viable_and_feasible",
        "feasible_low_viability",
        "valuable_unproven",
        "weak_both",
    ]
    supporting_evidence: list[str] = Field(default_factory=list)
    opposing_evidence: list[str] = Field(default_factory=list)
    critical_blockers: list[str] = Field(default_factory=list)
    key_uncertainties: list[str] = Field(default_factory=list)
    conditions_to_change_verdict: list[str] = Field(default_factory=list)
    trade_offs: list[str] = Field(default_factory=list)
    strategic_alternatives: list[str] = Field(default_factory=list)
    why_preferred_over_alternative: str = Field(..., min_length=1)
    structured_alternatives: list[StrategicAlternative] = Field(default_factory=list)
    consistency_findings: list[ConsistencyFinding] = Field(default_factory=list)
    is_consistent: bool = True


class DecisionSummary(_EKAIModel):
    """Deterministic weighted decision, rating band, and explainable math trace."""

    overall_score: int = Field(..., ge=0, le=100)
    rating_band: Literal["Strong", "Adequate", "Weak"]
    verdict: Literal["BUILD", "PIVOT", "KILL"]
    confidence: Literal["High", "Medium", "Low"]
    confidence_score: int | None = Field(default=None, ge=0, le=100)
    risk_penalty: float = Field(default=0.0, ge=0.0, le=100.0)
    weighted_breakdown: dict[str, float] = Field(default_factory=dict)
    cost_adjustments: dict[str, dict[str, int]] = Field(default_factory=dict)
    calculation_explanation: str = Field(..., min_length=1)
    decision_rationale: DecisionRationale | None = None

    @field_validator("weighted_breakdown")
    @classmethod
    def _validate_breakdown_values(cls, value: dict[str, float]) -> dict[str, float]:
        for key, score in value.items():
            if score < 0.0 or score > 100.0:
                raise ValueError(f"Weighted breakdown value for '{key}' must be between 0 and 100.")
        return value


class MilestoneDependency(_EKAIModel):
    """Directed dependency between roadmap milestones."""

    milestone_id: str = Field(..., min_length=1)
    reason: str = ""


class MilestoneSource(_EKAIModel):
    """Explicit provenance link distinguishing project evidence from standard prerequisites."""

    source_type: Literal[
        "project_profile",
        "strategist",
        "critic",
        "decision_summary",
        "standard_prerequisite",
    ]
    source_field: str = Field(..., min_length=1)
    detail: str = Field(..., min_length=1)


class RoadmapMilestone(_EKAIModel):
    """Structured engineering milestone grounded in traceable evaluation findings."""

    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    phase: Literal["short_term", "long_term"]
    priority: Literal["critical", "high", "medium", "low"]
    effort: Literal["low", "medium", "high"]
    objective: str = Field(..., min_length=1)
    deliverables: list[str] = Field(default_factory=list)
    dependencies: list[MilestoneDependency] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    risk_mitigations: list[str] = Field(default_factory=list)
    validation_checkpoint: str = ""
    sources: list[MilestoneSource] = Field(..., min_length=1)


class Roadmap(_EKAIModel):
    """Actionable engineering roadmap grounded in the evaluated project."""

    suggested_tech_stack: list[str] = Field(default_factory=list)
    development_milestones: list[str] = Field(default_factory=list)
    implementation_stages: list[str] = Field(default_factory=list)
    testing_strategy: list[str] = Field(default_factory=list)
    future_improvements: list[str] = Field(default_factory=list)

    verdict: Literal["BUILD", "PIVOT", "KILL"] | None = None
    summary: str = ""
    milestones: list[RoadmapMilestone] = Field(default_factory=list)
    validation_checkpoints: list[str] = Field(default_factory=list)
    risk_mitigations: list[str] = Field(default_factory=list)
    stop_or_reconsider_notes: list[str] = Field(default_factory=list)


class ModuleExecutionMetadata(_EKAIModel):
    """Validated per-module execution telemetry."""

    module_name: Literal["input_intelligence", "strategist", "critic", "roadmap_generator"]
    used_fallback: bool = False
    fallback_reason: str | None = None
    error_type: str | None = None
    retry_count: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)
    timed_out: bool = False
    warnings: list[str] = Field(default_factory=list)


class ExecutionMetadata(_EKAIModel):
    """Aggregated orchestration metadata (no duplicated execution_mode field)."""

    total_duration_ms: int = Field(default=0, ge=0)
    concurrent_execution: bool = False
    modules: dict[str, ModuleExecutionMetadata] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class EvaluationResult(_EKAIModel):
    """Complete end-to-end EKAI v2.0 evaluation payload."""

    profile: ProjectProfile
    strategist: StrategistReport
    critic: CriticReport
    decision: DecisionSummary
    roadmap: Roadmap | None = None
    ai_explanation: str = ""
    execution_mode: Literal["gemini", "partial_fallback", "deterministic_fallback"] = "gemini"
    execution_metadata: ExecutionMetadata | None = None
    provider_name: str = "gemini"
    model_name: str = ""


class ModuleExecutionResult(_EKAIModel, Generic[TModel]):
    """Typed execution wrapper tracking fallback, retry, and warning metadata per module."""

    module_name: Literal["input_intelligence", "strategist", "critic", "roadmap_generator"]
    result: TModel
    used_fallback: bool = False
    fallback_reason: str | None = None
    error_type: str | None = None
    retry_count: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
