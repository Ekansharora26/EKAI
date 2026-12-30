"""Modular v2.0 engineering intelligence components for EKAI."""

from ekai_core.modules.critic import critique_architecture
from ekai_core.modules.decision_engine import (
    CATEGORY_WEIGHTS,
    DEFAULT_CATEGORY,
    DEFAULT_RISK_PENALTY_WEIGHT,
    DecisionEngine,
    compute_overall_risk_score,
)
from ekai_core.modules.decision_intelligence import (
    build_decision_rationale,
    build_strategic_alternatives,
    validate_decision_consistency,
)
from ekai_core.modules.fallback_baseline import (
    classify_category,
    critique_project_baseline,
    evaluate_idea_baseline,
)
from ekai_core.modules.input_intelligence import (
    analyze_input,
    is_claim_grounded_in_source,
)
from ekai_core.modules.roadmap_generator import (
    generate_roadmap,
    validate_roadmap_dag,
)
from ekai_core.modules.strategist import (
    evaluate_strategy,
    validate_evidence_grounding,
)

__all__ = [
    "CATEGORY_WEIGHTS",
    "DEFAULT_CATEGORY",
    "DEFAULT_RISK_PENALTY_WEIGHT",
    "DecisionEngine",
    "analyze_input",
    "build_decision_rationale",
    "build_strategic_alternatives",
    "classify_category",
    "compute_overall_risk_score",
    "critique_architecture",
    "critique_project_baseline",
    "evaluate_idea_baseline",
    "evaluate_strategy",
    "generate_roadmap",
    "is_claim_grounded_in_source",
    "validate_decision_consistency",
    "validate_evidence_grounding",
    "validate_roadmap_dag",
]
