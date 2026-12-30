"""Deterministic DecisionEngine for EKAI v2.0.

All scoring math, cost-dimension normalization, risk penalties, rating bands,
mutually exclusive verdicts, and confidence calculations live here so results
are 100% reproducible and auditable.
"""

from __future__ import annotations

import re
from typing import Literal

from ekai_core.modules.decision_intelligence import build_decision_rationale
from ekai_core.modules.risk_rules import (
    _CRITICAL_TEXT_RE,
    has_critical_blocker_finding,
)
from ekai_core.schemas import (
    CriterionScore,
    CriticReport,
    DecisionSummary,
    ProjectProfile,
    RiskFinding,
    StrategistReport,
)

DEFAULT_CATEGORY = "General Software Engineering"

# Initial heuristic parameter (not an empirically validated constant).
# Centralized here so future calibration requires changing only this value.
DEFAULT_RISK_PENALTY_WEIGHT = 0.15

CATEGORY_WEIGHTS: dict[str, dict[str, float]] = {
    "AI/ML": {
        "technical_feasibility": 0.20,
        "innovation": 0.18,
        "implementation_complexity": 0.12,
        "scalability": 0.15,
        "practical_usefulness": 0.20,
        "resource_requirements": 0.15,
    },
    "Web Development": {
        "technical_feasibility": 0.18,
        "innovation": 0.12,
        "implementation_complexity": 0.15,
        "scalability": 0.18,
        "practical_usefulness": 0.25,
        "resource_requirements": 0.12,
    },
    "Mobile Development": {
        "technical_feasibility": 0.18,
        "innovation": 0.12,
        "implementation_complexity": 0.16,
        "scalability": 0.14,
        "practical_usefulness": 0.26,
        "resource_requirements": 0.14,
    },
    "Cybersecurity": {
        "technical_feasibility": 0.22,
        "innovation": 0.14,
        "implementation_complexity": 0.14,
        "scalability": 0.14,
        "practical_usefulness": 0.24,
        "resource_requirements": 0.12,
    },
    "DevOps / Cloud": {
        "technical_feasibility": 0.20,
        "innovation": 0.10,
        "implementation_complexity": 0.15,
        "scalability": 0.23,
        "practical_usefulness": 0.22,
        "resource_requirements": 0.10,
    },
    "Systems Engineering": {
        "technical_feasibility": 0.22,
        "innovation": 0.14,
        "implementation_complexity": 0.16,
        "scalability": 0.20,
        "practical_usefulness": 0.18,
        "resource_requirements": 0.10,
    },
    "Data Engineering": {
        "technical_feasibility": 0.20,
        "innovation": 0.10,
        "implementation_complexity": 0.14,
        "scalability": 0.24,
        "practical_usefulness": 0.22,
        "resource_requirements": 0.10,
    },
    "General Software Engineering": {
        "technical_feasibility": 0.20,
        "innovation": 0.15,
        "implementation_complexity": 0.15,
        "scalability": 0.15,
        "practical_usefulness": 0.22,
        "resource_requirements": 0.13,
    },
}


def clamp_score(value: int | float) -> int:
    """Clamp numeric score to integer [0, 100]."""
    return max(0, min(100, int(round(value))))


def compute_rating_band(score: int) -> Literal["Strong", "Adequate", "Weak"]:
    """Map overall score to standardized EKAI rating band."""
    if score >= 80:
        return "Strong"
    if score >= 60:
        return "Adequate"
    return "Weak"


_SEVERITY_WEIGHTS: dict[str, int] = {
    "critical": 32,
    "high": 22,
    "medium": 12,
    "low": 6,
}

# Canonical root-cause alias patterns used to consolidate semantically
# equivalent structured and legacy findings without exact-string fragility.
_CANONICAL_ROOT_CAUSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "no_tests",
        re.compile(
            r"\b(automated test\w*|unit(?:/integration)? test\w*|integration test\w*|evaluation metrics?|evaluation criteria|testing,\s*validation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no_docs",
        re.compile(r"\b(documentation|readme)\b", re.IGNORECASE),
    ),
    (
        "no_modularity",
        re.compile(r"\b(modularity|code structure|not modular|lacks modularity)\b", re.IGNORECASE),
    ),
    (
        "missing_auth",
        re.compile(
            r"\b(authentication|authorization|access control|input validation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no_persistence",
        re.compile(
            r"\b(persistence|storage design|on restart)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "underspecified_scope",
        re.compile(
            r"\b(underspecified scope|undefined failure modes|runtime constraints without explicit specification)\b",
            re.IGNORECASE,
        ),
    ),
)

# Non-critical information gaps are kept separate from concrete engineering
# risks so incomplete input does not inflate overall_risk_score into a fake
# critical/KILL condition.
_INFO_GAP_BUCKET_CAPS: dict[str, int] = {
    "missing_requirement": 12,
    "assumption": 10,
}


def _canonical_root_cause(text: str) -> str | None:
    """Return a canonical root-cause key if text unambiguously matches one."""
    for canonical, pattern in _CANONICAL_ROOT_CAUSE_PATTERNS:
        if pattern.search(text):
            return canonical
    return None


def compute_overall_risk_score(critic: CriticReport) -> int:
    """Deterministically compute overall_risk_score (0-100) from CriticReport findings.

    - Merges BOTH structured `risk_findings` AND legacy string buckets so a risk
      is never silently dropped when the other representation is populated (INT-009).
    - Severity-aware: preserves explicit `risk_findings` severity weights
      (critical=32, high=22, medium=12, low=6) even when an equivalent legacy
      item is also present. Only escalates when text matches `_CRITICAL_TEXT_RE`.
    - Deduplicated by normalized root_cause, exact normalized description, or
      conservative canonical root-cause equivalence.
    - Distinguishes concrete risks (security, failure, architecture, weakness)
      from non-critical information gaps (missing_requirements, unrealistic_assumptions),
      capping the aggregate offsettable contribution of non-critical info gaps.
    - Non-offsettable security/failure/critical risks: generic `strengths` can only
      offset non-critical architecture/weakness/assumption/missing_requirement items.
    """
    non_offsettable_risk = 0
    offsettable_concrete_risk = 0
    offsettable_gap_by_bucket: dict[str, int] = {
        "missing_requirement": 0,
        "assumption": 0,
    }

    severity_rank = {"critical": 4, "high": 3, "medium": 2, "low": 1}

    # 1. Collect deduplicated structured risk_findings.
    structured_by_key: dict[str, RiskFinding] = {}
    structured_norm_descs: list[tuple[str, str]] = []  # (key, normalized_description)
    structured_by_canonical: dict[str, str] = {}  # canonical_root -> structured key

    for finding in critic.risk_findings:
        desc_norm = finding.description.strip().lower()
        root_norm = finding.root_cause.strip().lower()
        key = root_norm or desc_norm
        if not key:
            continue
        existing = structured_by_key.get(key)
        if existing is None or severity_rank[finding.severity] > severity_rank[existing.severity]:
            structured_by_key[key] = finding
        if desc_norm:
            structured_norm_descs.append((key, desc_norm))
        # Register canonical root-cause alias from explicit root_cause or description.
        if root_norm in {name for name, _ in _CANONICAL_ROOT_CAUSE_PATTERNS}:
            structured_by_canonical.setdefault(root_norm, key)
        else:
            canonical = _canonical_root_cause(desc_norm) or _canonical_root_cause(root_norm)
            if canonical is not None:
                structured_by_canonical.setdefault(canonical, key)

    def _match_structured_key(legacy_norm: str) -> str | None:
        """Return matching structured key via root_cause, description, or canonical equivalence."""
        if legacy_norm in structured_by_key:
            return legacy_norm
        for skey, sdesc in structured_norm_descs:
            if legacy_norm == sdesc:
                return skey
        canonical = _canonical_root_cause(legacy_norm)
        if canonical is not None and canonical in structured_by_canonical:
            return structured_by_canonical[canonical]
        return None

    # Track combined entries as key -> (weight, is_non_offsettable, bucket_kind, from_structured)
    # bucket_kind is "concrete" | "missing_requirement" | "assumption"
    combined: dict[str, tuple[int, bool, str, bool]] = {}
    for key, finding in structured_by_key.items():
        weight = _SEVERITY_WEIGHTS[finding.severity]
        is_non_off = finding.category in {"security", "failure"} or finding.severity == "critical"
        combined[key] = (weight, is_non_off, "concrete", True)

    # 2. Merge legacy string buckets without ignoring them when risk_findings is non-empty.
    legacy_buckets: tuple[tuple[str, list[str], int, bool, str], ...] = (
        ("security", critic.security_concerns, 20, True, "concrete"),
        ("failure", critic.potential_failures, 14, True, "concrete"),
        ("architecture", critic.architectural_risks, 14, False, "concrete"),
        ("weakness", critic.technical_weaknesses, 10, False, "concrete"),
        ("assumption", critic.unrealistic_assumptions, 5, False, "assumption"),
        ("missing_requirement", critic.missing_requirements, 4, False, "missing_requirement"),
    )
    for _cat, items, base_w, is_non_off_bucket, bucket_kind in legacy_buckets:
        for item in items:
            norm = item.strip().lower()
            if not norm:
                continue
            is_crit = bool(_CRITICAL_TEXT_RE.search(norm))
            legacy_w = max(base_w, _SEVERITY_WEIGHTS["critical"]) if is_crit else base_w
            legacy_non_off = is_non_off_bucket or is_crit
            effective_kind = "concrete" if is_crit else bucket_kind

            matched_key = _match_structured_key(norm)
            if matched_key is None:
                canonical = _canonical_root_cause(norm)
                target_key = canonical if (canonical is not None and not is_crit) else norm
            else:
                target_key = matched_key

            prev = combined.get(target_key)
            if prev is None:
                combined[target_key] = (legacy_w, legacy_non_off, effective_kind, False)
            else:
                prev_w, prev_non_off, prev_kind, from_structured = prev
                if from_structured:
                    # Preserve explicit structured severity unless legacy text introduces a critical trigger.
                    new_w = max(prev_w, _SEVERITY_WEIGHTS["critical"]) if is_crit else prev_w
                    new_non_off = prev_non_off or is_crit
                    combined[target_key] = (new_w, new_non_off, prev_kind, True)
                else:
                    # Merge two legacy items: keep highest weight and concrete classification.
                    new_kind = (
                        "concrete"
                        if (prev_kind == "concrete" or effective_kind == "concrete")
                        else prev_kind
                    )
                    combined[target_key] = (
                        max(prev_w, legacy_w),
                        prev_non_off or legacy_non_off,
                        new_kind,
                        False,
                    )

    for weight, is_non_off, bucket_kind, _from_structured in combined.values():
        if is_non_off:
            non_offsettable_risk += weight
        elif bucket_kind in _INFO_GAP_BUCKET_CAPS:
            offsettable_gap_by_bucket[bucket_kind] += weight
        else:
            offsettable_concrete_risk += weight

    capped_gap_risk = sum(
        min(_INFO_GAP_BUCKET_CAPS[bucket], total)
        for bucket, total in offsettable_gap_by_bucket.items()
    )
    offsettable_risk = offsettable_concrete_risk + capped_gap_risk

    mitigation_credit = min(12, len(critic.strengths) * 4)
    mitigated_offsettable = max(0, offsettable_risk - mitigation_credit)
    return clamp_score(non_offsettable_risk + mitigated_offsettable)


def normalize_cost_criterion(criterion: CriterionScore) -> tuple[CriterionScore, int, int]:
    """Preserve raw cost and return favorability-normalized CriterionScore.

    Returns (updated_criterion, raw_cost, favorability_score).
    """
    if criterion.raw_score is not None:
        raw_cost = clamp_score(criterion.raw_score)
        favorability = clamp_score(100 - raw_cost)
    else:
        favorability = clamp_score(criterion.score)
        raw_cost = clamp_score(100 - favorability)

    updated = criterion.model_copy(
        update={
            "score": favorability,
            "raw_score": raw_cost,
            "is_cost_dimension": True,
        }
    )
    return updated, raw_cost, favorability


class DecisionEngine:
    """Deterministic weighted scoring, verdict, and confidence engine."""

    def __init__(self, risk_penalty_weight: float = DEFAULT_RISK_PENALTY_WEIGHT) -> None:
        if not (0.0 <= risk_penalty_weight <= 1.0):
            raise ValueError("risk_penalty_weight must be between 0.0 and 1.0.")
        self.risk_penalty_weight = risk_penalty_weight

    @staticmethod
    def get_weights(category: str) -> tuple[str, dict[str, float]]:
        """Return (resolved_category, weight_dict), falling back to General Software Engineering."""
        if category in CATEGORY_WEIGHTS:
            return category, CATEGORY_WEIGHTS[category]
        normalized = category.strip().lower()
        for key, weights in CATEGORY_WEIGHTS.items():
            if key.lower() == normalized:
                return key, weights
        return DEFAULT_CATEGORY, CATEGORY_WEIGHTS[DEFAULT_CATEGORY]

    @staticmethod
    def calculate_confidence(
        profile: ProjectProfile,
        strategist: StrategistReport,
        critic: CriticReport,
        overall_score: int,
    ) -> tuple[int, Literal["High", "Medium", "Low"], str]:
        """Compute evaluation confidence (0-100) independently of project quality."""
        c_comp = clamp_score(profile.completeness_score)

        facts_count = len(profile.stated_facts)
        assumptions_count = len(profile.inferred_assumptions)
        total_claims = facts_count + assumptions_count
        c_evid = 20 if total_claims == 0 else clamp_score(100.0 * facts_count / total_claims)

        c_miss = max(0, 100 - 15 * len(profile.missing_information))

        # Cumulative consistency penalties, clamped strictly to [0, 100].
        c_cons = 100
        if strategist.technical_feasibility.score >= 80 and critic.overall_risk_score >= 75:
            c_cons -= 40
        if overall_score >= 75 and c_comp < 35:
            c_cons -= 25
        contradiction_count = sum(1 for item in profile.contradictions if item.strip())
        if contradiction_count > 0:
            c_cons -= min(60, contradiction_count * 20)
        c_cons = clamp_score(c_cons)

        conf_raw = 0.40 * c_comp + 0.30 * c_evid + 0.20 * c_miss + 0.10 * c_cons
        conf_score = clamp_score(conf_raw)

        if conf_score >= 75:
            band: Literal["High", "Medium", "Low"] = "High"
        elif conf_score >= 50:
            band = "Medium"
        else:
            band = "Low"

        contradiction_note = (
            f" [contradictions={contradiction_count}]" if contradiction_count > 0 else ""
        )
        trace = (
            f"Confidence={conf_score} ({band}) via "
            f"0.40*completeness({c_comp}) + 0.30*evidence({c_evid}) + "
            f"0.20*missing_info({c_miss}) + 0.10*consistency({c_cons}){contradiction_note}"
        )
        return conf_score, band, trace

    @staticmethod
    def determine_verdict(
        *,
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
    ) -> Literal["BUILD", "PIVOT", "KILL"]:
        """Apply mutually exclusive priority rules (KILL -> BUILD -> PIVOT)."""
        has_sufficient_evidence = completeness_score >= 50 and (
            stated_facts_count >= 3 or explicit_scope
        )

        # Priority 1: KILL guardrails
        # - Severe feasibility/usefulness/risk failures trigger KILL unconditionally.
        # - Low overall_score (< 45) and commodity-clone rules require sufficient evidence
        #   so underspecified or keyword-salad inputs receive PIVOT instead of an unjustified KILL.
        if (
            technical_feasibility < 30
            or practical_usefulness < 30
            or overall_risk_score >= 85
            or (overall_score < 45 and has_sufficient_evidence)
            or (
                is_commodity_clone
                and has_sufficient_evidence
                and innovation < 35
                and practical_usefulness < 40
            )
        ):
            return "KILL"

        # Priority 2: BUILD criteria (ADV-01: blocked by any unresolved critical
        # security or failure RiskFinding so positive prose cannot conceal a critical defect).
        if (
            not has_critical_blocker
            and overall_score >= 70
            and technical_feasibility >= 55
            and practical_usefulness >= 55
            and overall_risk_score < 75
        ):
            return "BUILD"

        # Priority 3: PIVOT (all remaining salvageable or underspecified cases)
        return "PIVOT"

    def evaluate(
        self,
        profile: ProjectProfile,
        strategist: StrategistReport,
        critic: CriticReport,
        *,
        is_commodity_clone: bool = False,
        explicit_scope: bool = False,
    ) -> DecisionSummary:
        """Compute deterministic DecisionSummary from typed v2 reports."""
        resolved_category, weights = self.get_weights(profile.category)

        # Normalize cost dimensions while preserving raw cost burden.
        comp_norm, comp_raw, comp_fav = normalize_cost_criterion(
            strategist.implementation_complexity
        )
        res_norm, res_raw, res_fav = normalize_cost_criterion(
            strategist.resource_requirements
        )

        scores: dict[str, int] = {
            "technical_feasibility": clamp_score(strategist.technical_feasibility.score),
            "innovation": clamp_score(strategist.innovation.score),
            "implementation_complexity": comp_fav,
            "scalability": clamp_score(strategist.scalability.score),
            "practical_usefulness": clamp_score(strategist.practical_usefulness.score),
            "resource_requirements": res_fav,
        }

        weighted_breakdown = {
            dim: round(weights[dim] * scores[dim], 2)
            for dim in weights
        }
        base_score = sum(weighted_breakdown.values())

        risk_score = clamp_score(critic.overall_risk_score)
        risk_penalty = round(self.risk_penalty_weight * risk_score, 2)
        overall_score = clamp_score(base_score - risk_penalty)
        rating_band = compute_rating_band(overall_score)

        has_critical_blocker = has_critical_blocker_finding(critic)
        verdict = self.determine_verdict(
            overall_score=overall_score,
            technical_feasibility=scores["technical_feasibility"],
            practical_usefulness=scores["practical_usefulness"],
            innovation=scores["innovation"],
            overall_risk_score=risk_score,
            completeness_score=clamp_score(profile.completeness_score),
            stated_facts_count=len(profile.stated_facts),
            explicit_scope=explicit_scope,
            is_commodity_clone=is_commodity_clone,
            has_critical_blocker=has_critical_blocker,
        )

        conf_score, confidence, conf_trace = self.calculate_confidence(
            profile, strategist, critic, overall_score
        )

        cost_adjustments = {
            "implementation_complexity": {
                "raw_cost": comp_raw,
                "normalized_favorability": comp_fav,
            },
            "resource_requirements": {
                "raw_cost": res_raw,
                "normalized_favorability": res_fav,
            },
        }

        terms = " + ".join(
            f"{weights[k]:.2f}*{scores[k]}" for k in weights
        )
        explanation = (
            f"Category='{resolved_category}'. "
            f"Base={base_score:.2f} ({terms}). "
            f"Cost normalization: implementation_complexity(raw={comp_raw} -> 100-{comp_raw}={comp_fav}), "
            f"resource_requirements(raw={res_raw} -> 100-{res_raw}={res_fav}). "
            f"RiskPenalty={risk_penalty:.2f} ({self.risk_penalty_weight:.2f}*{risk_score}). "
            f"Overall=clamp(round({base_score:.2f}-{risk_penalty:.2f}))={overall_score} ({rating_band}). "
            f"Verdict={verdict}. {conf_trace}."
        )

        rationale = build_decision_rationale(
            profile=profile,
            strategist=strategist,
            critic=critic,
            verdict=verdict,
            overall_score=overall_score,
            scores=scores,
            cost_adjustments=cost_adjustments,
            explicit_scope=explicit_scope,
            is_commodity_clone=is_commodity_clone,
            has_critical_blocker=has_critical_blocker,
        )

        return DecisionSummary(
            overall_score=overall_score,
            rating_band=rating_band,
            verdict=verdict,
            confidence=confidence,
            confidence_score=conf_score,
            risk_penalty=risk_penalty,
            weighted_breakdown=weighted_breakdown,
            cost_adjustments=cost_adjustments,
            calculation_explanation=explanation,
            decision_rationale=rationale,
        )
