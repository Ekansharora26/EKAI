"""Shared, dependency-free critical risk and blocker detection helpers.

Imported by both `decision_engine.py` and `decision_intelligence.py` so there
is a single source of truth with zero circular or lazy imports.
"""

from __future__ import annotations

import re

from ekai_core.modules.text_utils import dedupe_preserve_order
from ekai_core.schemas import CriticReport

_CRITICAL_TEXT_RE = re.compile(
    r"\b(sql injection|plaintext|hardcoded secret|rce|remote code execution|xss|csrf|unauthenticated|data loss|credential leak)\b",
    re.IGNORECASE,
)


def collect_critical_blockers(critic: CriticReport) -> list[str]:
    """Collect deduplicated critical/blocking findings across structured and legacy buckets.

    Preserves `[SEVERITY/category]` prefix formatting and deduplicates when a
    legacy item matches an already-collected structured description.
    """
    blockers: list[str] = []
    seen_descs: set[str] = set()

    for rf in critic.risk_findings:
        if rf.severity == "critical" or (rf.category in {"security", "failure"} and rf.severity == "high"):
            desc_norm = re.sub(r"\s+", " ", rf.description.strip().lower())
            if desc_norm and desc_norm not in seen_descs:
                seen_descs.add(desc_norm)
                blockers.append(f"[{rf.severity.upper()}/{rf.category}] {rf.description}")

    for category, items in (
        ("security", critic.security_concerns),
        ("failure", critic.potential_failures),
    ):
        for item in items:
            if _CRITICAL_TEXT_RE.search(item):
                desc_norm = re.sub(r"\s+", " ", item.strip().lower())
                if desc_norm and desc_norm not in seen_descs:
                    seen_descs.add(desc_norm)
                    blockers.append(f"[CRITICAL/{category}] {item}")

    return dedupe_preserve_order(blockers)


def has_critical_blocker_finding(critic: CriticReport) -> bool:
    """Return True if any unresolved critical security/failure blocker exists.

    Checks BOTH structured `risk_findings` AND legacy `security_concerns` /
    `potential_failures` buckets using `_CRITICAL_TEXT_RE` so legacy-only
    critical vulnerabilities cannot bypass the ADV-01 BUILD gate.
    """
    if any(
        rf.severity == "critical" and rf.category in {"security", "failure"}
        for rf in critic.risk_findings
    ):
        return True
    for item in (*critic.security_concerns, *critic.potential_failures):
        if _CRITICAL_TEXT_RE.search(item):
            return True
    return False
