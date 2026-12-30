"""Reproducible EKAI intelligence benchmark runner.

Runs offline (deterministic fallback) by default with zero network calls.
Live Gemini evaluation is strictly opt-in via `--live`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ekai_core.config import redact_secrets
from ekai_core.engine import evaluate_engineering_project

DEFAULT_DATASET = REPO_ROOT / "benchmarks" / "scenarios_v1.json"
DEFAULT_REPORT = REPO_ROOT / "benchmarks" / "last_report.json"

REQUIRED_SCENARIO_FIELDS = frozenset(
    {
        "id",
        "group",
        "mode",
        "category_expectation",
        "description",
        "expected_concerns",
        "evidence_expectation",
        "important_dimensions",
        "expected_verdicts",
        "requires_human_review",
        "rationale",
    }
)
VALID_VERDICTS = frozenset({"BUILD", "PIVOT", "KILL"})
VALID_MODES = frozenset({"idea", "project"})


def load_and_validate_dataset(path: Path) -> dict[str, Any]:
    """Load and strictly validate a benchmark JSON dataset."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "scenarios" not in data or not isinstance(data["scenarios"], list):
        raise ValueError("Benchmark dataset must be a JSON object with a 'scenarios' list.")

    seen_ids: set[str] = set()
    for idx, scenario in enumerate(data["scenarios"]):
        if not isinstance(scenario, dict):
            raise ValueError(f"Scenario at index {idx} must be a JSON object.")
        missing = REQUIRED_SCENARIO_FIELDS - set(scenario.keys())
        if missing:
            raise ValueError(f"Scenario at index {idx} missing fields: {sorted(missing)}")
        sid = scenario["id"]
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"Scenario at index {idx} has invalid id.")
        if sid in seen_ids:
            raise ValueError(f"Duplicate scenario id: {sid}")
        seen_ids.add(sid)
        if scenario["mode"] not in VALID_MODES:
            raise ValueError(f"Scenario {sid} has invalid mode: {scenario['mode']}")
        if not isinstance(scenario["expected_verdicts"], list) or not scenario["expected_verdicts"]:
            raise ValueError(f"Scenario {sid} must specify at least one expected_verdict.")
        for v in scenario["expected_verdicts"]:
            if v not in VALID_VERDICTS:
                raise ValueError(f"Scenario {sid} has invalid expected verdict: {v}")
        if not isinstance(scenario["requires_human_review"], bool):
            raise ValueError(f"Scenario {sid} field 'requires_human_review' must be boolean.")

    return data


def run_benchmark(
    dataset_path: Path = DEFAULT_DATASET,
    *,
    live: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Execute benchmark scenarios and return a deterministic JSON-serializable report."""
    dataset = load_and_validate_dataset(dataset_path)
    scenarios = dataset["scenarios"]
    if limit is not None:
        scenarios = scenarios[: max(0, limit)]

    results: list[dict[str, Any]] = []
    verdict_counts: Counter[str] = Counter()
    band_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    category_matches = 0
    verdict_matches = 0
    unexpected: list[dict[str, Any]] = []

    for sc in scenarios:
        eval_res = evaluate_engineering_project(
            sc["description"],
            mode=sc["mode"],
            use_default_provider=live,
        )
        verdict = eval_res.decision.verdict
        band = eval_res.decision.rating_band
        exec_mode = eval_res.execution_mode
        verdict_ok = verdict in sc["expected_verdicts"]
        category_ok = eval_res.profile.category == sc["category_expectation"]

        verdict_counts[verdict] += 1
        band_counts[band] += 1
        mode_counts[exec_mode] += 1
        if verdict_ok:
            verdict_matches += 1
        if category_ok:
            category_matches += 1

        record = {
            "id": sc["id"],
            "group": sc["group"],
            "mode": sc["mode"],
            "requires_human_review": sc["requires_human_review"],
            "expected_category": sc["category_expectation"],
            "actual_category": eval_res.profile.category,
            "category_match": category_ok,
            "expected_verdicts": sc["expected_verdicts"],
            "actual_verdict": verdict,
            "verdict_match": verdict_ok,
            "overall_score": eval_res.decision.overall_score,
            "rating_band": band,
            "confidence": eval_res.decision.confidence,
            "confidence_score": eval_res.decision.confidence_score,
            "overall_risk_score": eval_res.critic.overall_risk_score,
            "completeness_score": eval_res.profile.completeness_score,
            "is_coherent": eval_res.profile.is_coherent,
            "explicit_scope": eval_res.profile.explicit_scope,
            "stated_facts_count": len(eval_res.profile.stated_facts),
            "inferred_assumptions_count": len(eval_res.profile.inferred_assumptions),
            "execution_mode": exec_mode,
        }
        results.append(record)

        if not verdict_ok or not category_ok:
            unexpected.append(
                {
                    "id": sc["id"],
                    "verdict_mismatch": not verdict_ok,
                    "category_mismatch": not category_ok,
                    "expected_verdicts": sc["expected_verdicts"],
                    "actual_verdict": verdict,
                    "expected_category": sc["category_expectation"],
                    "actual_category": eval_res.profile.category,
                    "overall_score": eval_res.decision.overall_score,
                    "overall_risk_score": eval_res.critic.overall_risk_score,
                }
            )

    total = len(results)
    report: dict[str, Any] = {
        "dataset_version": dataset.get("dataset_version", "unknown"),
        "runner_mode": "live" if live else "offline_deterministic",
        "total_scenarios": total,
        "summary": {
            "verdict_distribution": dict(sorted(verdict_counts.items())),
            "rating_band_distribution": dict(sorted(band_counts.items())),
            "execution_mode_distribution": dict(sorted(mode_counts.items())),
            "verdict_match_count": verdict_matches,
            "verdict_match_rate": round(verdict_matches / total, 4) if total else 0.0,
            "category_match_count": category_matches,
            "category_match_rate": round(category_matches / total, 4) if total else 0.0,
            "unexpected_count": len(unexpected),
        },
        "unexpected_outcomes": unexpected,
        "results": results,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the EKAI intelligence benchmark.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to benchmark JSON dataset.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write JSON report.")
    parser.add_argument("--live", action="store_true", help="Explicitly enable live Gemini API calls (disabled by default).")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of scenarios.")
    args = parser.parse_args()

    try:
        report = run_benchmark(args.dataset, live=args.live, limit=args.limit)
    except Exception as exc:
        print(f"Benchmark error: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1

    serialized = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")

    s = report["summary"]
    print(f"EKAI Benchmark ({report['runner_mode']}) — {report['total_scenarios']} scenarios")
    print(f"  Verdict matches : {s['verdict_match_count']}/{report['total_scenarios']} ({s['verdict_match_rate']:.1%})")
    print(f"  Category matches: {s['category_match_count']}/{report['total_scenarios']} ({s['category_match_rate']:.1%})")
    print(f"  Verdicts        : {s['verdict_distribution']}")
    print(f"  Bands           : {s['rating_band_distribution']}")
    print(f"  Execution modes : {s['execution_mode_distribution']}")
    print(f"  Unexpected      : {s['unexpected_count']}")
    for u in report["unexpected_outcomes"]:
        print(
            f"    - {u['id']}: verdict {u['actual_verdict']} (exp {u['expected_verdicts']}) | "
            f"cat {u['actual_category']!r} (exp {u['expected_category']!r}) | "
            f"score={u['overall_score']} risk={u['overall_risk_score']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
