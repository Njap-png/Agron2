"""Descriptive comparison of versioned evaluation reports."""

from __future__ import annotations

import math
from typing import Any, Mapping


SUMMARY_METRICS = {
    "english_conversation": ("scenario_compliance_rate", "overall_compliance"),
    "instruction_following": ("case_compliance_rate", "overall_compliance"),
    "mathematics_reasoning": ("accuracy",),
    "programming_cybersecurity": ("accuracy", "concept_score"),
}


def _number(value: Any, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric or null.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite.")
    return value


def compare_evaluation_reports(
    baseline_reports: Mapping[str, Mapping[str, Any]],
    candidate_reports: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare shared summary metrics without inventing release thresholds."""
    if not isinstance(baseline_reports, Mapping) or not isinstance(candidate_reports, Mapping):
        raise TypeError("baseline_reports and candidate_reports must be mappings.")
    if not baseline_reports and not candidate_reports:
        raise ValueError("At least one baseline or candidate report is required.")

    comparisons = {}
    for benchmark_id in sorted(set(baseline_reports) | set(candidate_reports)):
        if benchmark_id not in SUMMARY_METRICS:
            raise ValueError(f"Unsupported evaluation benchmark: {benchmark_id}")
        baseline = baseline_reports.get(benchmark_id)
        candidate = candidate_reports.get(benchmark_id)
        if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping):
            comparisons[benchmark_id] = {"status": "missing_baseline_or_candidate"}
            continue
        baseline_summary = baseline.get("summary")
        candidate_summary = candidate.get("summary")
        if not isinstance(baseline_summary, Mapping) or not isinstance(candidate_summary, Mapping):
            raise ValueError(f"{benchmark_id} reports must contain summary mappings.")

        metrics = {}
        for metric in SUMMARY_METRICS[benchmark_id]:
            before = _number(baseline_summary.get(metric), f"{benchmark_id}.{metric}")
            after = _number(candidate_summary.get(metric), f"{benchmark_id}.{metric}")
            delta = after - before if before is not None and after is not None else None
            relative = (
                delta / abs(before)
                if delta is not None and before != 0 else None
            )
            metrics[metric] = {
                "baseline": before,
                "candidate": after,
                "absolute_delta": delta,
                "relative_delta": relative,
            }

        comparisons[benchmark_id] = {
            "status": "compared",
            "metrics": metrics,
            "baseline_revision": (
                baseline.get("run_metadata", {}).get("source_revision")
                if isinstance(baseline.get("run_metadata"), Mapping) else None
            ),
            "candidate_revision": (
                candidate.get("run_metadata", {}).get("source_revision")
                if isinstance(candidate.get("run_metadata"), Mapping) else None
            ),
        }

    return {
        "schema_version": 1,
        "comparison_policy": "descriptive_only_no_automatic_release_threshold",
        "interpretation": (
            "Metric deltas are descriptive. Small benchmark samples, heuristic "
            "scoring, and unreviewed subjective dimensions do not support broad "
            "quality or statistical-significance claims."
        ),
        "benchmarks": comparisons,
    }


__all__ = ["compare_evaluation_reports"]
