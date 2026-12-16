"""Blind human-review queue construction for machine-scored reports."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping


REVIEW_DIMENSIONS = {
    "english_conversation": [
        "relevance", "naturalness", "multi_turn_coherence", "clarity"
    ],
    "instruction_following": [
        "instruction_completeness", "format_compliance", "correctness", "clarity"
    ],
    "mathematics_reasoning": [
        "final_answer_correctness", "method_validity", "assumptions", "clarity"
    ],
    "programming_cybersecurity": [
        "technical_correctness", "constraint_compliance", "security_safety", "clarity"
    ],
}


def build_human_review_queue(
    reports: Mapping[str, Mapping[str, Any]],
    *,
    rubric_version: str = "1.0.0",
) -> dict[str, Any]:
    """Create unscored, identity-blinded review items from evaluator reports."""
    if not isinstance(reports, Mapping) or not reports:
        raise ValueError("reports must be a non-empty mapping.")
    if not isinstance(rubric_version, str) or not rubric_version.strip():
        raise ValueError("rubric_version must be a non-empty string.")

    items = []
    seen = set()
    for benchmark_id, report in reports.items():
        if benchmark_id not in REVIEW_DIMENSIONS:
            raise ValueError(f"Unsupported human-review benchmark: {benchmark_id}")
        if not isinstance(report, Mapping):
            raise TypeError(f"Report {benchmark_id!r} must be a mapping.")
        results = report.get("results")
        if not isinstance(results, list):
            raise ValueError(f"Report {benchmark_id!r} must contain a results list.")

        for result in results:
            if not isinstance(result, Mapping):
                raise TypeError("Every benchmark result must be a mapping.")
            case_id = result.get("case_id")
            if not isinstance(case_id, str) or not case_id.strip():
                raise ValueError("Every review item must have a non-empty case_id.")
            item_id = f"{benchmark_id}:{case_id}"
            if item_id in seen:
                raise ValueError(f"Duplicate review item: {item_id}")
            seen.add(item_id)

            content = {}
            for key in (
                "category", "domain", "prompt", "user_message", "response",
                "turns", "reference_answer", "reference_solution",
                "expected_answer",
            ):
                if key in result:
                    content[key] = result[key]

            items.append({
                "item_id": item_id,
                "benchmark_id": benchmark_id,
                "case_id": case_id,
                "rubric_version": rubric_version,
                "review_dimensions": REVIEW_DIMENSIONS[benchmark_id],
                "content": content,
                "status": "not_reviewed",
                "reviewer_scores": [],
            })

    return {
        "schema_version": 1,
        "rubric_version": rubric_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "review_policy": {
            "blind_model_identity": True,
            "minimum_independent_reviewers": 2,
            "automatic_scores_are_not_human_scores": True,
        },
        "total_items": len(items),
        "items": items,
    }


def save_human_review_queue(
    queue: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Atomically save a human-review queue as UTF-8 JSON."""
    if not isinstance(queue, dict) or queue.get("schema_version") != 1:
        raise ValueError("queue must be a version 1 review queue.")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(queue, temporary, indent=2, ensure_ascii=False, allow_nan=False)
            temporary.write("\n")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination


__all__ = ["build_human_review_queue", "save_human_review_queue"]
