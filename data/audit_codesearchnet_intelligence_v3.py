import json
from collections import Counter
from pathlib import Path

SOURCE = Path("data/staging/codesearchnet_dataset_intelligence_v2/prioritized_review_queue_v2.jsonl")
RESULT = Path("data/staging/codesearchnet_dataset_intelligence_v3/prioritized_review_queue_v3.jsonl")
AUDIT = Path("data/staging/codesearchnet_dataset_intelligence_v3_audit")

def independent_score(record):
    flags = set(record["priority_flags"])
    score = 0
    components = {}

    if "syntax_parser_review" in flags:
        components["syntax_parser_review"] = 30

    artifact_weights = []
    if "bundle_marker_detected" in flags:
        artifact_weights.append(25)
    if "generated_notice_detected" in flags:
        artifact_weights.append(20)
    if artifact_weights:
        components["artifact_review"] = max(artifact_weights)

    if {"path_review_required", "special_path_category"} & flags:
        components["path_review"] = 15

    if "low_quality_score" in flags:
        components["quality_review"] = 20
    elif "medium_quality_score" in flags:
        components["quality_review"] = 8
    elif "quality_review_reasons_present" in flags:
        components["quality_review"] = 5

    score = sum(components.values())
    return min(100, score), components

def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)

def main():
    AUDIT.mkdir(parents=True)
    source_by_id = {}
    result_by_id = {}
    checks = {}
    errors = []

    for record in read_jsonl(SOURCE):
        doc_id = record["document_id"]
        if doc_id in source_by_id:
            errors.append(f"Duplicate source ID: {doc_id}")
        source_by_id[doc_id] = record

    ordered = list(read_jsonl(RESULT))
    for record in ordered:
        doc_id = record["document_id"]
        if doc_id in result_by_id:
            errors.append(f"Duplicate v3 ID: {doc_id}")
        result_by_id[doc_id] = record

    checks["expected_source_count"] = len(source_by_id) == 188289
    checks["expected_v3_count"] = len(ordered) == len(source_by_id)
    checks["unique_v3_ids"] = len(result_by_id) == len(ordered)
    checks["no_missing_ids"] = set(source_by_id) == set(result_by_id)

    changed_fields = {
        "priority_score", "review_batch", "priority_score_v2",
        "review_batch_v2", "priority_score_v3",
        "priority_components_v3", "artifact_review_signals_v3",
        "review_batch_v3", "training_blocked",
    }

    score_errors = 0
    component_errors = 0
    preservation_errors = 0
    safety_errors = 0
    order_errors = 0
    distribution = Counter()
    languages = Counter()
    batch_counts = Counter()

    for doc_id, original in source_by_id.items():
        result = result_by_id.get(doc_id)
        if result is None:
            continue

        expected_score, expected_components = independent_score(original)
        if result.get("priority_score") != expected_score:
            score_errors += 1
        if result.get("priority_score_v3") != expected_score:
            score_errors += 1
        if result.get("priority_components_v3") != expected_components:
            component_errors += 1

        for key, value in original.items():
            if key not in changed_fields and result.get(key) != value:
                preservation_errors += 1
                break

        if result.get("priority_score_v2") != original["priority_score"]:
            preservation_errors += 1
        if result.get("review_batch_v2") != original["review_batch"]:
            preservation_errors += 1

        if (
            result.get("review_status") != "pending_review"
            or result.get("training_approved") is not False
            or result.get("legal_approval_granted") is not False
            or result.get("training_blocked") is not True
        ):
            safety_errors += 1

        distribution[str(expected_score)] += 1
        languages[result["language"]] += 1
        batch_counts[result["review_batch_v3"]] += 1

    for previous, current in zip(ordered, ordered[1:]):
        if previous["priority_score"] < current["priority_score"]:
            order_errors += 1

    checks["all_scores_independently_recalculate"] = score_errors == 0
    checks["all_components_match"] = component_errors == 0
    checks["source_fields_preserved"] = preservation_errors == 0
    checks["no_approval_or_training_violations"] = safety_errors == 0
    checks["priority_order_descending"] = order_errors == 0
    checks["batch_numbers_contiguous"] = (
        sorted(batch_counts) == list(range(1, len(batch_counts) + 1))
    )
    checks["batch_sizes_valid"] = all(
        1 <= count <= 500 for count in batch_counts.values()
    )
    checks["scores_within_0_100"] = all(
        0 <= int(score) <= 100 for score in distribution
    )

    passed = all(checks.values()) and not errors
    report = {
        "audit": "Dataset Intelligence V3 independent verification",
        "source_records": len(source_by_id),
        "v3_records": len(ordered),
        "score_recalculation_errors": score_errors,
        "component_mismatches": component_errors,
        "source_preservation_errors": preservation_errors,
        "safety_violations": safety_errors,
        "sort_order_errors": order_errors,
        "priority_score_distribution": dict(
            sorted(distribution.items(), key=lambda item: int(item[0]), reverse=True)
        ),
        "language_counts": dict(languages),
        "batch_count": len(batch_counts),
        "checks": checks,
        "errors": errors,
        "all_checks_passed": passed,
        "source_modified": False,
        "code_executed": False,
        "approvals_granted": False,
        "training_started": False,
    }

    (AUDIT / "dataset_intelligence_v3_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "DATASET INTELLIGENCE V3 INDEPENDENT AUDIT",
        "=" * 60,
        f"Source records: {len(source_by_id):,}",
        f"V3 records: {len(ordered):,}",
        f"Score recalculation errors: {score_errors}",
        f"Component mismatches: {component_errors}",
        f"Source preservation errors: {preservation_errors}",
        f"Safety violations: {safety_errors}",
        f"Sort order errors: {order_errors}",
        "",
        "CHECKS:",
    ]
    lines += [f"{name}: {'PASS' if value else 'FAIL'}" for name, value in checks.items()]
    lines += [
        "",
        f"ALL CHECKS PASSED: {passed}",
        "SOURCE MODIFIED: NO",
        "CODE EXECUTED: NO",
        "APPROVALS GRANTED: NO",
        "TRAINING STARTED: NO",
    ]
    (AUDIT / "dataset_intelligence_v3_audit_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    print("\n".join(lines))
    print("Audit output:", AUDIT)
    if not passed:
        raise SystemExit("V3 AUDIT FAILED — do not use this candidate.")

if __name__ == "__main__":
    main()
