import json
from collections import Counter
from pathlib import Path

SOURCE = Path("data/staging/codesearchnet_dataset_intelligence_v2/prioritized_review_queue_v2.jsonl")
OUTPUT = Path("data/staging/codesearchnet_dataset_intelligence_v3")
QUEUE = OUTPUT / "prioritized_review_queue_v3.jsonl"

WEIGHTS = {
    "syntax_parser_review": 30,
    "bundle_marker_detected": 25,
    "generated_notice_detected": 20,
    "path_review_required": 15,
    "low_quality_score": 20,
    "medium_quality_score": 8,
    "other_quality_review": 5,
}

def score_record(record):
    flags = set(record["priority_flags"])
    components = {}

    if "syntax_parser_review" in flags:
        components["syntax_parser_review"] = 30

    artifact_signals = []
    if "bundle_marker_detected" in flags:
        artifact_signals.append("bundle_marker_detected")
    if "generated_notice_detected" in flags:
        artifact_signals.append("generated_notice_detected")
    if artifact_signals:
        components["artifact_review"] = max(
            WEIGHTS[x] for x in artifact_signals
        )

    if (
        "path_review_required" in flags
        or "special_path_category" in flags
    ):
        components["path_review"] = 15

    if "low_quality_score" in flags:
        components["quality_review"] = 20
    elif "medium_quality_score" in flags:
        components["quality_review"] = 8
    elif "quality_review_reasons_present" in flags:
        components["quality_review"] = 5

    return min(100, sum(components.values())), components, artifact_signals

def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    OUTPUT.mkdir(parents=True)
    records = []
    ids = set()

    with SOURCE.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            record = json.loads(line)
            for field in (
                "document_id", "priority_flags", "quality_score",
                "quality_band", "review_category", "priority_score",
                "review_batch", "training_approved",
                "legal_approval_granted", "review_status"
            ):
                if field not in record:
                    raise ValueError(
                        f"Missing {field} at source line {line_number}"
                    )

            doc_id = record["document_id"]
            if doc_id in ids:
                raise ValueError(f"Duplicate document_id: {doc_id}")
            ids.add(doc_id)

            if record["review_status"] != "pending_review":
                raise ValueError(f"Unexpected review status: {doc_id}")
            if record["training_approved"] is not False:
                raise ValueError(f"Training approval found: {doc_id}")
            if record["legal_approval_granted"] is not False:
                raise ValueError(f"Legal approval found: {doc_id}")

            score, components, artifact_signals = score_record(record)

            record["priority_score_v2"] = record["priority_score"]
            record["review_batch_v2"] = record["review_batch"]
            record["priority_score_v3"] = score
            record["priority_components_v3"] = components
            record["artifact_review_signals_v3"] = artifact_signals
            record["priority_score"] = score
            record["training_blocked"] = True
            records.append(record)

    # Stable ordering: priority descending; source order breaks ties.
    records.sort(key=lambda r: r["priority_score"], reverse=True)

    distribution = Counter()
    languages = Counter()
    categories = Counter()
    batch_manifest = []

    with QUEUE.open("w", encoding="utf-8", newline="\n") as target:
        for index, record in enumerate(records):
            batch_number = index // 500 + 1
            record["review_batch_v3"] = batch_number
            record["review_batch"] = batch_number

            target.write(json.dumps(
                record, ensure_ascii=False, separators=(",", ":")
            ) + "\n")

            distribution[str(record["priority_score"])] += 1
            languages[record["language"]] += 1
            categories[record["review_category"]] += 1

    for batch_number in range(1, (len(records) + 499) // 500 + 1):
        batch = records[(batch_number - 1) * 500:batch_number * 500]
        batch_manifest.append({
            "batch_number": batch_number,
            "record_count": len(batch),
            "first_priority_score": batch[0]["priority_score"],
            "last_priority_score": batch[-1]["priority_score"],
            "languages": dict(Counter(r["language"] for r in batch)),
            "review_status": "pending_review",
        })

    manifest = {
        "version": 3,
        "source": str(SOURCE),
        "total_records": len(records),
        "batch_size": 500,
        "priority_score_distribution": dict(
            sorted(distribution.items(), key=lambda item: int(item[0]), reverse=True)
        ),
        "technical_priority_weights": WEIGHTS,
        "scoring_rules": {
            "artifact_review": "maximum applicable artifact signal weight",
            "path_review": "path and special-path flags count once",
            "quality_review": "low, medium, or other warning; mutually exclusive",
            "non_ordinary_review_category": "routing only; no additive score",
            "license_review": "separate mandatory legal gate",
        },
        "language_counts": dict(languages),
        "review_category_counts": dict(categories),
        "review_batches": batch_manifest,
        "safety": {
            "all_pending_review": True,
            "training_approved": False,
            "legal_approval_granted": False,
            "training_blocked": True,
            "source_code_executed": False,
        },
    }

    (OUTPUT / "dataset_intelligence_v3_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "DATASET INTELLIGENCE V3 REPORT",
        "=" * 65,
        f"Total records: {len(records):,}",
        f"Review batches: {len(batch_manifest)}",
        "",
        "PRIORITY SCORE DISTRIBUTION",
    ]
    for score, count in sorted(
        distribution.items(), key=lambda item: int(item[0]), reverse=True
    ):
        lines.append(f"Score {score}: {count:,} ({count / len(records):.2%})")

    lines += ["", "LANGUAGE COUNTS"]
    lines += [f"{k}: {v:,}" for k, v in sorted(languages.items())]
    lines += [
        "",
        "SCORING RULES",
        "Path signals count once.",
        "Artifact signals use the highest applicable weight.",
        "Quality levels are mutually exclusive.",
        "Non-ordinary category is routing information only.",
        "License review remains a separate mandatory gate.",
        "",
        "SAFETY",
        "All records remain pending review.",
        "Training approval: NO",
        "Legal approval: NO",
        "Training started: NO",
        "Source datasets modified: NO",
        "Source code executed: NO",
    ]
    (OUTPUT / "dataset_intelligence_v3_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    print("V3 BUILD COMPLETE")
    print("Records:", len(records))
    print("Batches:", len(batch_manifest))
    print("Score distribution:", dict(distribution))
    print("Languages:", dict(languages))
    print("Output:", OUTPUT)
    print("V1 MODIFIED: NO")
    print("V2 MODIFIED: NO")
    print("SOURCE DATA MODIFIED: NO")
    print("APPROVALS GRANTED: NO")
    print("TRAINING STARTED: NO")

if __name__ == "__main__":
    main()
