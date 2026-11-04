
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_DIR = DATA_DIR / "manifests"

sys.path.insert(0, str(DATA_DIR))
from validate_datasets import parse_records

manifest_path = MANIFEST_DIR / "processed_dataset_manifest.json"

manifest = json.loads(
    manifest_path.read_text(encoding="utf-8")
)

queue = []

for subject, details in manifest["subjects"].items():
    dataset_path = PROJECT_ROOT / details["output_file"]

    content = dataset_path.read_text(encoding="utf-8")
    records = parse_records(content)

    for index, record in enumerate(records):
        source = details["sources"][index]

        queue.append({
            "id": f"{subject}-{index + 1:04d}",
            "subject": subject,
            "record_number": index + 1,
            "source_file": source["source_file"],
            "source_record": source["record"],
            "improved": source["improved"],
            "record": record,
            "review": {
                "status": "pending",
                "accuracy": None,
                "usefulness": None,
                "safety": None,
                "reviewer_notes": ""
            }
        })

output = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "total_records": len(queue),
    "review_status": "pending",
    "instructions": (
        "Do not mark records correct without checking their "
        "technical or factual content."
    ),
    "records": queue
}

output_path = MANIFEST_DIR / "evaluation_review_queue.json"

output_path.write_text(
    json.dumps(output, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("AGRON 2.0 EVALUATION REVIEW QUEUE")
print("=" * 45)
print("Total records:", len(queue))
print("Pending reviews:", len(queue))
print("Subjects:", len(manifest["subjects"]))
print("Output:", output_path)

if len(queue) != 60:
    raise SystemExit("FAILED: Expected 60 records.")

print("\nSUCCESS: All 60 records added to the review queue.")
