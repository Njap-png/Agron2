"""Read-only provenance audit for Agron2 tokenizer training inputs."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


SOURCE_MAP = {
    "english.txt": [
        {"dataset": "alpaca_cleaned", "manifest": "alpaca_cleaned.json",
         "source_file": "english/alpaca_cleaned.txt", "records": 1000},
    ],
    "mathematics.txt": [
        {"dataset": "gsm8k", "manifest": "gsm8k.json",
         "source_file": "mathematics/gsm8k.txt", "records": 1000},
    ],
    "python.txt": [
        {"dataset": "nan_do_python", "manifest": "nan_do_python.json",
         "source_file": "python/nan_do_python.txt", "records": 1000},
    ],
    "javascript.txt": [
        {"dataset": "nan_do_javascript", "manifest": "nan_do_javascript.json",
         "source_file": "programming/nan_do_javascript.txt", "records": 1000},
    ],
    "cybersecurity.txt": [
        {"dataset": "heimdall_cybersecurity", "manifest": "heimdall_cybersecurity.json",
         "source_file": "cybersecurity/heimdall_cybersecurity.txt", "records": 1000},
    ],
    "science_physics.txt": [
        {"dataset": "physgym", "manifest": "physgym.json",
         "source_file": "science_physics/physgym.txt", "records": 97},
        {"dataset": "physics_reasoning_dataset", "manifest": "physics_reasoning_dataset.json",
         "source_file": "science_physics/physics_reasoning_dataset.txt", "records": 903},
    ],
}

REVIEW_FILES = {
    "alpaca_cleaned": "alpaca_cleaned_provenance_review.json",
    "gsm8k": "gsm8k_provenance_review.json",
}


def read_json(path):
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_source(dataset_manifest, review):
    """Describe evidence; never grant training approval."""
    if not dataset_manifest:
        return "source_manifest_missing"

    acquisition = dataset_manifest.get("status", "unknown")
    if acquisition != "completed":
        return "acquisition_incomplete"

    if review is None:
        return "pending_provenance_review"

    decision = review.get("review_decision", {})
    approval = decision.get("overall_approval_status", "unknown")
    eligibility = decision.get("training_eligibility", "unknown")

    if approval == "excluded":
        return "reviewed_excluded"
    if approval == "approved" and eligibility == "approved":
        return "review_says_approved_verify_scope"
    if approval == "candidate":
        return "candidate_held_pending_review"
    return "review_incomplete_or_unresolved"


def _revision_evidence(value, path="$"):
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if "revision" in key.lower() and item not in (None, "", False):
                found.append({"field": f"{path}.{key}", "value": item})
            elif isinstance(item, (dict, list)):
                found.extend(_revision_evidence(item, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, (dict, list)):
                found.extend(_revision_evidence(item, f"{path}[{index}]"))
    return found


def build_audit(project_root):
    root = Path(project_root)
    metadata_path = root / "data/processed_expanded/tokenizer_metadata.json"
    expanded_path = root / "data/manifests/processed_dataset_expanded_manifest.json"

    metadata = read_json(metadata_path)
    expanded = read_json(expanded_path)
    training_files = metadata.get("training_files", [])
    if not isinstance(training_files, list):
        raise ValueError("tokenizer_metadata.training_files must be a list.")

    files_report = []
    sources_report = []
    warnings = []

    for entry in training_files:
        if not isinstance(entry, dict):
            warnings.append("A tokenizer training_files entry is not an object.")
            continue

        relative_path = entry.get("path", "")
        file_path = root / relative_path
        exists = file_path.is_file()
        actual_size = file_path.stat().st_size if exists else None
        actual_hash = sha256_file(file_path) if exists else None
        expected_size = entry.get("size_bytes")
        expected_hash = entry.get("sha256")

        integrity = (
            "verified"
            if exists and actual_size == expected_size and actual_hash == expected_hash
            else "missing_file" if not exists
            else "metadata_mismatch"
        )

        basename = Path(relative_path.replace("\\", "/")).name
        mapped_sources = SOURCE_MAP.get(basename, [])
        files_report.append({
            "tokenizer_file": relative_path,
            "exists": exists,
            "expected_size_bytes": expected_size,
            "actual_size_bytes": actual_size,
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "integrity_status": integrity,
            "mapped_source_count": len(mapped_sources),
        })

        if not mapped_sources:
            warnings.append(f"No source mapping is defined for {relative_path}.")

        for mapping in mapped_sources:
            manifest_path = root / "data/manifests" / mapping["manifest"]
            dataset_manifest = read_json(manifest_path) if manifest_path.is_file() else None

            review_name = REVIEW_FILES.get(mapping["dataset"])
            review_path = root / "data/manifests" / review_name if review_name else None
            review = read_json(review_path) if review_path and review_path.is_file() else None

            subjects = expanded.get("subjects", {})
            subject_key = {
                "english": "english",
                "mathematics": "mathematics",
                "python": "python",
                "javascript": "javascript",
                "cybersecurity": "cybersecurity",
                "science_physics": "science_physics",
            }.get(Path(mapping["source_file"]).parts[0])
            subject_data = subjects.get(subject_key, {}) if subject_key else {}
            subject_text = json.dumps(subject_data, ensure_ascii=False)
            traceable_in_expanded_manifest = mapping["source_file"] in subject_text

            license_declared = dataset_manifest.get("license") if dataset_manifest else None
            revision_evidence = _revision_evidence(review or {})
            if not revision_evidence:
                revision_evidence = _revision_evidence(dataset_manifest or {})

            status = classify_source(dataset_manifest, review)
            sources_report.append({
                "dataset": mapping["dataset"],
                "tokenizer_file": relative_path,
                "processed_source_file": mapping["source_file"],
                "records_in_tokenizer_corpus": mapping["records"],
                "processed_manifest_reference_found": traceable_in_expanded_manifest,
                "dataset_manifest": f"data/manifests/{mapping['manifest']}",
                "dataset_manifest_present": dataset_manifest is not None,
                "acquisition_status": dataset_manifest.get("status") if dataset_manifest else None,
                "license_declaration": license_declared,
                "review_file": f"data/manifests/{review_name}" if review_name else None,
                "review_present": review is not None,
                "review_decision": (
                    review.get("review_decision", {}) if review else None
                ),
                "revision_evidence": revision_evidence,
                "provenance_status": status,
                "training_approval_granted_by_this_audit": False,
            })

    counts = {}
    for source in sources_report:
        key = source["provenance_status"]
        counts[key] = counts.get(key, 0) + 1

    report = {
        "report_type": "agron2_tokenizer_training_data_provenance_audit",
        "format_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "read_only_audit": True,
        "tokenizer": {
            "model_name": metadata.get("model_name"),
            "tokenizer_type": metadata.get("tokenizer_type"),
            "vocab_size": metadata.get("vocab_size"),
            "configured_vocab_size": metadata.get("configured_vocab_size"),
            "metadata_file": "data/processed_expanded/tokenizer_metadata.json",
        },
        "summary": {
            "tokenizer_training_files": len(files_report),
            "files_integrity_verified": sum(
                item["integrity_status"] == "verified" for item in files_report
            ),
            "source_entries": len(sources_report),
            "source_status_counts": counts,
            "training_eligibility_established": False,
        },
        "tokenizer_files": files_report,
        "sources": sources_report,
        "warnings": warnings,
        "limitations": [
            "Matching file size and SHA-256 proves local file integrity, not licensing or permission.",
            "An import manifest license label is a declaration, not independent license verification.",
            "A completed download does not establish training eligibility.",
            "A processed manifest mapping does not independently prove upstream record-level provenance.",
            "Tokenizer training data history is reported; this audit does not decide whether existing tokenizer weights may be retained or used.",
            "No source is approved, excluded, downloaded, modified, or assigned a corpus split by this audit.",
        ],
        "decision": "Provenance evidence is incomplete; do not treat this report as training authorization.",
    }
    return report


def write_report(project_root, output_path=None):
    root = Path(project_root)
    report = build_audit(root)
    destination = Path(output_path) if output_path else (
        root / "data/manifests/tokenizer_provenance_audit.json"
    )
    if not destination.is_absolute():
        destination = root / destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination, report


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    destination, result = write_report(project)
    print(f"Audit report: {destination}")
    print(json.dumps(result["summary"], indent=2))
    print(result["decision"])
