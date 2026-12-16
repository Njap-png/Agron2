
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

REPORT_PATH = MANIFEST_DIR / "quality_report.json"

SUBJECTS = {
    "english": ["english/alpaca_cleaned.txt"],
    "mathematics": ["mathematics/gsm8k.txt"],
    "python": ["python/nan_do_python.txt"],
    "javascript": ["programming/nan_do_javascript.txt"],
    "cybersecurity": ["cybersecurity/heimdall_cybersecurity.txt"],
    "science_physics": [
        "science_physics/physgym.txt",
        "science_physics/physics_reasoning_dataset.txt",
    ],
}

MIN_QUESTION_LENGTH = 20
MIN_ANSWER_LENGTH = 20
MAX_EXAMPLE_LENGTH = 20000


def normalize(text):
    """Normalize text for duplicate detection."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def parse_records(content):
    """Split records at User: markers and preserve leading System instructions."""
    import re

    matches = list(re.finditer(r"(?m)^User:", content))

    if not matches:
        return []

    prefix = content[:matches[0].start()].strip()
    records = []

    for index, match in enumerate(matches):
        record_end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(content)
        )

        record = content[match.start():record_end].strip()

        if index == 0 and prefix:
            record = prefix + "\n" + record

        records.append(record)

    return records

def inspect_record(record):
    """Extract and validate the question and answer."""
    result = {
        "valid": True,
        "issues": [],
        "question": "",
        "answer": "",
        "length": len(record),
    }

    user_match = re.search(r"(?m)^User:", record)

    if not user_match:
        result["valid"] = False
        result["issues"].append("Missing User section")
        return result

    record = record[user_match.start():]

    if not re.search(r"(?m)^Assistant:\s*", record):
        result["valid"] = False
        result["issues"].append("Missing Assistant section")
        return result

    parts = re.split(
        r"(?m)^Assistant:\s*",
        record,
        maxsplit=1,
    )

    question_section = parts[0][len("User:"):].strip()
    answer_section = parts[1].strip()

    # Remove optional context from the question.
    question = re.split(
        r"(?m)^Additional context:\s*",
        question_section,
        maxsplit=1,
    )[0].strip()

    result["question"] = question
    result["answer"] = answer_section

    if not question:
        result["valid"] = False
        result["issues"].append("Empty question")
    elif len(question) < MIN_QUESTION_LENGTH:
        result["issues"].append("Very short question")

    if not answer_section:
        result["valid"] = False
        result["issues"].append("Empty answer")
    elif len(answer_section) < MIN_ANSWER_LENGTH:
        result["issues"].append("Very short answer")

    if len(record) > MAX_EXAMPLE_LENGTH:
        result["issues"].append("Unusually long example")

    return result


def load_file_provenance(source_path, relative_path):
    """Return observed file identity and available acquisition metadata."""
    source_path = Path(source_path)
    source_bytes = source_path.read_bytes()
    acquisition_path = MANIFEST_DIR / f"{source_path.stem}.json"

    acquisition = None
    if acquisition_path.is_file():
        acquisition = json.loads(
            acquisition_path.read_text(encoding="utf-8")
        )
        if not isinstance(acquisition, dict):
            raise ValueError(
                f"Acquisition manifest must contain a JSON object: {acquisition_path}"
            )

        declared_output = acquisition.get("output_file")
        if declared_output:
            declared_path = Path(declared_output)
            if not declared_path.is_absolute():
                declared_path = PROJECT_ROOT / declared_path

            if declared_path.resolve() != source_path.resolve():
                raise ValueError(
                    "Acquisition manifest output_file does not match "
                    f"the source file: {source_path}"
                )

    source_document_ids = None
    if acquisition is not None and "source_document_ids" in acquisition:
        source_document_ids = acquisition["source_document_ids"]
        if not isinstance(source_document_ids, list):
            raise ValueError("source_document_ids must be a list.")
        for value in source_document_ids:
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(
                    "source_document_ids entries must be null or non-empty strings."
                )

    return {
        "file": str(relative_path),
        "source_id": acquisition.get("source_id") if acquisition else None,
        "dataset_name": acquisition.get("dataset_name") if acquisition else source_path.stem,
        "repository": acquisition.get("repository") if acquisition else None,
        "source_revision": acquisition.get("source_revision") if acquisition else None,
        "source_url": acquisition.get("dataset_card") if acquisition else None,
        "configuration": acquisition.get("configuration") if acquisition else None,
        "split": acquisition.get("split") if acquisition else None,
        "license": acquisition.get("license") if acquisition else None,
        "acquisition_status": acquisition.get("status") if acquisition else None,
        "source_document_id": None,
        "source_document_ids": source_document_ids,
        "content_bytes": len(source_bytes),
        "content_sha256": hashlib.sha256(source_bytes).hexdigest(),
    }


def main():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "thresholds": {
            "minimum_question_characters": MIN_QUESTION_LENGTH,
            "minimum_answer_characters": MIN_ANSWER_LENGTH,
            "maximum_example_characters": MAX_EXAMPLE_LENGTH,
        },
        "summary": {},
        "subjects": {},
        "duplicates": [],
        "missing_files": [],
    }

    global_hashes = {}
    total_source_document_ids = 0
    mapped_source_document_ids = 0
    total_records = 0
    total_valid = 0
    total_issues = 0

    for subject, relative_paths in SUBJECTS.items():
        subject_report = {
            "files": [],
            "records": 0,
            "valid_records": 0,
            "invalid_records": 0,
            "warnings": 0,
            "duplicate_records": 0,
            "issues": {},
        }

        for relative_path in relative_paths:
            path = RAW_DIR / relative_path

            if not path.exists():
                report["missing_files"].append(str(path))
                continue

            provenance = load_file_provenance(path, relative_path)
            content = path.read_text(encoding="utf-8")
            records = parse_records(content)
            source_ids = provenance["source_document_ids"]
            if source_ids is not None and len(source_ids) != len(records):
                raise ValueError(
                    "source_document_ids count must match parsed record count "
                    f"for {relative_path}: {len(source_ids)} != {len(records)}"
                )

            file_report = {
                **provenance,
                "records": len(records),
                "valid_records": 0,
                "invalid_records": 0,
                "record_provenance": [],
            }

            for index, record in enumerate(records, start=1):
                source_ids = provenance["source_document_ids"]
                source_document_id = (
                    source_ids[index - 1]
                    if source_ids is not None and index <= len(source_ids)
                    else None
                )
                file_report["record_provenance"].append({
                    "record": index,
                    "source_document_id": source_document_id,
                })
                total_source_document_ids += 1
                if source_document_id is not None:
                    mapped_source_document_ids += 1
                result = inspect_record(record)

                subject_report["records"] += 1
                total_records += 1

                if result["valid"]:
                    subject_report["valid_records"] += 1
                    file_report["valid_records"] += 1
                    total_valid += 1
                else:
                    subject_report["invalid_records"] += 1
                    file_report["invalid_records"] += 1

                for issue in result["issues"]:
                    subject_report["issues"][issue] = (
                        subject_report["issues"].get(issue, 0) + 1
                    )
                    subject_report["warnings"] += 1
                    total_issues += 1

                # Detect duplicate question-and-answer pairs.
                if result["question"] and result["answer"]:
                    normalized = (
                        normalize(result["question"])
                        + "\n"
                        + normalize(result["answer"])
                    )

                    digest = hashlib.sha256(
                        normalized.encode("utf-8")
                    ).hexdigest()

                    if digest in global_hashes:
                        original = global_hashes[digest]

                        report["duplicates"].append({
                            "subject": subject,
                            "file": relative_path,
                            "record": index,
                            "duplicate_of": original,
                        })

                        subject_report["duplicate_records"] += 1
                    else:
                        global_hashes[digest] = {
                            "subject": subject,
                            "file": relative_path,
                            "record": index,
                        }

            subject_report["files"].append(file_report)

        report["subjects"][subject] = subject_report

    duplicate_count = len(report["duplicates"])

    report["summary"] = {
        "total_records": total_records,
        "valid_records": total_valid,
        "invalid_records": total_records - total_valid,
        "warnings": total_issues,
        "duplicate_records": duplicate_count,
        "missing_files": len(report["missing_files"]),
        "records_with_source_document_id": mapped_source_document_ids,
        "records_without_source_document_id": (
            total_source_document_ids - mapped_source_document_ids
        ),
        "source_document_id_coverage": (
            mapped_source_document_ids / total_source_document_ids
            if total_source_document_ids else 0.0
        ),
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 55)
    print("       AGRON 2.0 DATASET QUALITY REPORT")
    print("=" * 55)

    for subject, details in report["subjects"].items():
        print(f"\n{subject.upper()}")
        print("  Records:", details["records"])
        print("  Valid:", details["valid_records"])
        print("  Invalid:", details["invalid_records"])
        print("  Warnings:", details["warnings"])
        print("  Duplicates:", details["duplicate_records"])

    print("\nOVERALL SUMMARY")
    print("-" * 55)

    for key, value in report["summary"].items():
        print(f"{key.replace('_', ' ').title()}: {value}")

    if report["missing_files"]:
        print("\nMISSING FILES:")
        for missing in report["missing_files"]:
            print(" -", missing)

    print("\nReport saved to:")
    print(REPORT_PATH)

    print("\nDataset validation completed.")


if __name__ == "__main__":
    main()
