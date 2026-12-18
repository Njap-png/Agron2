import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

try:
    from .validate_datasets import SUBJECTS, inspect_record, parse_records
    from training.pretraining.manifest import load_source_registry
except ImportError:
    from validate_datasets import SUBJECTS, inspect_record, parse_records
    from training.pretraining.manifest import load_source_registry


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_expanded"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
SOURCE_REGISTRY_PATH = MANIFEST_DIR / "pretraining_source_registry.json"


def require_training_eligible_source(source_id, registry_path=None):
    """Reject unknown, held, candidate, rejected, or evaluation-only sources."""
    if registry_path is None:
        registry_path = SOURCE_REGISTRY_PATH
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("Training corpus source must have a canonical source_id.")

    registry = load_source_registry(registry_path)
    source = next(
        (item for item in registry["sources"] if item["source_id"] == source_id),
        None,
    )
    if source is None:
        raise ValueError(f"Source {source_id!r} is absent from the source registry.")

    required_approvals = {
        "approval_status": "approved",
        "license_review_status": "approved",
        "content_review_status": "approved",
        "access_review_status": "approved",
        "training_eligibility": "eligible",
    }
    for field, expected in required_approvals.items():
        if source.get(field) != expected:
            raise ValueError(
                f"Training blocked for source {source_id!r}: "
                f"{field} must be {expected!r} (found {source.get(field)!r})."
            )
    return True


def load_source_provenance(source_path, relative_path):
    """Collect observed file identity and available acquisition metadata."""
    import hashlib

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

        if (
            not isinstance(source_document_ids, list)
            or any(
                value is not None
                and (
                    not isinstance(value, str)
                    or not value.strip()
                )
                for value in source_document_ids
            )
        ):
            raise ValueError(
                "Acquisition source_document_ids must be a list "
                "of non-empty strings or null."
            )

    return {
        "source_file": str(relative_path),
        "source_id": acquisition.get("source_id") if acquisition else None,
        "dataset_name": acquisition.get("dataset_name") if acquisition else source_path.stem,
        "repository": acquisition.get("repository") if acquisition else None,
        "source_revision": acquisition.get("source_revision") if acquisition else None,
        "source_url": acquisition.get("dataset_card") if acquisition else None,
        "configuration": acquisition.get("configuration") if acquisition else None,
        "split": acquisition.get("split") if acquisition else None,
        "license": acquisition.get("license") if acquisition else None,
        "acquisition_status": acquisition.get("status") if acquisition else None,
        "source_document_ids": source_document_ids,
        "raw_content_bytes": len(source_bytes),
        "raw_content_sha256": hashlib.sha256(source_bytes).hexdigest(),
    }


# Approved improvements. Record numbers are one-based within each source file.
APPROVED_IMPROVEMENTS = {
    "javascript": {
        2: """The function discovers and reads TypeScript declaration and source files starting from the supplied entry points.

It uses a queue to process modules and an in_queue object to prevent processing the same module more than once. For each module, it first checks whether a .d.ts file exists and reads it if available. Otherwise, it skips existing .js files or reads the corresponding .ts file.

It then uses the TypeScript preProcessFile function to identify imports. Relative imports are resolved against the current module's directory, while imports matching the ignore pattern are skipped. Newly discovered modules are added to the queue.

Finally, the function returns a FILES object containing the collected file contents.""",

        9: """This function wraps Node.js's native require operation with recording functionality.

First, it records a NodeBeginNativeRequire event with the requested module name. It then calls the original require function and returns its result.

The finally block records a NodeEndNativeRequire event regardless of whether the require operation succeeds or throws an error. This allows the module manager to track the beginning and completion of native module loading."""
    }
}


def replace_answer(record, new_answer):
    """Replace only the Assistant answer while preserving the question."""
    marker = "Assistant:"

    if marker not in record:
        raise ValueError("Record has no Assistant section.")

    question, _old_answer = record.split(marker, 1)
    return question.rstrip() + "\nAssistant: " + new_answer.strip()


def build_processed_dataset(
    *,
    raw_dir=RAW_DIR,
    output_dir=PROCESSED_DIR,
    manifest_path=MANIFEST_DIR / "processed_dataset_expanded_manifest.json",
    subjects=None,
    improvements=None,
    source_registry_path=None,
):
    """Build a validated corpus without overwriting existing outputs."""

    if source_registry_path is None:
        source_registry_path = SOURCE_REGISTRY_PATH

    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    manifest_path = Path(manifest_path)
    subjects = SUBJECTS if subjects is None else subjects
    improvements = APPROVED_IMPROVEMENTS if improvements is None else improvements

    if not isinstance(subjects, dict) or not subjects:
        raise ValueError("subjects must be a non-empty dictionary.")

    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    if manifest_path.exists():
        raise FileExistsError(f"Manifest already exists: {manifest_path}")

    # Read and validate every source before creating any output.
    prepared = {}
    source_files = {}
    total_examples = 0
    total_source_records = 0
    mapped_source_document_ids = 0
    total_improved = 0
    total_excluded = 0
    total_warnings = 0
    all_exclusions = []

    for subject, relative_paths in subjects.items():
        if not isinstance(subject, str) or not subject:
            raise ValueError("Subject names must be non-empty strings.")

        if not isinstance(relative_paths, (list, tuple)) or not relative_paths:
            raise ValueError(f"Source paths for {subject} must be a non-empty list.")

        accepted_records = []
        source_details = []
        excluded_records = []
        subject_warnings = 0

        for relative_path in relative_paths:
            source_path = raw_dir / relative_path

            if not source_path.is_file():
                raise FileNotFoundError(f"Missing source dataset: {source_path}")

            source_provenance = load_source_provenance(
                source_path,
                relative_path,
            )
            if source_provenance["source_id"] is not None:
                require_training_eligible_source(
                    source_provenance["source_id"], source_registry_path
                )
            source_files[str(relative_path)] = source_provenance

            content = source_path.read_text(encoding="utf-8")
            records = parse_records(content)

            if not records:
                raise ValueError(f"No records found in source dataset: {source_path}")

            source_document_ids = source_provenance["source_document_ids"]
            if (
                source_document_ids is not None
                and len(source_document_ids) != len(records)
            ):
                raise ValueError(
                    "Acquisition source_document_ids count must match parsed "
                    f"record count for {relative_path}: "
                    f"{len(source_document_ids)} != {len(records)}"
                )

            total_source_records += len(records)
            if source_document_ids is not None:
                mapped_source_document_ids += sum(
                    value is not None for value in source_document_ids
                )

            for number, original_record in enumerate(records, start=1):
                validation = inspect_record(original_record)

                if not validation["valid"]:
                    exclusion = {
                        "source_file": str(relative_path),
                        "record": number,
                        "source_document_id": (
                            source_provenance["source_document_ids"][number - 1]
                            if source_provenance["source_document_ids"] is not None
                            and number <= len(source_provenance["source_document_ids"])
                            else None
                        ),
                        "issues": list(validation["issues"]),
                    }
                    excluded_records.append(exclusion)
                    all_exclusions.append({
                        "subject": subject,
                        **exclusion,
                    })
                    total_excluded += 1
                    continue

                warnings = list(validation["issues"])
                subject_warnings += len(warnings)
                total_warnings += len(warnings)

                processed_record = original_record
                improved = False

                replacement = improvements.get(subject, {}).get(number)

                if replacement is not None:
                    processed_record = replace_answer(original_record, replacement)
                    improved = True
                    total_improved += 1

                accepted_records.append(processed_record)
                source_details.append({
                    "source_file": str(relative_path),
                    "record": number,
                    "source_document_id": (
                        source_provenance["source_document_ids"][number - 1]
                        if source_provenance["source_document_ids"] is not None
                        and number <= len(source_provenance["source_document_ids"])
                        else None
                    ),
                    "improved": improved,
                    "warnings": warnings,
                })
                total_examples += 1

        prepared[subject] = {
            "records": accepted_records,
            "sources": source_details,
            "excluded_records": excluded_records,
            "warnings": subject_warnings,
        }

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(raw_dir),
        "output_directory": str(output_dir),
        "source_files": source_files,
        "originals_modified": False,
        "validation_policy": {
            "validator": "data.validate_datasets.inspect_record",
            "invalid_records": "Excluded and documented",
            "warning_records": "Retained and documented",
        },
        "improvements": [],
        "exclusions": all_exclusions,
        "subjects": {},
    }

    for subject, details in prepared.items():
        for source_detail in details["sources"]:
            if source_detail["improved"]:
                manifest["improvements"].append({
                    "subject": subject,
                    "source_file": source_detail["source_file"],
                    "record": source_detail["record"],
                    "change": "Replaced answer with approved improvement",
                })

    manifest["summary"] = {
        "total_examples": total_examples,
        "improved_examples": total_improved,
        "unchanged_examples": total_examples - total_improved,
        "excluded_examples": total_excluded,
        "warning_count": total_warnings,
        "source_records": total_source_records,
        "records_with_source_document_id": mapped_source_document_ids,
        "records_without_source_document_id": (
            total_source_records - mapped_source_document_ids
        ),
        "source_document_id_coverage": (
            mapped_source_document_ids / total_source_records
            if total_source_records else 0.0
        ),
    }

    for subject, details in prepared.items():
        manifest["subjects"][subject] = {
            "examples": len(details["records"]),
            "warnings": details["warnings"],
            "excluded_examples": len(details["excluded_records"]),
            "output_file": str(output_dir / f"{subject}.txt"),
            "sources": details["sources"],
            "excluded_records": details["excluded_records"],
        }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_output = Path(tempfile.mkdtemp(
        prefix=f".{output_dir.name}.",
        dir=output_dir.parent,
    ))
    temporary_manifest = None
    published_output = False

    try:
        for subject, details in prepared.items():
            output_file = temporary_output / f"{subject}.txt"
            output_file.write_text(
                "\n\n".join(details["records"]) + "\n",
                encoding="utf-8",
            )
            import hashlib
            output_bytes = output_file.read_bytes()
            manifest["subjects"][subject]["output_content_bytes"] = len(output_bytes)
            manifest["subjects"][subject]["output_content_sha256"] = (
                hashlib.sha256(output_bytes).hexdigest()
            )

        manifest["output_directory"] = str(output_dir)
        for subject in manifest["subjects"].values():
            subject["output_file"] = str(
                output_dir / Path(subject["output_file"]).name
            )

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            prefix=f".{manifest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_manifest = Path(temporary_file.name)
            json.dump(manifest, temporary_file, indent=2, ensure_ascii=False)
            temporary_file.write("\n")

        os.replace(temporary_output, output_dir)
        published_output = True
        os.replace(temporary_manifest, manifest_path)
        temporary_manifest = None

    except Exception:
        if published_output and output_dir.exists():
            shutil.rmtree(output_dir)
        raise

    finally:
        if temporary_output.exists():
            shutil.rmtree(temporary_output)
        if temporary_manifest is not None and temporary_manifest.exists():
            temporary_manifest.unlink()

    return manifest


def main():
    manifest_path = MANIFEST_DIR / "processed_dataset_expanded_manifest.json"

    manifest = build_processed_dataset(
        raw_dir=RAW_DIR,
        output_dir=PROCESSED_DIR,
        manifest_path=manifest_path,
    )

    for subject, details in manifest["subjects"].items():
        print(
            f"{subject.upper()}: {details['examples']} valid examples, "
            f"{details['excluded_examples']} excluded, "
            f"{details['warnings']} warnings"
        )

    print("\n" + "=" * 50)
    print("AGRON 2.0 EXPANDED PROCESSED DATASET")
    print("=" * 50)
    for key, value in manifest["summary"].items():
        print(f"{key.replace('_', ' ').title()}: {value}")
    print("Original datasets modified: NO")
    print("Output directory:", PROCESSED_DIR)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
