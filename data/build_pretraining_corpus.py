"""Build a pending-review pretraining manifest from processed datasets.

This module never downloads data, approves sources, assigns splits, writes
document text files, or trains a model. By default it returns a validated
manifest in memory. Saving requires an explicit output_path.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

try:
    from .validate_datasets import parse_records
except ImportError:
    from validate_datasets import parse_records

from training.pretraining.manifest import (
    add_document,
    create_manifest,
    load_source_registry,
    save_manifest,
    validate_manifest,
)

REVISION_PATTERN = re.compile(r"^[a-f0-9]{40}$")


def _read_json(path, label):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"Invalid {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object.")
    return value


def _required_string(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid required provenance field: {field}")
    return value.strip()


def _resolve_path(value, base, field):
    value = Path(_required_string(value, field))
    if not value.is_absolute():
        value = base / value
    if not value.is_file():
        raise FileNotFoundError(f"Missing {field}: {value}")
    return value


def _source_for_file(source_info, source_mapping, registry):
    repository = source_info.get("repository")
    dataset_name = source_info.get("dataset_name")

    keys = [
        value for value in (repository, dataset_name)
        if isinstance(value, str) and value.strip()
    ]
    matches = {
        source_mapping[key]
        for key in keys
        if key in source_mapping
    }

    if len(matches) != 1:
        raise ValueError(
            "A processed source needs exactly one explicit registry mapping "
            f"(repository={repository!r}, dataset_name={dataset_name!r})."
        )

    source_id = next(iter(matches))
    source = next(
        (
            item for item in registry["sources"]
            if item["source_id"] == source_id
        ),
        None,
    )
    if source is None:
        raise ValueError(f"Mapped source_id is absent from registry: {source_id}")
    if source["approval_status"] == "rejected":
        raise ValueError(f"Registry source is rejected: {source_id}")

    return source


def _validate_source_metadata(source_info, source_detail, subject):
    revision = _required_string(
        source_info.get("source_revision"), "source_revision"
    )
    if not REVISION_PATTERN.fullmatch(revision):
        raise ValueError("source_revision must be a pinned 40-character commit SHA.")

    source_document_id = _required_string(
        source_detail.get("source_document_id"), "source_document_id"
    )
    source_url = _required_string(source_info.get("source_url"), "source_url")
    license_id = _required_string(source_info.get("license"), "license")
    repository = _required_string(source_info.get("repository"), "repository")

    if not isinstance(source_info.get("raw_content_bytes"), int) or (
        isinstance(source_info.get("raw_content_bytes"), bool)
        or source_info["raw_content_bytes"] < 1
    ):
        raise ValueError("raw_content_bytes must be a positive integer.")

    raw_hash = source_info.get("raw_content_sha256")
    if not isinstance(raw_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", raw_hash):
        raise ValueError("raw_content_sha256 must be a lowercase SHA-256 hash.")

    if not isinstance(subject, str) or not subject.strip():
        raise ValueError("Subject name must be a non-empty string.")

    if source_info.get("acquisition_status") != "completed":
        raise ValueError("Source acquisition status must be completed.")

    return {
        "revision": revision,
        "source_document_id": source_document_id,
        "source_url": source_url,
        "license_id": license_id,
        "repository": repository,
    }


def build_pretraining_corpus(
    *,
    processed_manifest_path,
    registry_path,
    source_mapping,
    language_by_subject,
    output_path=None,
):
    """Build and validate a pending-review corpus manifest.

    source_mapping must explicitly map a repository URL/identifier or
    dataset_name to a source_id already present in the source registry.

    language_by_subject must explicitly provide the language for each
    processed subject. No language or source mapping is guessed.
    """
    if not isinstance(source_mapping, dict) or not source_mapping:
        raise ValueError(
            "An explicit registry mapping is required in source_mapping."
        )
    if not isinstance(language_by_subject, dict) or not language_by_subject:
        raise ValueError("language_by_subject must be a non-empty mapping.")

    processed_manifest_path = Path(processed_manifest_path).resolve()
    processed = _read_json(processed_manifest_path, "processed dataset manifest")
    registry = load_source_registry(registry_path)

    source_files = processed.get("source_files")
    subjects = processed.get("subjects")
    if not isinstance(source_files, dict) or not isinstance(subjects, dict):
        raise ValueError(
            "Processed manifest must contain source_files and subjects objects."
        )

    manifest = create_manifest()
    manifest["manifest_status"] = "draft"

    for subject, subject_info in subjects.items():
        if not isinstance(subject_info, dict):
            raise ValueError(f"Invalid processed subject entry: {subject}")

        language = _required_string(
            language_by_subject.get(subject), f"language_by_subject[{subject}]"
        )
        source_details = subject_info.get("sources")
        if not isinstance(source_details, list):
            raise ValueError(f"Subject {subject} has no per-record sources list.")

        processed_file = _resolve_path(
            subject_info.get("output_file"),
            processed_manifest_path.parent,
            f"processed output for {subject}",
        )
        records = parse_records(processed_file.read_text(encoding="utf-8"))
        if len(records) != len(source_details):
            raise ValueError(
                f"Record/provenance count mismatch for {subject}: "
                f"{len(records)} records vs {len(source_details)} provenance entries."
            )

        for index, (record, source_detail) in enumerate(
            zip(records, source_details), start=1
        ):
            if not isinstance(source_detail, dict):
                raise ValueError(f"Invalid provenance entry for {subject} record {index}.")

            source_file = _required_string(
                source_detail.get("source_file"), "source_file"
            )
            source_info = source_files.get(source_file)
            if not isinstance(source_info, dict):
                raise ValueError(
                    f"Processed source metadata is missing for {source_file}."
                )

            mapped_source = _source_for_file(
                source_info, source_mapping, registry
            )
            metadata = _validate_source_metadata(
                source_info, source_detail, subject
            )

            text = record.strip()
            if not text:
                raise ValueError(f"Empty processed record: {subject} #{index}")
            content_bytes = text.encode("utf-8")
            content_hash = hashlib.sha256(content_bytes).hexdigest()
            document_seed = (
                mapped_source["source_id"] + "\0"
                + metadata["revision"] + "\0"
                + metadata["source_document_id"]
            )
            document_id = "doc-" + hashlib.sha256(
                document_seed.encode("utf-8")
            ).hexdigest()[:32]

            document = {
                "document_id": document_id,
                "source_id": mapped_source["source_id"],
                "source_revision": metadata["revision"],
                "source_document_id": metadata["source_document_id"],
                "source_url": metadata["source_url"],
                "content_sha256": content_hash,
                "content_bytes": len(content_bytes),
                "language": language,
                "subjects": [subject],
                "license": {
                    "license_id": metadata["license_id"],
                    "license_url": None,
                    "rights_basis": (
                        "Pending document-level rights review; "
                        "this entry does not imply permission or approval."
                    ),
                    "attribution_text": None,
                    "review_status": "pending_review",
                },
                "token_count": 0,
                "split": "unassigned",
                "processing": {
                    "pipeline_version": "agron2-processed-dataset-v1",
                    "steps": ["processed_dataset_validation"],
                    "processed_sha256": content_hash,
                },
                "deduplication": {
                    "method": "sha256_exact",
                    "duplicate_of": None,
                },
                "review": {
                    "content_status": "pending_review",
                    "license_status": "pending_review",
                    "safety_status": "pending_review",
                    "overall_status": "pending_review",
                },
            }
            manifest = add_document(manifest, document, registry)

    validate_manifest(manifest, registry)

    if output_path is not None:
        save_manifest(manifest, output_path, registry)

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Build a pending-review Agron2 pretraining corpus manifest."
    )
    parser.add_argument("--processed-manifest", required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument(
        "--source-mapping-json",
        required=True,
        help="JSON object mapping repository/dataset names to registry source IDs.",
    )
    parser.add_argument(
        "--language-mapping-json",
        required=True,
        help="JSON object mapping processed subject names to language labels.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Explicit destination for the draft manifest.",
    )
    args = parser.parse_args()

    source_mapping = json.loads(args.source_mapping_json)
    language_mapping = json.loads(args.language_mapping_json)

    manifest = build_pretraining_corpus(
        processed_manifest_path=args.processed_manifest,
        registry_path=args.registry,
        source_mapping=source_mapping,
        language_by_subject=language_mapping,
        output_path=args.output,
    )
    print(
        f"Created draft manifest with {len(manifest['documents'])} "
        "pending-review documents. No documents were approved."
    )


if __name__ == "__main__":
    main()
