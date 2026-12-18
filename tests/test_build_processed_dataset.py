import hashlib
import json
from pathlib import Path

import pytest

import data.build_processed_dataset as processed_builder
import data.validate_datasets as dataset_validator
from data.build_processed_dataset import build_processed_dataset




def write_approved_test_source_registry(path):
    """Create an isolated approved source registry for builder unit tests."""
    registry = {
        "policy": {
            "commercial_use_assumption": "test-only; no project policy decision",
            "core_license_policy": ["CC0-1.0"],
            "review_required_for": [],
            "default_decision": "exclude_until_reviewed",
            "document_level_review_required": True,
            "preserve_attribution": True,
            "preserve_source_provenance": True,
            "respect_opt_out_and_removal_requests": True,
        },
        "sources": [{
            "source_id": "synthetic_english",
            "approval_status": "approved",
            "license_review_status": "approved",
            "content_review_status": "approved",
            "access_review_status": "approved",
            "training_eligibility": "eligible",
        }],
    }
    path.write_text(json.dumps(registry), encoding="utf-8")


def write_source(root, relative_path, records):
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(records) + "\n", encoding="utf-8")
    return path


def test_builder_excludes_invalid_records_and_records_reasons(tmp_path):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed_expanded"
    manifest_path = tmp_path / "expanded_manifest.json"

    write_source(raw_dir, "english.txt", [
        "User: Explain a useful programming concept.\nAssistant: A variable stores a value for later use.",
        "User: This record has no assistant response.",
    ])

    manifest = build_processed_dataset(
        raw_dir=raw_dir,
        output_dir=output_dir,
        manifest_path=manifest_path,
        subjects={"english": ["english.txt"]},
        improvements={},
    )

    records = (output_dir / "english.txt").read_text(encoding="utf-8")
    assert records.count("User:") == 1
    assert "This record has no assistant response" not in records

    excluded = manifest["subjects"]["english"]["excluded_records"]
    assert len(excluded) == 1
    assert excluded[0]["record"] == 2
    assert excluded[0]["issues"] == ["Missing Assistant section"]
    assert manifest["summary"]["total_examples"] == 1
    assert manifest["summary"]["excluded_examples"] == 1
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest


def test_builder_retains_valid_records_with_warnings(tmp_path):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed_expanded"
    manifest_path = tmp_path / "expanded_manifest.json"

    write_source(raw_dir, "english.txt", [
        "User: Hi\nAssistant: Hello",
    ])

    manifest = build_processed_dataset(
        raw_dir=raw_dir,
        output_dir=output_dir,
        manifest_path=manifest_path,
        subjects={"english": ["english.txt"]},
        improvements={},
    )

    assert manifest["summary"]["total_examples"] == 1
    assert manifest["summary"]["excluded_examples"] == 0
    assert manifest["subjects"]["english"]["warnings"] == 2
    assert (output_dir / "english.txt").read_text(encoding="utf-8").count("User:") == 1


def test_builder_preserves_approved_improvements(tmp_path):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed_expanded"
    manifest_path = tmp_path / "expanded_manifest.json"

    write_source(raw_dir, "javascript.txt", [
        "User: Explain this function in detail.\nAssistant: Original explanation.",
    ])

    manifest = build_processed_dataset(
        raw_dir=raw_dir,
        output_dir=output_dir,
        manifest_path=manifest_path,
        subjects={"javascript": ["javascript.txt"]},
        improvements={"javascript": {1: "Improved explanation with useful details."}},
    )

    output = (output_dir / "javascript.txt").read_text(encoding="utf-8")
    assert "Improved explanation with useful details." in output
    assert "Original explanation." not in output
    assert manifest["summary"]["improved_examples"] == 1


def test_builder_refuses_to_overwrite_existing_outputs(tmp_path):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed_expanded"
    manifest_path = tmp_path / "expanded_manifest.json"

    write_source(raw_dir, "english.txt", [
        "User: Explain a useful programming concept.\nAssistant: A variable stores a value.",
    ])

    output_dir.mkdir()
    existing_output = output_dir / "english.txt"
    existing_output.write_text("PRESERVE THIS FILE", encoding="utf-8")
    manifest_path.write_text('{"preserve": true}', encoding="utf-8")

    with pytest.raises(FileExistsError):
        build_processed_dataset(
            raw_dir=raw_dir,
            output_dir=output_dir,
            manifest_path=manifest_path,
            subjects={"english": ["english.txt"]},
            improvements={},
        )

    assert existing_output.read_text(encoding="utf-8") == "PRESERVE THIS FILE"
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == {"preserve": True}


def test_builder_fails_when_source_file_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_processed_dataset(
            raw_dir=tmp_path / "raw",
            output_dir=tmp_path / "processed_expanded",
            manifest_path=tmp_path / "expanded_manifest.json",
            subjects={"english": ["missing.txt"]},
            improvements={},
        )


def test_builder_records_source_provenance_and_content_hashes(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    manifest_path = tmp_path / "processed_manifest.json"
    acquisition_dir = tmp_path / "acquisition_manifests"
    acquisition_dir.mkdir()
    registry_path = tmp_path / "test_source_registry.json"
    write_approved_test_source_registry(registry_path)
    monkeypatch.setattr(processed_builder, "SOURCE_REGISTRY_PATH", registry_path)

    source_path = write_source(raw_dir, "english.txt", [
        "User: Explain a useful programming concept.\nAssistant: A variable stores a value.",
    ])

    acquisition = {
        "source_id": "synthetic_english",
        "dataset_name": "synthetic-english",
        "repository": "example/synthetic-english",
        "source_revision": "a" * 40,
        "dataset_card": "https://example.invalid/dataset-card",
        "configuration": "default",
        "split": "train",
        "license": "CC0-1.0",
        "source_document_ids": ["upstream-doc-001"],
        "status": "completed",
        "output_file": str(source_path.resolve()),
    }
    (acquisition_dir / "english.json").write_text(
        json.dumps(acquisition),
        encoding="utf-8",
    )
    monkeypatch.setattr(processed_builder, "MANIFEST_DIR", acquisition_dir)

    manifest = build_processed_dataset(
        raw_dir=raw_dir,
        output_dir=output_dir,
        manifest_path=manifest_path,
        subjects={"english": ["english.txt"]},
        improvements={},
    )

    source = manifest["source_files"]["english.txt"]
    raw_bytes = source_path.read_bytes()
    assert source["source_id"] == "synthetic_english"
    assert source["dataset_name"] == "synthetic-english"
    assert source["repository"] == "example/synthetic-english"
    assert source["source_revision"] == "a" * 40
    assert source["source_url"] == acquisition["dataset_card"]
    assert source["configuration"] == "default"
    assert source["split"] == "train"
    assert source["license"] == "CC0-1.0"
    assert source["acquisition_status"] == "completed"
    assert source["raw_content_bytes"] == len(raw_bytes)
    assert source["raw_content_sha256"] == hashlib.sha256(raw_bytes).hexdigest()

    subject = manifest["subjects"]["english"]
    output_bytes = (output_dir / "english.txt").read_bytes()
    assert subject["output_content_bytes"] == len(output_bytes)
    assert subject["output_content_sha256"] == hashlib.sha256(output_bytes).hexdigest()
    assert subject["sources"][0]["source_document_id"] == "upstream-doc-001"


def test_builder_rejects_acquisition_manifest_for_different_source(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    acquisition_dir = tmp_path / "acquisition_manifests"
    acquisition_dir.mkdir()

    source_path = write_source(raw_dir, "english.txt", [
        "User: Explain a useful programming concept.\nAssistant: A variable stores a value.",
    ])
    acquisition = {
        "dataset_name": "synthetic-english",
        "output_file": str((tmp_path / "different.txt").resolve()),
    }
    (acquisition_dir / "english.json").write_text(
        json.dumps(acquisition),
        encoding="utf-8",
    )
    monkeypatch.setattr(processed_builder, "MANIFEST_DIR", acquisition_dir)

    with pytest.raises(ValueError, match="does not match"):
        build_processed_dataset(
            raw_dir=raw_dir,
            output_dir=tmp_path / "processed",
            manifest_path=tmp_path / "processed_manifest.json",
            subjects={"english": ["english.txt"]},
            improvements={},
        )

    assert source_path.is_file()


def test_validator_records_source_provenance_and_content_hashes(tmp_path, monkeypatch):
    acquisition_dir = tmp_path / "acquisition_manifests"
    acquisition_dir.mkdir()
    source_path = tmp_path / "english.txt"
    source_bytes = b"User: Explain a concept.\nAssistant: A clear explanation.\n"
    source_path.write_bytes(source_bytes)

    acquisition = {
        "dataset_name": "synthetic-english",
        "repository": "example/synthetic-english",
        "source_revision": "b" * 40,
        "dataset_card": "https://example.invalid/dataset-card",
        "configuration": "default",
        "split": "train",
        "license": "CC0-1.0",
        "status": "completed",
        "output_file": str(source_path.resolve()),
    }
    (acquisition_dir / "english.json").write_text(
        json.dumps(acquisition),
        encoding="utf-8",
    )
    monkeypatch.setattr(dataset_validator, "MANIFEST_DIR", acquisition_dir)

    provenance = dataset_validator.load_file_provenance(
        source_path,
        Path("english.txt"),
    )

    assert provenance["file"] == "english.txt"
    assert provenance["dataset_name"] == "synthetic-english"
    assert provenance["repository"] == "example/synthetic-english"
    assert provenance["source_revision"] == "b" * 40
    assert provenance["source_url"] == acquisition["dataset_card"]
    assert provenance["configuration"] == "default"
    assert provenance["split"] == "train"
    assert provenance["license"] == "CC0-1.0"
    assert provenance["acquisition_status"] == "completed"
    assert provenance["source_document_id"] is None
    assert provenance["content_bytes"] == len(source_bytes)
    assert provenance["content_sha256"] == hashlib.sha256(source_bytes).hexdigest()


def test_validator_does_not_invent_missing_acquisition_metadata(tmp_path, monkeypatch):
    acquisition_dir = tmp_path / "acquisition_manifests"
    acquisition_dir.mkdir()
    source_path = tmp_path / "english.txt"
    source_path.write_text("Synthetic source content.", encoding="utf-8")
    monkeypatch.setattr(dataset_validator, "MANIFEST_DIR", acquisition_dir)

    provenance = dataset_validator.load_file_provenance(
        source_path,
        Path("english.txt"),
    )

    assert provenance["dataset_name"] == "english"
    assert provenance["repository"] is None
    assert provenance["source_revision"] is None
    assert provenance["source_url"] is None
    assert provenance["license"] is None
    assert provenance["acquisition_status"] is None
    assert provenance["source_document_id"] is None
    assert provenance["content_bytes"] == len(source_path.read_bytes())
    assert provenance["content_sha256"] == hashlib.sha256(
        source_path.read_bytes()
    ).hexdigest()


def test_validator_rejects_acquisition_manifest_for_different_source(
    tmp_path,
    monkeypatch,
):
    acquisition_dir = tmp_path / "acquisition_manifests"
    acquisition_dir.mkdir()
    source_path = tmp_path / "english.txt"
    source_path.write_text("Synthetic source content.", encoding="utf-8")

    acquisition = {
        "dataset_name": "synthetic-english",
        "output_file": str((tmp_path / "different.txt").resolve()),
    }
    (acquisition_dir / "english.json").write_text(
        json.dumps(acquisition),
        encoding="utf-8",
    )
    monkeypatch.setattr(dataset_validator, "MANIFEST_DIR", acquisition_dir)

    with pytest.raises(ValueError, match="does not match"):
        dataset_validator.load_file_provenance(
            source_path,
            Path("english.txt"),
        )

    assert source_path.is_file()


def test_builder_rejects_incomplete_source_document_id_mapping(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    acquisition_dir = tmp_path / "acquisition_manifests"
    acquisition_dir.mkdir()
    registry_path = tmp_path / "test_source_registry.json"
    write_approved_test_source_registry(registry_path)
    monkeypatch.setattr(processed_builder, "SOURCE_REGISTRY_PATH", registry_path)
    source_path = write_source(raw_dir, "english.txt", [
        "User: Explain a useful programming concept.\nAssistant: A variable stores a value.",
        "User: Explain another useful programming concept.\nAssistant: A function groups reusable instructions.",
    ])
    acquisition = {
        "source_id": "synthetic_english",
        "source_document_ids": ["upstream-doc-001"],
        "output_file": str(source_path.resolve()),
    }
    (acquisition_dir / "english.json").write_text(
        json.dumps(acquisition),
        encoding="utf-8",
    )
    monkeypatch.setattr(processed_builder, "MANIFEST_DIR", acquisition_dir)

    with pytest.raises(ValueError, match="count must match parsed record count"):
        build_processed_dataset(
            raw_dir=raw_dir,
            output_dir=tmp_path / "processed",
            manifest_path=tmp_path / "manifest.json",
            subjects={"english": ["english.txt"]},
            improvements={},
        )

    assert not (tmp_path / "processed").exists()
    assert not (tmp_path / "manifest.json").exists()


def test_builder_reports_missing_record_level_provenance_without_inventing_ids(
    tmp_path, monkeypatch,
):
    raw_dir = tmp_path / "raw"
    source_path = write_source(raw_dir, "english.txt", [
        "User: Explain a useful programming concept.\nAssistant: A variable stores a value.",
        "User: Explain another useful programming concept.\nAssistant: A function groups reusable instructions.",
    ])
    acquisition_dir = tmp_path / "acquisition_manifests"
    acquisition_dir.mkdir()
    registry_path = tmp_path / "test_source_registry.json"
    write_approved_test_source_registry(registry_path)
    monkeypatch.setattr(processed_builder, "SOURCE_REGISTRY_PATH", registry_path)
    (acquisition_dir / "english.json").write_text(
        json.dumps({
            "source_id": "synthetic_english",
            "source_document_ids": ["upstream-doc-001", None],
            "output_file": str(source_path.resolve()),
        }),
        encoding="utf-8",
    )

    original_manifest_dir = processed_builder.MANIFEST_DIR
    processed_builder.MANIFEST_DIR = acquisition_dir
    try:
        manifest = build_processed_dataset(
            raw_dir=raw_dir,
            output_dir=tmp_path / "processed",
            manifest_path=tmp_path / "manifest.json",
            subjects={"english": ["english.txt"]},
            improvements={},
        )
    finally:
        processed_builder.MANIFEST_DIR = original_manifest_dir

    assert manifest["summary"]["source_records"] == 2
    assert manifest["summary"]["records_with_source_document_id"] == 1
    assert manifest["summary"]["records_without_source_document_id"] == 1
    assert manifest["summary"]["source_document_id_coverage"] == 0.5
    assert manifest["subjects"]["english"]["sources"][1]["source_document_id"] is None
