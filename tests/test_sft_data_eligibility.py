import hashlib
import json
from pathlib import Path

import pytest

from training.pretraining.manifest import load_source_registry
from training.sft_data_eligibility import validate_sft_training_eligibility


REGISTRY_SOURCE = Path("data/manifests/pretraining_source_registry.json")
REVISION = "a" * 40


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    return path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_files(tmp_path, *, approved=True, include_source_id=True):
    registry = load_source_registry(REGISTRY_SOURCE)
    source = registry["sources"][0]
    source_id = source["source_id"]

    if approved:
        for field in (
            "approval_status",
            "license_review_status",
            "content_review_status",
            "access_review_status",
        ):
            source[field] = "approved"
        source["training_eligibility"] = "eligible"
        source["approved_revision"] = REVISION

    registry_path = write_json(tmp_path / "registry.json", registry)
    source_metadata = {
        "source_revision": REVISION,
        "license": "CC0-1.0",
    }
    if include_source_id:
        source_metadata["source_id"] = source_id

    processed = {
        "source_files": {"english.txt": source_metadata},
        "subjects": {
            "english": {
                "sources": [
                    {"source_file": "english.txt"},
                    {"source_file": "english.txt"},
                ]
            }
        },
    }
    processed_path = write_json(tmp_path / "processed.json", processed)

    eligibility = {
        "format_version": 1,
        "status": "approved_for_training",
        "created_at": "2026-12-16T08:00:00+00:00",
        "processed_manifest_sha256": sha256(processed_path),
        "source_registry_sha256": sha256(registry_path),
        "sources": [
            {
                "source_id": source_id,
                "source_revision": REVISION,
                "license_id": "CC0-1.0",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "rights_basis": "Synthetic CC0 test fixture.",
                "attribution_text": None,
                "approved_record_count": 2,
                "approval_reference": "tests/fixtures/synthetic-source-review.md",
            }
        ],
    }
    eligibility_path = write_json(tmp_path / "eligibility.json", eligibility)
    return processed_path, registry_path, eligibility_path


def validate(paths):
    processed_path, registry_path, eligibility_path = paths
    return validate_sft_training_eligibility(
        processed_manifest_path=processed_path,
        source_registry_path=registry_path,
        eligibility_manifest_path=eligibility_path,
    )


def test_accepts_fully_approved_source_bound_to_exact_manifests(tmp_path):
    paths = make_files(tmp_path)

    assert validate(paths) is True


def test_blocks_missing_training_eligibility_manifest(tmp_path):
    processed, registry, _ = make_files(tmp_path)

    with pytest.raises(ValueError, match="eligibility manifest is missing"):
        validate_sft_training_eligibility(
            processed_manifest_path=processed,
            source_registry_path=registry,
            eligibility_manifest_path=tmp_path / "missing.json",
        )


def test_blocks_candidate_source_even_with_eligibility_attestation(tmp_path):
    paths = make_files(tmp_path, approved=False)

    with pytest.raises(ValueError, match="approval_status"):
        validate(paths)


def test_blocks_processed_manifest_changed_after_approval(tmp_path):
    paths = make_files(tmp_path)
    processed_path, _, _ = paths
    processed = json.loads(processed_path.read_text(encoding="utf-8"))
    processed["subjects"]["english"]["sources"].append(
        {"source_file": "english.txt"}
    )
    write_json(processed_path, processed)

    with pytest.raises(ValueError, match="does not match the current processed"):
        validate(paths)


def test_blocks_processed_source_without_explicit_source_id(tmp_path):
    paths = make_files(tmp_path, include_source_id=False)

    with pytest.raises(ValueError, match="source_id"):
        validate(paths)


def test_blocks_wrong_approved_record_count(tmp_path):
    paths = make_files(tmp_path)
    _, _, eligibility_path = paths
    eligibility = json.loads(eligibility_path.read_text(encoding="utf-8"))
    eligibility["sources"][0]["approved_record_count"] = 1
    write_json(eligibility_path, eligibility)

    with pytest.raises(ValueError, match="record count mismatch"):
        validate(paths)


def test_blocks_revision_that_differs_from_registry_approval(tmp_path):
    paths = make_files(tmp_path)
    _, registry_path, eligibility_path = paths
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry["sources"][0]["approved_revision"] = "b" * 40
    write_json(registry_path, registry)

    eligibility = json.loads(eligibility_path.read_text(encoding="utf-8"))
    eligibility["source_registry_sha256"] = sha256(registry_path)
    write_json(eligibility_path, eligibility)

    with pytest.raises(ValueError, match="approved_revision"):
        validate(paths)


def test_blocks_source_explicitly_reserved_for_evaluation_only(tmp_path):
    paths = make_files(tmp_path)
    _, registry_path, eligibility_path = paths
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    source = registry["sources"][0]
    source["training_eligibility"] = "excluded_evaluation_only"
    write_json(registry_path, registry)

    eligibility = json.loads(eligibility_path.read_text(encoding="utf-8"))
    eligibility["source_registry_sha256"] = sha256(registry_path)
    write_json(eligibility_path, eligibility)

    with pytest.raises(ValueError, match="training_eligibility='eligible'"):
        validate(paths)
