from copy import deepcopy
from pathlib import Path
import json

import pytest

from training.pretraining import (
    add_document,
    create_manifest,
    load_source_registry,
    save_manifest,
    validate_manifest,
)


REGISTRY_PATH = Path("data/manifests/pretraining_source_registry.json")


@pytest.fixture
def registry():
    return load_source_registry(REGISTRY_PATH)


@pytest.fixture
def approved_registry(registry):
    result = deepcopy(registry)
    source = result["sources"][0]

    for field in (
        "approval_status",
        "license_review_status",
        "content_review_status",
        "access_review_status",
    ):
        source[field] = "approved"
    source["training_eligibility"] = "eligible"

    return result


def make_document(
    source_id,
    document_id="test-document-001",
    content_hash="a",
    status="pending_review",
    split="unassigned",
):
    return {
        "document_id": document_id,
        "source_id": source_id,
        "source_revision": "fictional-revision",
        "source_document_id": document_id,
        "source_url": f"https://example.org/{document_id}",
        "content_sha256": content_hash * 64,
        "content_bytes": 100,
        "language": "en",
        "subjects": ["general_english"],
        "license": {
            "license_id": "CC0-1.0" if status == "approved" else "PENDING",
            "license_url": (
                "https://creativecommons.org/publicdomain/zero/1.0/"
                if status == "approved" else None
            ),
            "rights_basis": (
                "CC0-1.0 terms verified for this fictional test fixture"
                if status == "approved" else "fictional test record"
            ),
            "attribution_text": None,
            "review_status": status,
        },
        "token_count": 20,
        "split": split,
        "processing": {
            "pipeline_version": "test-1",
            "steps": ["fictional_test"],
            "processed_sha256": None,
        },
        "deduplication": {
            "method": "sha256_exact",
            "duplicate_of": None,
        },
        "review": {
            "content_status": status,
            "license_status": status,
            "safety_status": status,
            "overall_status": status,
        },
    }


def test_registry_loads_original_and_seven_dataset_sources(registry):
    sources = {
        source["source_id"]: source
        for source in registry["sources"]
    }

    assert len(sources) == 12

    original_ids = {
        "common_pile",
        "the_stack",
        "mitre_attack",
        "nist_publications",
        "owasp_docs",
    }
    assert original_ids.issubset(sources)
    assert all(
        sources[source_id]["approval_status"] == "candidate"
        for source_id in original_ids
    )

    expected_new_statuses = {
        "alpaca_cleaned": ("rejected", "rejected"),
        "gsm8k": ("candidate", "approved"),
        "nan_do_python": ("candidate", "pending_review"),
        "nan_do_javascript": ("candidate", "pending_review"),
        "heimdall_cybersecurity": ("candidate", "pending_review"),
        "physgym": ("candidate", "pending_review"),
        "physics_reasoning_dataset": ("candidate", "pending_review"),
    }

    for source_id, (approval, license_review) in expected_new_statuses.items():
        source = sources[source_id]
        assert source["approval_status"] == approval
        assert source["license_review_status"] == license_review
        assert source["content_review_status"] == "pending_review"
        assert source["access_review_status"] == "pending_review"

    assert sources["alpaca_cleaned"]["training_eligibility"] == "excluded"
    assert sources["gsm8k"]["training_eligibility"] == (
        "held_pending_content_and_document_review"
    )


def test_create_empty_manifest(registry):
    manifest = create_manifest("2026-11-13T00:00:00+00:00")

    assert validate_manifest(manifest, registry)
    assert manifest["documents"] == []


def test_pending_document_from_candidate_source_is_accepted(registry):
    source_id = registry["sources"][0]["source_id"]
    manifest = create_manifest()

    result = add_document(
        manifest,
        make_document(source_id),
        registry,
    )

    assert result["summary"]["pending_review_count"] == 1
    assert result["documents"][0]["split"] == "unassigned"
    assert manifest["documents"] == []


def test_evaluation_only_source_cannot_enter_pretraining_manifest(registry):
    manifest = create_manifest()
    document = make_document(
        "physgym",
        document_id="physgym-evaluation-only-test",
    )

    with pytest.raises(ValueError, match="explicitly excluded from training"):
        add_document(manifest, document, registry)


def test_candidate_source_cannot_approve_document(registry):
    source_id = registry["sources"][0]["source_id"]
    manifest = create_manifest()

    document = make_document(
        source_id,
        document_id="candidate-approved-test",
        content_hash="b",
        status="approved",
        split="train",
    )

    with pytest.raises(ValueError, match="not approved"):
        add_document(manifest, document, registry)


def test_fully_approved_source_accepts_training_document(approved_registry):
    source_id = approved_registry["sources"][0]["source_id"]
    manifest = create_manifest()

    document = make_document(
        source_id,
        status="approved",
        split="train",
    )

    result = add_document(manifest, document, approved_registry)

    assert result["summary"]["approved_count"] == 1
    assert result["summary"]["total_tokens"] == 20
    assert result["documents"][0]["split"] == "train"
    assert validate_manifest(result, approved_registry)


def test_duplicate_document_id_is_rejected(registry):
    source_id = registry["sources"][0]["source_id"]
    manifest = create_manifest()

    manifest = add_document(
        manifest,
        make_document(source_id, content_hash="c"),
        registry,
    )

    with pytest.raises(ValueError):
        add_document(
            manifest,
            make_document(source_id, content_hash="d"),
            registry,
        )


def test_duplicate_content_hash_is_rejected(registry):
    source_id = registry["sources"][0]["source_id"]
    manifest = create_manifest()

    manifest = add_document(
        manifest,
        make_document(source_id, document_id="first", content_hash="e"),
        registry,
    )

    with pytest.raises(ValueError):
        add_document(
            manifest,
            make_document(source_id, document_id="second", content_hash="e"),
            registry,
        )


def test_unknown_source_is_rejected(registry):
    document = make_document("unknown_source")

    with pytest.raises(ValueError):
        add_document(create_manifest(), document, registry)


def test_invalid_sha256_is_rejected(registry):
    source_id = registry["sources"][0]["source_id"]
    document = make_document(source_id)
    document["content_sha256"] = "not-a-sha256"

    with pytest.raises(ValueError):
        add_document(create_manifest(), document, registry)


def test_inconsistent_summary_is_rejected(registry):
    manifest = create_manifest()
    manifest["summary"]["total_tokens"] = 999

    with pytest.raises(ValueError):
        validate_manifest(manifest, registry)


def test_original_registry_is_not_mutated(registry):
    original = deepcopy(registry)
    test_registry = deepcopy(registry)
    source = test_registry["sources"][0]

    for field in (
        "approval_status",
        "license_review_status",
        "content_review_status",
        "access_review_status",
    ):
        source[field] = "approved"

    assert registry == original


def test_save_and_read_back_manifest(registry, tmp_path):
    manifest = create_manifest()
    destination = tmp_path / "manifest.json"

    save_manifest(manifest, destination, registry)

    assert destination.is_file()

    saved = json.loads(destination.read_text(encoding="utf-8"))
    assert saved == manifest
    assert validate_manifest(saved, registry)


def test_save_refuses_overwrite_without_permission(registry, tmp_path):
    destination = tmp_path / "manifest.json"
    destination.write_text("original", encoding="utf-8")

    with pytest.raises((FileExistsError, ValueError)):
        save_manifest(
            create_manifest(),
            destination,
            registry,
        )

    assert destination.read_text(encoding="utf-8") == "original"


def test_explicit_overwrite_succeeds(registry, tmp_path):
    destination = tmp_path / "manifest.json"
    destination.write_text("original", encoding="utf-8")

    manifest = create_manifest()

    save_manifest(
        manifest,
        destination,
        registry,
        overwrite=True,
    )

    saved = json.loads(destination.read_text(encoding="utf-8"))
    assert saved == manifest


def test_save_rejects_invalid_manifest(registry, tmp_path):
    manifest = create_manifest()
    manifest["summary"]["total_tokens"] = 123

    destination = tmp_path / "invalid.json"

    with pytest.raises(ValueError):
        save_manifest(manifest, destination, registry)

    assert not destination.exists()


def test_manifest_rejects_unknown_top_level_fields(registry):
    manifest = create_manifest()
    manifest["unexpected_field"] = True

    with pytest.raises(ValueError, match="unexpected fields"):
        validate_manifest(manifest, registry)


def test_manifest_rejects_unknown_nested_processing_fields(registry):
    manifest = create_manifest()
    document = make_document(registry["sources"][0]["source_id"])
    document["processing"]["unexpected_field"] = True
    manifest["documents"].append(document)
    manifest["summary"]["document_count"] = 1
    manifest["summary"]["pending_review_count"] = 1
    manifest["summary"]["total_tokens"] = 20

    with pytest.raises(ValueError, match="unexpected fields"):
        validate_manifest(manifest, registry)


def test_manifest_rejects_timezone_naive_timestamp(registry):
    manifest = create_manifest("2026-11-13T12:00:00")

    with pytest.raises(ValueError, match="ISO 8601 timestamp"):
        validate_manifest(manifest, registry)


def test_summary_rejects_boolean_as_integer(registry):
    manifest = create_manifest()
    manifest["summary"]["document_count"] = True

    with pytest.raises(ValueError, match="non-negative integer"):
        validate_manifest(manifest, registry)


def test_registry_rejects_unknown_policy_fields(registry):
    invalid_registry = deepcopy(registry)
    invalid_registry["policy"]["unexpected_policy"] = True

    with pytest.raises(ValueError, match="unexpected fields"):
        validate_manifest(create_manifest(), invalid_registry)


def test_registry_rejects_unrecognized_license_policy_category(registry):
    invalid_registry = deepcopy(registry)
    invalid_registry["policy"]["core_license_policy"].append(
        "unrecognized-license"
    )

    with pytest.raises(ValueError, match="core_license_policy is invalid"):
        validate_manifest(create_manifest(), invalid_registry)


def test_registry_rejects_non_string_source_status(registry):
    invalid_registry = deepcopy(registry)
    invalid_registry["sources"][0]["approval_status"] = []

    with pytest.raises(ValueError, match="approval_status"):
        validate_manifest(create_manifest(), invalid_registry)


def test_approved_license_requires_https_url(approved_registry):
    source_id = approved_registry["sources"][0]["source_id"]
    document = make_document(source_id, status="approved", split="train")
    document["license"]["license_url"] = (
        "http://creativecommons.org/publicdomain/zero/1.0/"
    )

    with pytest.raises(ValueError, match="HTTPS"):
        add_document(create_manifest(), document, approved_registry)


def test_approved_document_requires_explicit_training_eligibility(
    approved_registry,
):
    source = approved_registry["sources"][0]
    source["training_eligibility"] = "held_pending_content_and_document_review"
    document = make_document(
        source["source_id"], status="approved", split="train"
    )

    with pytest.raises(ValueError, match="training_eligibility"):
        add_document(create_manifest(), document, approved_registry)


def test_cc_by_license_requires_attribution_text(approved_registry):
    source_id = approved_registry["sources"][0]["source_id"]
    document = make_document(source_id, status="approved", split="train")
    document["license"]["license_id"] = "CC-BY-4.0"
    document["license"]["license_url"] = (
        "https://creativecommons.org/licenses/by/4.0/"
    )
    document["license"]["attribution_text"] = None

    with pytest.raises(ValueError, match="attribution_text"):
        add_document(create_manifest(), document, approved_registry)


def test_near_duplicate_can_reference_canonical_document(registry):
    source_id = registry["sources"][0]["source_id"]
    manifest = create_manifest()

    canonical = make_document(
        source_id,
        document_id="canonical-document",
        content_hash="a",
    )
    canonical["deduplication"]["method"] = "sha256_and_near_duplicate"
    manifest = add_document(manifest, canonical, registry)

    duplicate = make_document(
        source_id,
        document_id="near-duplicate-document",
        content_hash="b",
    )
    duplicate["deduplication"] = {
        "method": "sha256_and_near_duplicate",
        "duplicate_of": "canonical-document",
    }
    manifest = add_document(manifest, duplicate, registry)

    assert len(manifest["documents"]) == 2
    assert (
        manifest["documents"][1]["deduplication"]["duplicate_of"]
        == "canonical-document"
    )


def test_near_duplicate_cannot_reference_another_duplicate(registry):
    source_id = registry["sources"][0]["source_id"]
    manifest = create_manifest()

    canonical = make_document(
        source_id,
        document_id="canonical-document",
        content_hash="a",
    )
    canonical["deduplication"]["method"] = "sha256_and_near_duplicate"
    manifest = add_document(manifest, canonical, registry)

    first_duplicate = make_document(
        source_id,
        document_id="first-near-duplicate",
        content_hash="b",
    )
    first_duplicate["deduplication"] = {
        "method": "sha256_and_near_duplicate",
        "duplicate_of": "canonical-document",
    }
    manifest = add_document(manifest, first_duplicate, registry)

    second_duplicate = make_document(
        source_id,
        document_id="second-near-duplicate",
        content_hash="c",
    )
    second_duplicate["deduplication"] = {
        "method": "sha256_and_near_duplicate",
        "duplicate_of": "first-near-duplicate",
    }

    with pytest.raises(ValueError, match="canonical document"):
        add_document(manifest, second_duplicate, registry)


def test_duplicate_reference_requires_near_duplicate_method(registry):
    source_id = registry["sources"][0]["source_id"]
    manifest = create_manifest()

    canonical = make_document(
        source_id,
        document_id="canonical-document",
        content_hash="a",
    )
    manifest = add_document(manifest, canonical, registry)

    duplicate = make_document(
        source_id,
        document_id="near-duplicate-document",
        content_hash="b",
    )
    duplicate["deduplication"] = {
        "method": "sha256_exact",
        "duplicate_of": "canonical-document",
    }

    with pytest.raises(ValueError, match="requires sha256_and_near_duplicate"):
        add_document(manifest, duplicate, registry)

