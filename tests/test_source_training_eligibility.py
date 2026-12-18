import json

import pytest

from data.build_processed_dataset import require_training_eligible_source


def make_registry(tmp_path, source):
    registry = {
        "format_version": 1,
        "registry_name": "Synthetic test registry",
        "registry_version": "1.0.0",
        "created_date": "2026-12-18",
        "purpose": "Test-only source eligibility fixture.",
        "policy": {
            "commercial_use_assumption": "Unconfirmed",
            "core_license_policy": ["public_domain"],
            "review_required_for": ["unknown terms"],
            "default_decision": "exclude_until_reviewed",
            "document_level_review_required": True,
            "preserve_attribution": True,
            "preserve_source_provenance": True,
            "respect_opt_out_and_removal_requests": True,
        },
        "sources": [source],
    }
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    return path


def source_record(**overrides):
    source = {
        "source_id": "synthetic",
        "approval_status": "approved",
        "license_review_status": "approved",
        "content_review_status": "approved",
        "access_review_status": "approved",
        "training_eligibility": "eligible",
    }
    source.update(overrides)
    return source


def test_accepts_only_fully_approved_training_source(tmp_path):
    path = make_registry(tmp_path, source_record())
    assert require_training_eligible_source("synthetic", path) is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("approval_status", "candidate"),
        ("approval_status", "rejected"),
        ("license_review_status", "pending_review"),
        ("content_review_status", "pending_review"),
        ("access_review_status", "pending_review"),
        ("training_eligibility", "held_pending_review"),
        ("training_eligibility", "excluded"),
        ("training_eligibility", "excluded_evaluation_only"),
    ],
)
def test_blocks_candidate_held_rejected_and_evaluation_only_sources(
    tmp_path, field, value
):
    path = make_registry(tmp_path, source_record(**{field: value}))
    with pytest.raises(ValueError, match="Training blocked"):
        require_training_eligible_source("synthetic", path)


def test_blocks_unknown_source_id(tmp_path):
    path = make_registry(tmp_path, source_record())
    with pytest.raises(ValueError, match="absent from the source registry"):
        require_training_eligible_source("unknown", path)


def test_blocks_missing_source_id(tmp_path):
    path = make_registry(tmp_path, source_record())
    with pytest.raises(ValueError, match="canonical source_id"):
        require_training_eligible_source(None, path)
