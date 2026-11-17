import json
from copy import deepcopy
from pathlib import Path

import pytest


MANIFEST_PATH = Path(
    "data/manifests/mitre_attack_v20_1_review_decisions.json"
)

EXPECTED_COUNTS = {
    "Include": 36,
    "Transform": 42,
    "Hold": 14,
}

EXPECTED_BATCHES = [125, 126, 127, 128, 129, 130, 131]


@pytest.fixture
def manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def collect_decisions(data):
    decisions = []

    for batch in data["review_batches"]:
        for group in batch["decision_groups"]:
            for number in group["analytic_numbers"]:
                decisions.append((number, group["decision"]))

    return decisions


def calculate_counts(data):
    counts = {"Include": 0, "Transform": 0, "Hold": 0}

    for _, decision in collect_decisions(data):
        if decision not in counts:
            raise ValueError(f"Unknown decision: {decision}")
        counts[decision] += 1

    return counts


def validate_review_manifest(data):
    """Validate the core invariants of this partial review record."""
    assert data["format_version"] == 1
    assert data["manifest_status"] == "partial_documentation"

    source = data["source"]
    assert source["source_id"] == "mitre_attack"
    assert source["source_version"] == "v20.1"
    assert source["source_revision"] == (
        "f59b03ecf828579d5f9e93683ce25b7e2e5fd9d7"
    )
    assert source["source_file_bytes"] == 55277605
    assert source["source_file_git_blob_sha1"] == (
        "4acfc94abd56693ca590ccab493c087deaa7cfb5"
    )

    batches = data["review_batches"]
    assert [batch["batch_number"] for batch in batches] == EXPECTED_BATCHES

    decisions = collect_decisions(data)
    numbers = [number for number, _ in decisions]

    assert len(numbers) == 92
    assert len(numbers) == len(set(numbers))
    assert all(isinstance(number, int) and number > 0 for number in numbers)

    counts = calculate_counts(data)
    assert counts == EXPECTED_COUNTS

    coverage = data["coverage"]
    assert coverage["documented_decision_count"] == 92
    assert coverage["decision_counts"] == EXPECTED_COUNTS
    assert coverage[
        "flagged_records_without_recoverable_individual_decision"
    ] == 1318
    assert coverage["unresolved_status"] == "pending_review"

    return True


def test_manifest_loads_as_valid_json(manifest):
    assert isinstance(manifest, dict)


def test_manifest_has_expected_identity(manifest):
    assert manifest["manifest_name"] == (
        "MITRE ATT&CK Enterprise v20.1 Analytic Review Decisions"
    )
    assert manifest["manifest_status"] == "partial_documentation"


def test_pinned_source_metadata_is_correct(manifest):
    source = manifest["source"]

    assert source["source_id"] == "mitre_attack"
    assert source["source_version"] == "v20.1"
    assert source["source_revision"] == (
        "f59b03ecf828579d5f9e93683ce25b7e2e5fd9d7"
    )
    assert source["source_file_bytes"] == 55277605
    assert source["source_file_git_blob_sha1"] == (
        "4acfc94abd56693ca590ccab493c087deaa7cfb5"
    )


def test_only_documented_batches_are_present(manifest):
    assert [
        batch["batch_number"] for batch in manifest["review_batches"]
    ] == EXPECTED_BATCHES


def test_decision_totals_are_correct(manifest):
    assert calculate_counts(manifest) == EXPECTED_COUNTS


def test_all_analytic_numbers_are_unique(manifest):
    numbers = [
        number for number, _ in collect_decisions(manifest)
    ]

    assert len(numbers) == 92
    assert len(numbers) == len(set(numbers))


def test_unresolved_records_remain_pending(manifest):
    coverage = manifest["coverage"]

    assert coverage[
        "flagged_records_without_recoverable_individual_decision"
    ] == 1318
    assert coverage["unresolved_status"] == "pending_review"


def test_partial_manifest_does_not_claim_training_approval(manifest):
    assert manifest["manifest_status"] != "approved_for_training"
    assert any(
        "does not approve" in item.lower()
        for item in manifest["limitations"]
    )


def test_review_manifest_invariants_pass(manifest):
    assert validate_review_manifest(manifest)


def test_duplicate_analytic_number_is_detected(manifest):
    altered = deepcopy(manifest)
    first_group = altered["review_batches"][0]["decision_groups"][0]
    second_group = altered["review_batches"][0]["decision_groups"][1]

    second_group["analytic_numbers"].append(
        first_group["analytic_numbers"][0]
    )

    numbers = [
        number for number, _ in collect_decisions(altered)
    ]

    with pytest.raises(AssertionError):
        assert len(numbers) == len(set(numbers))


def test_incorrect_decision_totals_are_detected(manifest):
    altered = deepcopy(manifest)
    altered["review_batches"][0]["decision_groups"][0][
        "analytic_numbers"
    ].pop()

    with pytest.raises(AssertionError):
        validate_review_manifest(altered)


def test_unknown_decision_is_rejected(manifest):
    altered = deepcopy(manifest)
    altered["review_batches"][0]["decision_groups"][0][
        "decision"
    ] = "Approved"

    with pytest.raises(ValueError, match="Unknown decision"):
        calculate_counts(altered)


def test_wrong_source_revision_is_detected(manifest):
    altered = deepcopy(manifest)
    altered["source"]["source_revision"] = "unverified-revision"

    with pytest.raises(AssertionError):
        validate_review_manifest(altered)


def test_wrong_batch_list_is_detected(manifest):
    altered = deepcopy(manifest)
    altered["review_batches"].pop()

    with pytest.raises(AssertionError):
        validate_review_manifest(altered)
