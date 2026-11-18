import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data" / "manifests"

EXPECTED = {
    "nan_do_python": {
        "repository": "Nan-Do/instructional_code-search-net-python",
        "revision": "98ba5e1cd9f9603eb9860e9409deaffd34829530",
    },
    "nan_do_javascript": {
        "repository": "Nan-Do/instructional_code-search-net-javacript",
        "revision": "fd5c7162245201239cb44863334ef01ca9457a6d",
    },
}

def load_review(name):
    path = MANIFESTS / f"{name}_provenance_review.json"
    return json.loads(path.read_text(encoding="utf-8"))

def test_both_nan_do_reviews_exist():
    for name in EXPECTED:
        assert (MANIFESTS / f"{name}_provenance_review.json").is_file()

def test_reviews_identify_correct_repositories_and_observed_revisions():
    for name, expected in EXPECTED.items():
        review = load_review(name)
        assert review["source"]["repository"] == expected["repository"]
        assert (
            review["source"]["current_upstream_revision_observed"]
            == expected["revision"]
        )
        assert review["source"]["current_revision_is_historical_acquisition_revision"] is False

def test_reviews_do_not_claim_historical_revision_was_established():
    for name in EXPECTED:
        review = load_review(name)
        history = review["historical_acquisition"]
        assert history["original_downloader_pinned_revision"] is None
        assert history["historical_revision_independently_established"] is False
        assert history["current_revision_observed_during_review"] != history["original_downloader_pinned_revision"]

def test_reviews_preserve_unresolved_source_license_status():
    for name in EXPECTED:
        review = load_review(name)
        license_review = review["license_review"]
        assert license_review["license"] == "Apache-2.0"
        assert license_review["license_review_status"] == "partial_pending_underlying_source_review"
        assert "not_verified" in license_review["notice_preservation_status"]

def test_reviews_do_not_approve_training():
    for name in EXPECTED:
        decision = load_review(name)["review_decision"]
        assert decision["overall_approval_status"] == "candidate"
        assert decision["training_eligibility"] == "held_pending_provenance_and_license_review"
        assert decision["training_approval_granted"] is False

def test_reviews_record_missing_record_level_provenance():
    for name in EXPECTED:
        verification = load_review(name)["import_verification"]
        assert verification["upstream_record_ids_preserved"] is False
        assert verification["upstream_record_level_match"] is False
        assert verification["byte_for_byte_match"] is None

def test_original_acquisition_manifests_remain_unmodified_in_structure():
    for name, expected in EXPECTED.items():
        source = json.loads(
            (MANIFESTS / f"{name}.json").read_text(encoding="utf-8")
        )
        assert source["repository"] == expected["repository"]
        assert "revision" not in source
        assert "pinned_revision" not in source
