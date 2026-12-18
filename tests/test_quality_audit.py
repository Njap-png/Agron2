import pytest

from data.quality_audit import audit_records, detect_sensitive_categories


def record(index, text, file="synthetic.txt"):
    return {
        "file": file,
        "record": index,
        "source_id": "synthetic_source",
        "source_document_id": f"upstream-{index}",
        "text": text,
    }


def test_exact_duplicates_are_reported_with_locations_only():
    report = audit_records([
        record(1, "User: Explain the process. Assistant: It works."),
        record(2, "User:  Explain   the process. Assistant: IT WORKS."),
    ])

    assert report["summary"]["exact_duplicate_records"] == 1
    assert report["exact_duplicates"][0]["duplicate_of"]["record"] == 1
    assert "text" not in report["exact_duplicates"][0]


def test_near_duplicates_use_word_shingle_jaccard():
    report = audit_records([
        record(1, "alpha beta gamma delta epsilon zeta eta theta iota kappa mu nu xi omicron pi"),
        record(2, "alpha beta gamma delta epsilon zeta eta theta iota kappa mu nu xi omicron rho"),
    ])

    assert report["summary"]["near_duplicate_records"] == 1
    assert report["near_duplicates"][0]["near_duplicate_of"]["record"] == 1
    assert report["near_duplicates"][0]["jaccard_similarity"] >= 0.85


def test_sensitive_detection_reports_categories_without_values():
    text = (
        "Contact person@example.org or 123-45-6789. "
        "Token: ghp_abcdefghijklmnopqrstuvwxyz1234567890"
    )
    categories = detect_sensitive_categories(text)
    report = audit_records([record(1, text)])

    assert "email_address" in categories
    assert "us_ssn" in categories
    assert "github_token" in categories
    finding = report["sensitive_data_candidates"][0]
    assert "person@example.org" not in str(finding)
    assert "123-45-6789" not in str(finding)
    assert "github_token" in finding["categories"]


def test_sensitive_detection_does_not_emit_matched_values():
    report = audit_records([record(1, "Private key: -----BEGIN PRIVATE KEY-----")])
    serialized = str(report)

    assert "PRIVATE KEY-----" not in serialized
    assert "private_key_marker" in serialized


def test_invalid_near_duplicate_threshold_is_rejected():
    with pytest.raises(ValueError, match="threshold"):
        audit_records([], near_duplicate_threshold=0.0)


def test_exact_duplicates_are_not_double_counted_as_near_duplicates():
    report = audit_records([
        record(1, "alpha beta gamma delta epsilon zeta"),
        record(2, "alpha beta gamma delta epsilon zeta"),
    ])

    assert report["summary"]["exact_duplicate_records"] == 1
    assert report["summary"]["near_duplicate_records"] == 0
