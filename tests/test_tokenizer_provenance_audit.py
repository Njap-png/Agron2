import hashlib
import json
from pathlib import Path

from data.audit_tokenizer_provenance import (
    build_audit,
    classify_source,
    sha256_file,
    write_report,
)


def test_sha256_file_matches_standard_digest(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_bytes(b"Agron2 provenance")
    assert sha256_file(path) == hashlib.sha256(b"Agron2 provenance").hexdigest()


def test_classify_source_does_not_confuse_completed_with_approved():
    assert classify_source({"status": "completed"}, None) == "pending_provenance_review"


def test_classify_source_preserves_explicit_exclusion():
    review = {"review_decision": {"overall_approval_status": "excluded"}}
    assert classify_source({"status": "completed"}, review) == "reviewed_excluded"


def test_classify_source_keeps_candidate_held():
    review = {"review_decision": {"overall_approval_status": "candidate"}}
    assert classify_source({"status": "completed"}, review) == "candidate_held_pending_review"


def test_incomplete_acquisition_is_not_approved():
    assert classify_source({"status": "incomplete"}, None) == "acquisition_incomplete"


def test_missing_manifest_is_reported():
    assert classify_source(None, None) == "source_manifest_missing"


def test_audit_records_hash_mismatch_without_changing_input(tmp_path):
    data = tmp_path / "data"
    (data / "processed_expanded").mkdir(parents=True)
    (data / "manifests").mkdir(parents=True)
    content = b"tokenizer input"
    source = data / "processed_expanded" / "unknown.txt"
    source.write_bytes(content)

    metadata = {
        "model_name": "test",
        "training_files": [{
            "path": "data/processed_expanded/unknown.txt",
            "size_bytes": len(content),
            "sha256": "0" * 64,
        }],
    }
    (data / "processed_expanded" / "tokenizer_metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    (data / "manifests" / "processed_dataset_expanded_manifest.json").write_text(
        json.dumps({"subjects": {}}), encoding="utf-8"
    )

    before = source.read_bytes()
    report = build_audit(tmp_path)
    after = source.read_bytes()

    assert report["tokenizer_files"][0]["integrity_status"] == "metadata_mismatch"
    assert report["summary"]["training_eligibility_established"] is False
    assert before == after


def test_report_writer_creates_json_report(tmp_path):
    data = tmp_path / "data"
    (data / "processed_expanded").mkdir(parents=True)
    (data / "manifests").mkdir(parents=True)
    (data / "processed_expanded" / "tokenizer_metadata.json").write_text(
        json.dumps({"training_files": []}), encoding="utf-8"
    )
    (data / "manifests" / "processed_dataset_expanded_manifest.json").write_text(
        json.dumps({"subjects": {}}), encoding="utf-8"
    )

    output, report = write_report(tmp_path)
    saved = json.loads(output.read_text(encoding="utf-8"))

    assert output.is_file()
    assert saved["report_type"] == report["report_type"]
    assert saved["read_only_audit"] is True
