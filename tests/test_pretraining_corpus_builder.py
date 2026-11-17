import hashlib
import json
from pathlib import Path

import pytest

from data.build_pretraining_corpus import build_pretraining_corpus
from training.pretraining.manifest import validate_manifest


def make_environment(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    registry = json.loads(
        (project_root / "data/manifests/pretraining_source_registry.json")
        .read_text(encoding="utf-8")
    )
    source = registry["sources"][0]
    source_id = source["source_id"]

    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")

    processed_file = tmp_path / "processed" / "english.txt"
    processed_file.parent.mkdir(parents=True)
    record = "User: Explain a simple idea.\nAssistant: A clear explanation."
    processed_file.write_text(record + "\n", encoding="utf-8")

    raw_bytes = b'{"synthetic":"raw source"}'
    raw_hash = hashlib.sha256(raw_bytes).hexdigest()

    processed_manifest = {
        "source_files": {
            "synthetic/raw.jsonl": {
                "dataset_name": "synthetic-dataset",
                "repository": "example/synthetic-dataset",
                "source_revision": "a" * 40,
                "source_url": "https://example.org/dataset",
                "license": "CC0-1.0",
                "acquisition_status": "completed",
                "raw_content_bytes": len(raw_bytes),
                "raw_content_sha256": raw_hash,
            }
        },
        "subjects": {
            "english": {
                "output_file": str(processed_file),
                "sources": [
                    {
                        "source_file": "synthetic/raw.jsonl",
                        "record": 1,
                        "source_document_id": "upstream-document-001",
                        "improved": False,
                        "warnings": [],
                    }
                ],
            }
        },
    }

    processed_manifest_path = tmp_path / "processed_manifest.json"
    processed_manifest_path.write_text(
        json.dumps(processed_manifest), encoding="utf-8"
    )

    return {
        "registry": registry,
        "registry_path": registry_path,
        "source_id": source_id,
        "processed_manifest": processed_manifest_path,
        "source_mapping": {
            "example/synthetic-dataset": source_id,
        },
        "language_mapping": {"english": "en"},
    }


def build(environment, **overrides):
    arguments = {
        "processed_manifest_path": environment["processed_manifest"],
        "registry_path": environment["registry_path"],
        "source_mapping": environment["source_mapping"],
        "language_by_subject": environment["language_mapping"],
    }
    arguments.update(overrides)
    return build_pretraining_corpus(**arguments)


def test_builds_valid_pending_corpus_without_writing_files(tmp_path):
    environment = make_environment(tmp_path)

    manifest = build(environment)

    assert manifest["manifest_status"] == "draft"
    assert len(manifest["documents"]) == 1
    document = manifest["documents"][0]

    assert document["source_id"] == environment["source_id"]
    assert document["source_document_id"] == "upstream-document-001"
    assert document["source_revision"] == "a" * 40
    assert document["source_url"] == "https://example.org/dataset"
    assert document["content_bytes"] > 0
    assert len(document["content_sha256"]) == 64
    assert document["review"]["overall_status"] == "pending_review"
    assert document["license"]["review_status"] == "pending_review"
    assert document["split"] == "unassigned"
    assert document["token_count"] == 0
    assert not (tmp_path / "pretraining_corpus_manifest.json").exists()
    assert validate_manifest(manifest, environment["registry"])


def test_explicit_output_path_saves_only_the_manifest(tmp_path):
    environment = make_environment(tmp_path)
    destination = tmp_path / "draft-output.json"

    manifest = build(environment, output_path=destination)

    assert destination.is_file()
    saved = json.loads(destination.read_text(encoding="utf-8"))
    assert saved == manifest
    assert not (tmp_path / "documents").exists()


def test_rejects_missing_explicit_registry_mapping(tmp_path):
    environment = make_environment(tmp_path)

    with pytest.raises(ValueError, match="explicit registry mapping"):
        build(environment, source_mapping={})


def test_rejects_mapping_to_unknown_registry_source(tmp_path):
    environment = make_environment(tmp_path)

    with pytest.raises(ValueError, match="absent from registry"):
        build(
            environment,
            source_mapping={"example/synthetic-dataset": "not_registered"},
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("source_revision", None, "source_revision"),
        ("source_url", None, "source_url"),
        ("license", None, "license"),
        ("raw_content_sha256", "bad-hash", "raw_content_sha256"),
        ("raw_content_bytes", 0, "raw_content_bytes"),
    ],
)
def test_rejects_missing_or_invalid_acquisition_metadata(
    tmp_path, field, value, message
):
    environment = make_environment(tmp_path)
    processed = json.loads(
        environment["processed_manifest"].read_text(encoding="utf-8")
    )
    processed["source_files"]["synthetic/raw.jsonl"][field] = value
    environment["processed_manifest"].write_text(
        json.dumps(processed), encoding="utf-8"
    )

    with pytest.raises(ValueError, match=message):
        build(environment)


def test_rejects_missing_upstream_document_id(tmp_path):
    environment = make_environment(tmp_path)
    processed = json.loads(
        environment["processed_manifest"].read_text(encoding="utf-8")
    )
    processed["subjects"]["english"]["sources"][0][
        "source_document_id"
    ] = None
    environment["processed_manifest"].write_text(
        json.dumps(processed), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="source_document_id"):
        build(environment)


def test_rejects_unpinned_revision(tmp_path):
    environment = make_environment(tmp_path)
    processed = json.loads(
        environment["processed_manifest"].read_text(encoding="utf-8")
    )
    processed["source_files"]["synthetic/raw.jsonl"][
        "source_revision"
    ] = "main"
    environment["processed_manifest"].write_text(
        json.dumps(processed), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="pinned 40-character"):
        build(environment)


def test_rejects_missing_language_mapping(tmp_path):
    environment = make_environment(tmp_path)

    with pytest.raises(ValueError, match="language_by_subject"):
        build(environment, language_by_subject={})


def test_pending_documents_cannot_be_promoted_to_training(tmp_path):
    environment = make_environment(tmp_path)
    manifest = build(environment)
    manifest["manifest_status"] = "approved_for_training"

    with pytest.raises(ValueError):
        validate_manifest(manifest, environment["registry"])


def test_rejects_source_record_count_mismatch(tmp_path):
    environment = make_environment(tmp_path)
    processed = json.loads(
        environment["processed_manifest"].read_text(encoding="utf-8")
    )
    processed["subjects"]["english"]["sources"] = []
    environment["processed_manifest"].write_text(
        json.dumps(processed), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="count mismatch"):
        build(environment)
