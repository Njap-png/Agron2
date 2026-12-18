from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from training.pretraining.dataset import PretrainingDataset
from training.pretraining.manifest import create_manifest, validate_manifest


REGISTRY_PATH = Path("data/manifests/pretraining_source_registry.json")
APPROVAL_FIELDS = (
    "approval_status",
    "license_review_status",
    "content_review_status",
    "access_review_status",
    "training_eligibility",
)


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeLowLevelTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return FakeEncoding([ord(character) for character in text])


class FakeTokenizer:
    eos_token_id = 3
    context_length = 8

    def __init__(self):
        self.tokenizer = FakeLowLevelTokenizer()


@pytest.fixture
def environment(tmp_path):
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    registry = deepcopy(registry)

    source = registry["sources"][0]
    for field in APPROVAL_FIELDS:
        source[field] = "approved"
    source["training_eligibility"] = "eligible"

    registry_path = tmp_path / "registry.json"
    registry_path.write_text(
        json.dumps(registry, indent=2),
        encoding="utf-8",
    )

    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()

    return {
        "registry": registry,
        "registry_path": registry_path,
        "documents_dir": documents_dir,
        "manifest_path": tmp_path / "manifest.json",
        "source_id": source["source_id"],
    }


def make_approved_document(
    environment,
    document_id,
    text,
    split="train",
):
    raw_bytes = text.encode("utf-8")
    document_path = (
        environment["documents_dir"] / f"{document_id}.txt"
    )
    document_path.write_bytes(raw_bytes)

    return {
        "document_id": document_id,
        "source_id": environment["source_id"],
        "source_revision": "synthetic-test-revision",
        "source_document_id": document_id,
        "source_url": f"https://example.org/{document_id}",
        "content_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "content_bytes": len(raw_bytes),
        "language": "en",
        "subjects": ["general_english"],
        "license": {
            "license_id": "CC0-1.0",
            "license_url": (
                "https://creativecommons.org/publicdomain/zero/1.0/"
            ),
            "rights_basis": "Synthetic test fixture using CC0 terms.",
            "attribution_text": None,
            "review_status": "approved",
        },
        "token_count": len(text),
        "split": split,
        "processing": {
            "pipeline_version": "synthetic-test-1",
            "steps": ["synthetic_fixture"],
            "processed_sha256": None,
        },
        "deduplication": {
            "method": "sha256_exact",
            "duplicate_of": None,
        },
        "review": {
            "content_status": "approved",
            "license_status": "approved",
            "safety_status": "approved",
            "overall_status": "approved",
        },
    }


def write_manifest(environment, documents, status="approved_for_training"):
    manifest = create_manifest("2026-11-16T00:00:00+00:00")
    manifest["manifest_status"] = status
    manifest["documents"] = documents
    manifest["summary"] = {
        "document_count": len(documents),
        "approved_count": sum(
            item["review"]["overall_status"] == "approved"
            for item in documents
        ),
        "pending_review_count": sum(
            item["review"]["overall_status"] == "pending_review"
            for item in documents
        ),
        "excluded_count": sum(
            item["review"]["overall_status"] == "excluded"
            for item in documents
        ),
        "total_tokens": sum(item["token_count"] for item in documents),
    }

    validate_manifest(manifest, environment["registry"])
    environment["manifest_path"].write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


def make_dataset(environment, split="train", max_length=8):
    return PretrainingDataset(
        tokenizer=FakeTokenizer(),
        split=split,
        manifest_path=environment["manifest_path"],
        registry_path=environment["registry_path"],
        documents_dir=environment["documents_dir"],
        max_length=max_length,
    )


def test_loads_approved_document_and_returns_tensors(environment):
    document = make_approved_document(
        environment, "synthetic-document-001", "hello"
    )
    write_manifest(environment, [document])

    dataset = make_dataset(environment)
    example = dataset[0]

    assert len(dataset) == 1
    assert example["document_id"] == "synthetic-document-001"
    assert example["source_id"] == environment["source_id"]
    assert example["split"] == "train"
    assert example["input_ids"].dtype == torch.long
    assert example["labels"].dtype == torch.long
    assert torch.equal(example["input_ids"], example["labels"])
    assert example["input_ids"].tolist() == [
        ord(character) for character in "hello"
    ] + [FakeTokenizer.eos_token_id]


def test_rejects_draft_manifest(environment):
    document = make_approved_document(
        environment, "synthetic-document-002", "hello"
    )
    write_manifest(environment, [document], status="draft")

    with pytest.raises(ValueError, match="not approved_for_training"):
        make_dataset(environment)


def test_rejects_source_without_full_approval(environment):
    document = make_approved_document(
        environment, "synthetic-document-003", "hello"
    )
    write_manifest(environment, [document])

    environment["registry"]["sources"][0]["access_review_status"] = (
        "pending_review"
    )
    environment["registry_path"].write_text(
        json.dumps(environment["registry"]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not approved"):
        make_dataset(environment)


def test_rejects_unapproved_document(environment):
    document = make_approved_document(
        environment, "synthetic-document-004", "hello"
    )
    document["review"]["overall_status"] = "pending_review"
    document["review"]["content_status"] = "pending_review"
    document["review"]["license_status"] = "pending_review"
    document["review"]["safety_status"] = "pending_review"
    document["license"]["review_status"] = "pending_review"
    document["split"] = "unassigned"

    manifest = create_manifest("2026-11-16T00:00:00+00:00")
    manifest["documents"] = [document]
    manifest["summary"] = {
        "document_count": 1,
        "approved_count": 0,
        "pending_review_count": 1,
        "excluded_count": 0,
        "total_tokens": document["token_count"],
    }
    manifest["manifest_status"] = "draft"
    environment["manifest_path"].write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not approved_for_training"):
        make_dataset(environment)


def test_rejects_missing_document_file(environment):
    document = make_approved_document(
        environment, "synthetic-document-005", "hello"
    )
    (environment["documents_dir"] / "synthetic-document-005.txt").unlink()
    write_manifest(environment, [document])

    with pytest.raises(FileNotFoundError, match="Document file not found"):
        make_dataset(environment)


def test_rejects_byte_count_mismatch(environment):
    document = make_approved_document(
        environment, "synthetic-document-006", "hello"
    )
    document["content_bytes"] += 1
    write_manifest(environment, [document])

    with pytest.raises(ValueError, match="Byte-count mismatch"):
        make_dataset(environment)


def test_rejects_sha256_mismatch(environment):
    document = make_approved_document(
        environment, "synthetic-document-007", "hello"
    )
    document["content_sha256"] = "a" * 64
    write_manifest(environment, [document])

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        make_dataset(environment)


def test_rejects_invalid_utf8(environment):
    document = make_approved_document(
        environment, "synthetic-document-008", "hello"
    )
    path = environment["documents_dir"] / "synthetic-document-008.txt"
    raw_bytes = b"\xff\xfe\xfa"
    path.write_bytes(raw_bytes)
    document["content_bytes"] = len(raw_bytes)
    document["content_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    write_manifest(environment, [document])

    with pytest.raises(ValueError, match="not valid UTF-8"):
        make_dataset(environment)


def test_rejects_empty_document(environment):
    document = make_approved_document(
        environment, "synthetic-document-009", "hello"
    )
    path = environment["documents_dir"] / "synthetic-document-009.txt"
    raw_bytes = b"   "
    path.write_bytes(raw_bytes)
    document["content_bytes"] = len(raw_bytes)
    document["content_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    write_manifest(environment, [document])

    with pytest.raises(ValueError, match="no usable text"):
        make_dataset(environment)


def test_long_document_uses_low_level_tokenizer(environment):
    text = "abcdefghijklmnop"
    document = make_approved_document(
        environment, "synthetic-document-010", text
    )
    write_manifest(environment, [document])

    dataset = make_dataset(environment, max_length=8)

    assert len(dataset) == 3
    assert all(
        len(example["input_ids"]) <= 8
        for example in dataset.examples
    )


def test_eos_is_appended_once(environment):
    document = make_approved_document(
        environment, "synthetic-document-011", "abc"
    )
    write_manifest(environment, [document])

    dataset = make_dataset(environment)
    token_ids = dataset[0]["input_ids"].tolist()

    assert token_ids == [ord("a"), ord("b"), ord("c"), 3]
    assert token_ids.count(3) == 1


def test_windows_overlap_by_exactly_one_token(environment):
    text = "abcdefghijklmnop"
    document = make_approved_document(
        environment, "synthetic-document-012", text
    )
    write_manifest(environment, [document])

    dataset = make_dataset(environment, max_length=8)
    windows = [item["input_ids"].tolist() for item in dataset.examples]

    assert len(windows) == 3
    assert windows[0][-1] == windows[1][0]
    assert windows[1][-1] == windows[2][0]
    assert all(len(window) <= 8 for window in windows)


def test_every_next_token_target_is_covered_exactly_once(environment):
    text = "abcdefghijklmnop"
    document = make_approved_document(
        environment, "synthetic-document-013", text
    )
    write_manifest(environment, [document])

    dataset = make_dataset(environment, max_length=8)
    token_ids = [ord(character) for character in text] + [3]

    predicted_targets = []
    for example in dataset.examples:
        values = example["input_ids"].tolist()
        predicted_targets.extend(values[1:])

    assert predicted_targets == token_ids[1:]


def test_window_metadata_tracks_actual_token_offsets(environment):
    document = make_approved_document(
        environment, "synthetic-document-014", "abcdefghijklmnop"
    )
    write_manifest(environment, [document])

    dataset = make_dataset(environment, max_length=8)

    assert [
        (item["token_start"], item["token_end"])
        for item in dataset.examples
    ] == [(0, 8), (7, 15), (14, 17)]


def test_documents_do_not_share_windows(environment):
    first = make_approved_document(
        environment, "synthetic-document-015", "abcdefghijk"
    )
    second = make_approved_document(
        environment, "synthetic-document-016", "uvwxyz"
    )
    write_manifest(environment, [first, second])

    dataset = make_dataset(environment, max_length=8)

    assert set(dataset.document_ids) == {
        "synthetic-document-015",
        "synthetic-document-016",
    }
    assert all(
        example["document_id"] in dataset.document_ids
        for example in dataset.examples
    )


def test_split_selection_prevents_cross_split_loading(environment):
    train = make_approved_document(
        environment, "synthetic-document-017", "training", "train"
    )
    validation = make_approved_document(
        environment, "synthetic-document-018", "validate", "validation"
    )
    test = make_approved_document(
        environment, "synthetic-document-019", "testing", "test"
    )
    write_manifest(environment, [train, validation, test])

    for split in ("train", "validation", "test"):
        dataset = make_dataset(environment, split=split)
        assert set(dataset.document_ids) == {
            {
                "train": "synthetic-document-017",
                "validation": "synthetic-document-018",
                "test": "synthetic-document-019",
            }[split]
        }
        assert all(item["split"] == split for item in dataset.examples)


def test_rejects_invalid_split(environment):
    document = make_approved_document(
        environment, "synthetic-document-020", "hello"
    )
    write_manifest(environment, [document])

    with pytest.raises(ValueError, match="split must be"):
        make_dataset(environment, split="development")


def test_rejects_max_length_beyond_context(environment):
    document = make_approved_document(
        environment, "synthetic-document-021", "hello"
    )
    write_manifest(environment, [document])

    with pytest.raises(ValueError, match="cannot exceed"):
        make_dataset(environment, max_length=9)


def test_rejects_empty_split(environment):
    train = make_approved_document(
        environment, "synthetic-document-022", "training", "train"
    )
    validation = make_approved_document(
        environment, "synthetic-document-023", "validate", "validation"
    )
    write_manifest(environment, [train, validation])

    with pytest.raises(ValueError, match="No valid training windows"):
        make_dataset(environment, split="test")


def test_rejects_invalid_tokenizer(environment):
    document = make_approved_document(
        environment, "synthetic-document-024", "hello"
    )
    write_manifest(environment, [document])

    with pytest.raises(TypeError, match="eos_token_id"):
        PretrainingDataset(
            tokenizer=object(),
            split="train",
            manifest_path=environment["manifest_path"],
            registry_path=environment["registry_path"],
            documents_dir=environment["documents_dir"],
        )


def test_rejects_too_small_max_length(environment):
    document = make_approved_document(
        environment, "synthetic-document-025", "hello"
    )
    write_manifest(environment, [document])

    with pytest.raises(ValueError, match="at least 3"):
        make_dataset(environment, max_length=2)
