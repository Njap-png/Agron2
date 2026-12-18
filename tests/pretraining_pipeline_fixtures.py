from copy import deepcopy
import hashlib
import json
from pathlib import Path

from training.pretraining.manifest import create_manifest, validate_manifest
from training.pretraining.dataset import PretrainingDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = (
    PROJECT_ROOT / "data" / "manifests" / "pretraining_source_registry.json"
)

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
        if add_special_tokens is not False:
            raise AssertionError("Special tokens must be disabled.")
        return FakeEncoding([ord(character) for character in text])


class FakeTokenizer:
    eos_token_id = 3
    context_length = 8

    def __init__(self):
        self.tokenizer = FakeLowLevelTokenizer()


def build_environment(tmp_path):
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


def make_approved_document(environment, document_id, text, split):
    raw_bytes = text.encode("utf-8")
    document_path = (
        environment["documents_dir"] / f"{document_id}.txt"
    )
    document_path.write_bytes(raw_bytes)

    return {
        "document_id": document_id,
        "source_id": environment["source_id"],
        "source_revision": "synthetic-pipeline-test",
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
            "rights_basis": "Synthetic test fixture only.",
            "attribution_text": None,
            "review_status": "approved",
        },
        "token_count": len(text),
        "split": split,
        "processing": {
            "pipeline_version": "synthetic-pipeline-test-1",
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


def write_manifest(environment, documents):
    manifest = create_manifest("2026-11-16T00:00:00+00:00")
    manifest["manifest_status"] = "approved_for_training"
    manifest["documents"] = documents
    manifest["summary"] = {
        "document_count": len(documents),
        "approved_count": sum(
            item["review"]["overall_status"] == "approved"
            for item in documents
        ),
        "pending_review_count": 0,
        "excluded_count": 0,
        "total_tokens": sum(item["token_count"] for item in documents),
    }

    validate_manifest(manifest, environment["registry"])

    environment["manifest_path"].write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    return manifest


def make_dataset(environment, split, max_length=5):
    return PretrainingDataset(
        tokenizer=FakeTokenizer(),
        split=split,
        manifest_path=environment["manifest_path"],
        registry_path=environment["registry_path"],
        documents_dir=environment["documents_dir"],
        max_length=max_length,
    )
