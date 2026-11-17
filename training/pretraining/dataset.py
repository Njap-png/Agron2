"""Verified raw-text dataset for causal language-model pretraining."""

import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from training.pretraining.manifest import (
    load_source_registry,
    validate_manifest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "manifests" / "pretraining_corpus_manifest.json"
)
DEFAULT_REGISTRY_PATH = (
    PROJECT_ROOT / "data" / "manifests" / "pretraining_source_registry.json"
)
DEFAULT_DOCUMENTS_DIR = (
    PROJECT_ROOT / "data" / "raw" / "pretraining" / "documents"
)

APPROVAL_FIELDS = (
    "approval_status",
    "license_review_status",
    "content_review_status",
    "access_review_status",
)


class PretrainingDataset(Dataset):
    """Load approved documents and create independent causal-LM windows."""

    def __init__(
        self,
        tokenizer,
        split,
        manifest_path=DEFAULT_MANIFEST_PATH,
        registry_path=DEFAULT_REGISTRY_PATH,
        documents_dir=DEFAULT_DOCUMENTS_DIR,
        max_length=None,
    ):
        if tokenizer is None:
            raise ValueError("A tokenizer must be provided.")

        if split not in ("train", "validation", "test"):
            raise ValueError(
                "split must be 'train', 'validation', or 'test'."
            )

        for token_name in ("eos_token_id", "context_length"):
            value = getattr(tokenizer, token_name, None)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"Tokenizer must provide an integer {token_name}."
                )

        low_level_tokenizer = getattr(tokenizer, "tokenizer", None)
        if not callable(getattr(low_level_tokenizer, "encode", None)):
            raise TypeError(
                "Tokenizer must expose a low-level tokenizer with encode()."
            )

        if max_length is None:
            max_length = tokenizer.context_length

        if (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or max_length < 3
        ):
            raise ValueError("max_length must be an integer of at least 3.")

        if max_length > tokenizer.context_length:
            raise ValueError(
                "max_length cannot exceed the tokenizer context length."
            )

        self.tokenizer = tokenizer
        self.split = split
        self.max_length = max_length
        self.documents_dir = Path(documents_dir)
        self.examples = []
        self.document_ids = []
        self.document_token_counts = {}

        manifest_path = Path(manifest_path)
        registry_path = Path(registry_path)

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Pretraining manifest not found: {manifest_path}"
            )

        if not registry_path.is_file():
            raise FileNotFoundError(
                f"Pretraining source registry not found: {registry_path}"
            )

        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)

        registry = load_source_registry(registry_path)

        if not validate_manifest(manifest, registry):
            raise ValueError("Pretraining manifest validation failed.")

        if manifest.get("manifest_status") != "approved_for_training":
            raise ValueError(
                "Pretraining manifest is not approved_for_training."
            )

        sources_by_id = {
            source["source_id"]: source
            for source in registry["sources"]
        }

        for document in manifest["documents"]:
            source = sources_by_id.get(document["source_id"])

            if source is None:
                raise ValueError(
                    f"Document {document['document_id']!r} references "
                    "an unknown source."
                )

            if any(
                source.get(field) != "approved"
                for field in APPROVAL_FIELDS
            ):
                raise ValueError(
                    f"Source {source['source_id']!r} is not fully approved."
                )

            if document["review"]["overall_status"] != "approved":
                raise ValueError(
                    f"Document {document['document_id']!r} is not approved."
                )

            if document["license"]["review_status"] != "approved":
                raise ValueError(
                    f"Document {document['document_id']!r} has an "
                    "unapproved license."
                )

            if document["split"] != split:
                continue

            self._load_document(document)

        if not self.examples:
            raise ValueError(
                f"No valid training windows were found for split {split!r}."
            )

    def _load_document(self, document):
        """Verify, tokenize, and window one approved document."""
        document_id = document["document_id"]
        path = self.documents_dir / f"{document_id}.txt"

        if not path.is_file():
            raise FileNotFoundError(
                f"Document file not found for {document_id!r}: {path}"
            )

        raw_bytes = path.read_bytes()

        if len(raw_bytes) != document["content_bytes"]:
            raise ValueError(
                f"Byte-count mismatch for document {document_id!r}."
            )

        actual_hash = hashlib.sha256(raw_bytes).hexdigest()

        if actual_hash != document["content_sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for document {document_id!r}."
            )

        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Document {document_id!r} is not valid UTF-8."
            ) from exc

        if not text.strip():
            raise ValueError(
                f"Document {document_id!r} contains no usable text."
            )

        encoded = self.tokenizer.tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        token_ids = list(encoded.ids)

        if not token_ids:
            raise ValueError(
                f"Document {document_id!r} produced no tokens."
            )

        token_ids.append(self.tokenizer.eos_token_id)

        if len(token_ids) < 2:
            raise ValueError(
                f"Document {document_id!r} is too short for causal training."
            )

        # Consecutive windows overlap by one token. The final token of
        # one window provides context for predicting the first new token
        # in the next window. Every next-token target is therefore covered
        # exactly once without crossing document boundaries.
        windows = []
        starts = []
        start = 0

        while start < len(token_ids):
            end = min(start + self.max_length, len(token_ids))
            windows.append(token_ids[start:end])
            starts.append(start)

            if end == len(token_ids):
                break

            start += self.max_length - 1

        for window_id, (window, start) in enumerate(zip(windows, starts)):
            if len(window) < 2:
                raise RuntimeError(
                    f"Document {document_id!r} produced a window "
                    "with fewer than two tokens."
                )

            if len(window) > self.max_length:
                raise RuntimeError(
                    "Internal error: pretraining window exceeds max_length."
                )

            self.examples.append({
                "input_ids": torch.tensor(window, dtype=torch.long),
                "labels": torch.tensor(window, dtype=torch.long),
                "document_id": document_id,
                "source_id": document["source_id"],
                "split": document["split"],
                "window_id": window_id,
                "token_start": start,
                "token_end": start + len(window),
            })

        self.document_ids.append(document_id)
        self.document_token_counts[document_id] = len(token_ids)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]
