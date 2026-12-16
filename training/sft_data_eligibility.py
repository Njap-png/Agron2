"""Fail-closed source eligibility checks for supervised fine-tuning."""

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from training.pretraining.manifest import load_source_registry


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "manifests" / "processed_dataset_expanded_manifest.json"
)
DEFAULT_SOURCE_REGISTRY_PATH = (
    PROJECT_ROOT / "data" / "manifests" / "pretraining_source_registry.json"
)
DEFAULT_ELIGIBILITY_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "manifests" / "sft_training_eligibility.json"
)

SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")
REVISION_PATTERN = re.compile(r"^[a-f0-9]{40}$")
ATTRIBUTION_LICENSES = {
    "CC-BY-4.0",
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "0BSD",
    "Zlib",
}
ALLOWED_LICENSES = {
    "public_domain",
    "Public Domain",
    "Public-Domain",
    "CC0-1.0",
    "CC-BY-4.0",
    *ATTRIBUTION_LICENSES,
}


def _read_json(path, label):
    path = Path(path)
    if not path.is_file():
        raise ValueError(
            f"SFT training is blocked: required {label} is missing: {path}"
        )
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"Invalid {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return value


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string.")


def _require_https(value, label):
    _require_text(value, label)
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"{label} must be an HTTPS URL.")


def validate_sft_training_eligibility(
    *,
    processed_manifest_path=DEFAULT_PROCESSED_MANIFEST_PATH,
    source_registry_path=DEFAULT_SOURCE_REGISTRY_PATH,
    eligibility_manifest_path=DEFAULT_ELIGIBILITY_MANIFEST_PATH,
):
    """Verify explicit approvals and bind them to exact data/registry hashes.

    This gate deliberately fails closed. A license declaration, successful
    download, local checksum, or candidate registry entry is not approval.
    """
    processed_path = Path(processed_manifest_path)
    registry_path = Path(source_registry_path)
    eligibility_path = Path(eligibility_manifest_path)

    processed = _read_json(processed_path, "processed dataset manifest")
    registry = load_source_registry(registry_path)
    eligibility = _read_json(eligibility_path, "SFT training eligibility manifest")

    required_fields = {
        "format_version",
        "status",
        "created_at",
        "processed_manifest_sha256",
        "source_registry_sha256",
        "sources",
    }
    if set(eligibility) != required_fields:
        raise ValueError(
            "SFT training eligibility manifest has missing or unexpected fields."
        )
    if eligibility["format_version"] != 1:
        raise ValueError("Unsupported SFT training eligibility format version.")
    if eligibility["status"] != "approved_for_training":
        raise ValueError(
            "SFT training eligibility manifest is not approved_for_training."
        )

    created_at = eligibility["created_at"]
    try:
        parsed = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError
    except (TypeError, ValueError, AttributeError) as error:
        raise ValueError(
            "Eligibility created_at must be a timezone-aware ISO 8601 timestamp."
        ) from error

    if eligibility["processed_manifest_sha256"] != _sha256_file(processed_path):
        raise ValueError(
            "SFT training eligibility does not match the current processed dataset manifest."
        )
    if eligibility["source_registry_sha256"] != _sha256_file(registry_path):
        raise ValueError(
            "SFT training eligibility does not match the current source registry."
        )

    source_files = processed.get("source_files")
    subjects = processed.get("subjects")
    if not isinstance(source_files, dict) or not source_files:
        raise ValueError(
            "Processed dataset manifest lacks source_files provenance; SFT is blocked."
        )
    if not isinstance(subjects, dict) or not subjects:
        raise ValueError("Processed dataset manifest has no subject records.")

    used_files = set()
    for subject, details in subjects.items():
        if not isinstance(details, dict) or not isinstance(details.get("sources"), list):
            raise ValueError(f"Processed manifest subject {subject!r} lacks source mappings.")
        for record in details["sources"]:
            if not isinstance(record, dict):
                raise ValueError("Processed manifest source mapping must be an object.")
            source_file = record.get("source_file")
            _require_text(source_file, "processed source_file")
            used_files.add(source_file)

    source_records = {
        item["source_id"]: item
        for item in registry["sources"]
    }
    used_sources = {}
    record_counts = {}
    for source_file in used_files:
        metadata = source_files.get(source_file)
        if not isinstance(metadata, dict):
            raise ValueError(
                f"Processed source {source_file!r} has no top-level provenance metadata."
            )
        source_id = metadata.get("source_id")
        _require_text(source_id, f"{source_file}.source_id")
        source_revision = metadata.get("source_revision")
        if (
            not isinstance(source_revision, str)
            or not REVISION_PATTERN.fullmatch(source_revision)
        ):
            raise ValueError(
                f"Processed source {source_file!r} lacks an immutable 40-character revision."
            )
        license_id = metadata.get("license")
        _require_text(license_id, f"{source_file}.license")
        if source_id not in source_records:
            raise ValueError(f"Processed source {source_file!r} is absent from the source registry.")
        existing = used_sources.get(source_id)
        identity = (source_revision, license_id)
        if existing is not None and existing != identity:
            raise ValueError(f"Source {source_id!r} has inconsistent revisions or licenses.")
        used_sources[source_id] = identity
        record_counts[source_id] = record_counts.get(source_id, 0) + sum(
            1
            for details in subjects.values()
            for record in details["sources"]
            if record["source_file"] == source_file
        )

    approved_entries = eligibility["sources"]
    if not isinstance(approved_entries, list) or not approved_entries:
        raise ValueError("Eligibility manifest must list every approved source.")
    entries = {}
    expected_entry_fields = {
        "source_id",
        "source_revision",
        "license_id",
        "license_url",
        "rights_basis",
        "attribution_text",
        "approved_record_count",
        "approval_reference",
    }
    for entry in approved_entries:
        if not isinstance(entry, dict) or set(entry) != expected_entry_fields:
            raise ValueError("Eligibility source entry has missing or unexpected fields.")
        source_id = entry["source_id"]
        _require_text(source_id, "eligibility source_id")
        if source_id in entries:
            raise ValueError(f"Duplicate eligibility source: {source_id}")
        entries[source_id] = entry

    if set(entries) != set(used_sources):
        raise ValueError(
            "Eligibility manifest source IDs do not exactly match processed dataset sources."
        )

    for source_id, (revision, processed_license) in used_sources.items():
        source = source_records[source_id]
        for field in (
            "approval_status",
            "license_review_status",
            "content_review_status",
            "access_review_status",
        ):
            if source.get(field) != "approved":
                raise ValueError(
                    f"SFT source {source_id!r} is not approved: {field} must be 'approved'."
                )
        if source.get("training_eligibility") != "eligible":
            raise ValueError(
                f"SFT source {source_id!r} lacks explicit training_eligibility='eligible'."
            )
        if source.get("approved_revision") != revision:
            raise ValueError(
                f"SFT source {source_id!r} approved_revision does not match processed data."
            )

        entry = entries[source_id]
        if entry["source_revision"] != revision:
            raise ValueError(f"SFT eligibility revision mismatch for source {source_id!r}.")
        if entry["license_id"] != processed_license:
            raise ValueError(f"SFT eligibility license mismatch for source {source_id!r}.")
        if entry["license_id"] not in ALLOWED_LICENSES:
            raise ValueError(f"License {entry['license_id']!r} is not permitted by core policy.")
        _require_https(entry["license_url"], f"{source_id}.license_url")
        _require_text(entry["rights_basis"], f"{source_id}.rights_basis")
        _require_text(entry["approval_reference"], f"{source_id}.approval_reference")
        if entry["license_id"] in ATTRIBUTION_LICENSES:
            _require_text(entry["attribution_text"], f"{source_id}.attribution_text")
        elif entry["attribution_text"] is not None and not isinstance(
            entry["attribution_text"], str
        ):
            raise ValueError(f"{source_id}.attribution_text must be text or null.")

        count = entry["approved_record_count"]
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
            or count != record_counts[source_id]
        ):
            raise ValueError(
                f"Approved record count mismatch for source {source_id!r}."
            )

    return True
