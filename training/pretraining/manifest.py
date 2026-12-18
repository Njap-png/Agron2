"""Document-level pretraining corpus manifest management."""

import copy
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


HASH_PATTERN = re.compile(r"^[a-f0-9]{64}$")

DOCUMENT_FIELDS = {
    "document_id", "source_id", "source_revision",
    "source_document_id", "source_url", "content_sha256",
    "content_bytes", "language", "subjects", "license",
    "token_count", "split", "processing", "deduplication", "review",
}


def _read_json(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"Invalid JSON file: {path}") from error


def load_source_registry(path):
    """Load and validate the source registry."""
    registry = _read_json(path)
    return _validate_registry(registry)


def create_manifest(created_at=None):
    """Create an empty draft pretraining manifest."""
    if created_at is None:
        created_at = datetime.now(timezone.utc).isoformat()
    if not isinstance(created_at, str):
        raise TypeError("created_at must be a string.")

    return {
        "format_version": 1,
        "manifest_name": "Agron2 Pretraining Corpus Manifest",
        "manifest_status": "draft",
        "created_at": created_at,
        "corpus_policy": {
            "document_level_license_review": True,
            "exclude_unapproved_documents": True,
            "deduplication_method": "sha256_exact",
            "split_unit": "document",
        },
        "summary": {
            "document_count": 0,
            "approved_count": 0,
            "pending_review_count": 0,
            "excluded_count": 0,
            "total_tokens": 0,
        },
        "documents": [],
    }


def _require_object(value, name, required_fields):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object.")
    missing = required_fields - value.keys()
    if missing:
        raise ValueError(f"{name} is missing fields: {sorted(missing)}")


def _require_string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


def _require_exact_fields(value, name, required_fields, optional_fields=()):
    _require_object(value, name, required_fields)
    allowed = required_fields | set(optional_fields)
    unexpected = value.keys() - allowed
    if unexpected:
        raise ValueError(
            f"{name} contains unexpected fields: {sorted(unexpected)}"
        )


def _validate_http_url(value, name, https_only=False):
    _require_string(value, name)
    parsed = urlparse(value)
    schemes = {"https"} if https_only else {"https", "http"}
    if (
        parsed.scheme not in schemes
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        expected = "HTTPS" if https_only else "HTTP or HTTPS"
        raise ValueError(f"{name} must be a valid {expected} URL.")


def _validate_registry(registry):
    if not isinstance(registry, dict):
        raise ValueError("Source registry must be a JSON object.")

    policy = registry.get("policy")
    policy_fields = {
        "commercial_use_assumption",
        "core_license_policy",
        "review_required_for",
        "default_decision",
        "document_level_review_required",
        "preserve_attribution",
        "preserve_source_provenance",
        "respect_opt_out_and_removal_requests",
    }
    _require_exact_fields(policy, "registry policy", policy_fields)

    _require_string(
        policy["commercial_use_assumption"],
        "registry policy commercial_use_assumption",
    )

    allowed_categories = {
        "public_domain",
        "CC0-1.0",
        "CC-BY-4.0",
        "clearly_permissive_license_with_verified_terms",
    }
    core_policy = policy["core_license_policy"]
    if (
        not isinstance(core_policy, list)
        or not core_policy
        or any(
            not isinstance(item, str) or item not in allowed_categories
            for item in core_policy
        )
        or len(core_policy) != len(set(core_policy))
    ):
        raise ValueError("Registry core_license_policy is invalid.")

    if (
        not isinstance(policy["review_required_for"], list)
        or any(
            not isinstance(item, str) or not item.strip()
            for item in policy["review_required_for"]
        )
    ):
        raise ValueError("Registry review_required_for must contain strings.")

    if policy["default_decision"] != "exclude_until_reviewed":
        raise ValueError("Registry default_decision must be exclude_until_reviewed.")

    for field in (
        "document_level_review_required",
        "preserve_attribution",
        "preserve_source_provenance",
        "respect_opt_out_and_removal_requests",
    ):
        if policy[field] is not True:
            raise ValueError(f"Registry policy requires {field}=true.")

    sources = registry.get("sources")
    if not isinstance(sources, list):
        raise ValueError("Source registry must contain a sources list.")

    seen = set()
    required = {
        "source_id", "approval_status", "license_review_status",
        "content_review_status", "access_review_status",
    }
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Every source entry must be an object.")
        missing = required - source.keys()
        if missing:
            raise ValueError(
                f"Source entry is missing fields: {sorted(missing)}"
            )

        source_id = source["source_id"]
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("Every source needs a non-empty source_id.")
        if source_id in seen:
            raise ValueError(f"Duplicate source ID: {source_id}")
        seen.add(source_id)

        if (
            not isinstance(source["approval_status"], str)
            or source["approval_status"] not in {
                "candidate", "approved", "rejected"
            }
        ):
            raise ValueError(f"Invalid approval_status for {source_id}.")

        for field in (
            "license_review_status",
            "content_review_status",
            "access_review_status",
        ):
            if (
                not isinstance(source[field], str)
                or source[field] not in {
                    "pending_review", "approved", "rejected"
                }
            ):
                raise ValueError(f"Invalid {field} for {source_id}.")

    return registry


def _validate_approved_license(license_data, policy):
    license_id = license_data["license_id"]

    public_domain_ids = {
        "public_domain", "Public Domain", "Public-Domain"
    }
    attribution_ids = {
        "CC-BY-4.0", "MIT", "Apache-2.0",
        "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD", "Zlib",
    }

    if license_id in public_domain_ids:
        category = "public_domain"
    elif license_id in {"CC0-1.0", "CC-BY-4.0"}:
        category = license_id
    elif license_id in attribution_ids:
        category = "clearly_permissive_license_with_verified_terms"
    else:
        raise ValueError(
            f"License {license_id!r} is not recognized for core inclusion."
        )

    if category not in policy["core_license_policy"]:
        raise ValueError(
            f"License {license_id!r} is not permitted by registry policy."
        )

    license_url = license_data["license_url"]
    _validate_http_url(
        license_url, "license.license_url", https_only=True
    )

    _require_string(
        license_data["rights_basis"], "license.rights_basis"
    )

    if license_id in attribution_ids:
        attribution = license_data["attribution_text"]
        _require_string(attribution, "license.attribution_text")


def _validate_document(document, source_records, registry_policy):
    _require_exact_fields(document, "Document", DOCUMENT_FIELDS)

    document_id = document["document_id"]
    _require_string(document_id, "document_id")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:-]{2,127}", document_id):
        raise ValueError(f"Invalid document_id: {document_id}")

    for field in [
        "source_id", "source_revision", "source_document_id", "language"
    ]:
        _require_string(document[field], field)

    source_record = source_records.get(document["source_id"])
    if source_record is None:
        raise ValueError(f"Unknown source_id: {document['source_id']}")

    if source_record.get("training_eligibility") in {
        "excluded",
        "excluded_evaluation_only",
    }:
        raise ValueError(
            f"Source {document['source_id']} is explicitly excluded from training."
        )

    _validate_http_url(document["source_url"], "source_url")

    content_hash = document["content_sha256"]
    if not isinstance(content_hash, str) or not HASH_PATTERN.fullmatch(content_hash):
        raise ValueError("content_sha256 must be a lowercase SHA-256 hash.")

    for field, minimum in [("content_bytes", 1), ("token_count", 0)]:
        value = document[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{field} must be an integer >= {minimum}.")

    subjects = document["subjects"]
    if (
        not isinstance(subjects, list)
        or not subjects
        or any(not isinstance(item, str) or not item.strip() for item in subjects)
        or len(subjects) != len(set(subjects))
    ):
        raise ValueError("subjects must contain unique non-empty strings.")

    license_data = document["license"]
    _require_exact_fields(
        license_data, "license",
        {"license_id", "license_url", "rights_basis",
         "attribution_text", "review_status"},
        {"review_notes"},
    )
    _require_string(license_data["license_id"], "license.license_id")
    _require_string(license_data["rights_basis"], "license.rights_basis")

    for field in ["license_url", "attribution_text"]:
        value = license_data[field]
        if value is not None and not isinstance(value, str):
            raise ValueError(f"license.{field} must be a string or null.")
    if license_data["license_url"] is not None:
        _validate_http_url(
            license_data["license_url"],
            "license.license_url",
            https_only=True,
        )

    if license_data["review_status"] not in {
        "pending_review", "approved", "rejected"
    }:
        raise ValueError("Invalid license review status.")

    processing = document["processing"]
    _require_exact_fields(
        processing, "processing",
        {"pipeline_version", "steps", "processed_sha256"},
    )
    _require_string(processing["pipeline_version"], "pipeline_version")
    if not isinstance(processing["steps"], list) or any(
        not isinstance(step, str) for step in processing["steps"]
    ):
        raise ValueError("processing.steps must be a list of strings.")

    processed_hash = processing["processed_sha256"]
    if processed_hash is not None and (
        not isinstance(processed_hash, str)
        or not HASH_PATTERN.fullmatch(processed_hash)
    ):
        raise ValueError("Invalid processed_sha256.")

    dedup = document["deduplication"]
    _require_exact_fields(dedup, "deduplication", {"method", "duplicate_of"})
    if dedup["method"] not in {
        "sha256_exact", "sha256_and_near_duplicate"
    }:
        raise ValueError("Invalid deduplication method.")
    if dedup["duplicate_of"] is not None and not isinstance(
        dedup["duplicate_of"], str
    ):
        raise ValueError("duplicate_of must be a string or null.")

    review = document["review"]
    _require_exact_fields(
        review, "review",
        {"content_status", "license_status", "safety_status", "overall_status"},
        {"review_notes"},
    )
    for field in ["content_status", "license_status", "safety_status"]:
        if review[field] not in {"pending_review", "approved", "rejected"}:
            raise ValueError(f"Invalid review status: {field}")

    if review["overall_status"] not in {
        "pending_review", "approved", "excluded"
    }:
        raise ValueError("Invalid overall review status.")

    if license_data["review_status"] != review["license_status"]:
        raise ValueError("License review statuses do not match.")

    if review["overall_status"] == "approved":
        if any(
            review[field] != "approved"
            for field in ["content_status", "license_status", "safety_status"]
        ):
            raise ValueError("An approved document must pass all three reviews.")

        source_approvals = {
            "approval_status": "approved",
            "license_review_status": "approved",
            "content_review_status": "approved",
            "access_review_status": "approved",
            "training_eligibility": "eligible",
        }
        for field, expected in source_approvals.items():
            if source_record.get(field) != expected:
                raise ValueError(
                    f"Source {document['source_id']} is not approved: "
                    f"{field} must be {expected!r}."
                )

        _validate_approved_license(license_data, registry_policy)

    if review["overall_status"] == "excluded":
        if not any(
            review[field] == "rejected"
            for field in ["content_status", "license_status", "safety_status"]
        ):
            raise ValueError("An excluded document needs a rejected review.")

    if document["split"] not in {
        "train", "validation", "test", "unassigned"
    }:
        raise ValueError("Invalid document split.")

    if review["overall_status"] != "approved" and document["split"] != "unassigned":
        raise ValueError("Documents not approved must remain unassigned.")


def validate_manifest(manifest, registry):
    """Validate documents, source approvals and summary counts."""
    if not isinstance(registry, dict):
        raise TypeError("registry must be a dictionary.")
    _validate_registry(registry)

    _require_exact_fields(
        manifest, "Manifest",
        {"format_version", "manifest_name", "manifest_status",
         "created_at", "corpus_policy", "summary", "documents"},
    )

    if (
        isinstance(manifest["format_version"], bool)
        or manifest["format_version"] != 1
    ):
        raise ValueError("Unsupported manifest format_version.")
    if manifest["manifest_name"] != "Agron2 Pretraining Corpus Manifest":
        raise ValueError("Unexpected manifest name.")
    if manifest["manifest_status"] not in {
        "draft", "under_review", "approved_for_training"
    }:
        raise ValueError("Invalid manifest status.")

    try:
        parsed_created_at = datetime.fromisoformat(
            manifest["created_at"].replace("Z", "+00:00")
        )
        if (
            parsed_created_at.tzinfo is None
            or parsed_created_at.utcoffset() is None
        ):
            raise ValueError("created_at must include a timezone.")
    except (TypeError, ValueError, AttributeError) as error:
        raise ValueError("created_at must be an ISO 8601 timestamp.") from error

    policy = manifest["corpus_policy"]
    _require_exact_fields(
        policy, "corpus_policy",
        {"document_level_license_review", "exclude_unapproved_documents",
         "deduplication_method", "split_unit"},
    )
    if policy["document_level_license_review"] is not True:
        raise ValueError("Document-level license review is mandatory.")
    if policy["exclude_unapproved_documents"] is not True:
        raise ValueError("Unapproved documents must be excluded.")
    if policy["deduplication_method"] not in {
        "sha256_exact", "sha256_and_near_duplicate"
    }:
        raise ValueError("Invalid corpus deduplication method.")
    if policy["split_unit"] != "document":
        raise ValueError("Data splits must be assigned by document.")

    sources = registry["sources"]
    source_records = {}
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Every registry source must be an object.")
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("Registry contains a source without a valid ID.")
        if source_id in source_records:
            raise ValueError(f"Duplicate registry source ID: {source_id}")
        source_records[source_id] = source

    documents = manifest["documents"]
    if not isinstance(documents, list):
        raise ValueError("documents must be a list.")

    document_ids = set()
    content_hashes = set()
    approved = pending = excluded = total_tokens = 0

    for document in documents:
        _validate_document(document, source_records, registry["policy"])

        document_id = document["document_id"]
        if document_id in document_ids:
            raise ValueError(f"Duplicate document ID: {document_id}")
        document_ids.add(document_id)

        content_hash = document["content_sha256"]
        if content_hash in content_hashes:
            raise ValueError(f"Duplicate content hash detected: {document_id}")
        content_hashes.add(content_hash)

        status = document["review"]["overall_status"]
        if status == "approved":
            approved += 1
        elif status == "pending_review":
            pending += 1
        else:
            excluded += 1
        total_tokens += document["token_count"]

    for document in documents:
        duplicate_of = document["deduplication"]["duplicate_of"]
        if duplicate_of is not None:
            if duplicate_of not in document_ids:
                raise ValueError(f"Unknown duplicate_of document: {duplicate_of}")
            if duplicate_of == document["document_id"]:
                raise ValueError("A document cannot be a duplicate of itself.")
            duplicate_document = next(
                item for item in documents
                if item["document_id"] == duplicate_of
            )
            if document["deduplication"]["method"] != "sha256_and_near_duplicate":
                raise ValueError(
                    "duplicate_of requires sha256_and_near_duplicate."
                )
            if duplicate_document["deduplication"]["duplicate_of"] is not None:
                raise ValueError(
                    "duplicate_of must reference a canonical document."
                )
            if (
                duplicate_document["content_sha256"]
                == document["content_sha256"]
            ):
                raise ValueError(
                    "Exact duplicate content must not be stored separately."
                )

    summary = manifest["summary"]
    _require_exact_fields(
        summary, "summary",
        {"document_count", "approved_count", "pending_review_count",
         "excluded_count", "total_tokens"},
    )
    expected = {
        "document_count": len(documents),
        "approved_count": approved,
        "pending_review_count": pending,
        "excluded_count": excluded,
        "total_tokens": total_tokens,
    }
    for field, value in summary.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise ValueError(
                f"summary.{field} must be a non-negative integer."
            )
    if summary != expected:
        raise ValueError(f"Manifest summary mismatch. Expected: {expected}")

    if manifest["manifest_status"] == "approved_for_training":
        if not documents:
            raise ValueError("An empty manifest cannot be training-approved.")
        if approved != len(documents):
            raise ValueError("Every document must be approved before training.")
        if any(doc["split"] == "unassigned" for doc in documents):
            raise ValueError("Every approved document must have an assigned split.")

    return True


def add_document(manifest, document, registry):
    """Return a validated copy of the manifest with one added document."""
    updated = copy.deepcopy(manifest)
    updated["documents"].append(copy.deepcopy(document))

    documents = updated["documents"]
    counts = {
        "document_count": len(documents),
        "approved_count": sum(
            doc["review"]["overall_status"] == "approved" for doc in documents
        ),
        "pending_review_count": sum(
            doc["review"]["overall_status"] == "pending_review"
            for doc in documents
        ),
        "excluded_count": sum(
            doc["review"]["overall_status"] == "excluded" for doc in documents
        ),
        "total_tokens": sum(doc["token_count"] for doc in documents),
    }
    updated["summary"] = counts
    validate_manifest(updated, registry)
    return updated


def save_manifest(manifest, path, registry, overwrite=False):
    """Validate and atomically save a UTF-8 JSON manifest."""
    validate_manifest(manifest, registry)
    path = Path(path)

    if path.exists() and path.is_dir():
        raise IsADirectoryError(f"Manifest path is a directory: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing manifest: {path}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(
                manifest,
                temporary_file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return path
