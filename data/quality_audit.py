"""Deterministic, read-only dataset quality audit helpers.

The audit reports record locations and finding categories only. It never emits
matched sensitive values, rewrites source records, or decides rights eligibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

try:
    from .validate_datasets import (
        MANIFEST_DIR, RAW_DIR, SUBJECTS, load_file_provenance, parse_records,
    )
except ImportError:  # pragma: no cover - direct script execution
    from validate_datasets import (
        MANIFEST_DIR, RAW_DIR, SUBJECTS, load_file_provenance, parse_records,
    )


DEFAULT_NEAR_DUPLICATE_THRESHOLD = 0.85
SHINGLE_SIZE = 3
EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[ .()-]*)?(?:\d[ .()-]*){9,12}\d(?!\w)"
)
AWS_ACCESS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
GITHUB_TOKEN_RE = re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")
PRIVATE_KEY_RE = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")


def normalize(text: str) -> str:
    """Normalize whitespace and case while preserving word order."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def _location(record: dict) -> dict:
    return {
        "file": record["file"],
        "record": record["record"],
        "source_id": record.get("source_id"),
        "source_document_id": record.get("source_document_id"),
    }


def detect_sensitive_categories(text: str) -> list[str]:
    """Return conservative pattern categories, never matched values."""
    patterns = (
        ("email_address", EMAIL_RE),
        ("us_ssn", SSN_RE),
        ("phone_number_candidate", PHONE_RE),
        ("aws_access_key_id", AWS_ACCESS_KEY_RE),
        ("github_token", GITHUB_TOKEN_RE),
        ("private_key_marker", PRIVATE_KEY_RE),
    )
    return [name for name, pattern in patterns if pattern.search(text)]


def _shingles(text: str) -> set[str]:
    words = re.findall(r"\w+", normalize(text), flags=re.UNICODE)
    if len(words) < SHINGLE_SIZE:
        return set()
    return {
        " ".join(words[index:index + SHINGLE_SIZE])
        for index in range(len(words) - SHINGLE_SIZE + 1)
    }


def audit_records(
    records: Iterable[dict],
    near_duplicate_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
) -> dict:
    """Audit records for exact/near duplicates and sensitive-data candidates."""
    if not 0.0 < near_duplicate_threshold <= 1.0:
        raise ValueError("near_duplicate_threshold must be in (0, 1].")

    materialized = list(records)
    exact_seen: dict[str, dict] = {}
    exact_duplicates = []
    sensitive_findings = []
    shingle_sets: list[set[str]] = []
    postings: dict[str, list[int]] = defaultdict(list)

    for index, record in enumerate(materialized):
        text = record["text"]
        normalized = normalize(text)
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        current_location = _location(record)

        if digest in exact_seen:
            exact_duplicates.append({
                **current_location,
                "duplicate_of": exact_seen[digest],
            })
        else:
            exact_seen[digest] = current_location

        categories = detect_sensitive_categories(text)
        if categories:
            sensitive_findings.append({
                **current_location,
                "categories": categories,
            })

        shingles = _shingles(text)
        shingle_sets.append(shingles)
        for shingle in shingles:
            postings[shingle].append(index)

    candidate_pairs: set[tuple[int, int]] = set()
    for indexes in postings.values():
        for left_position, left in enumerate(indexes):
            for right in indexes[left_position + 1:]:
                candidate_pairs.add((left, right))

    near_duplicates = []
    exact_pairs = {
        (next(
            i for i, item in enumerate(materialized)
            if _location(item) == duplicate["duplicate_of"]
        ), next(
            i for i, item in enumerate(materialized)
            if _location(item) == {
                "file": duplicate["file"],
                "record": duplicate["record"],
                "source_id": duplicate.get("source_id"),
                "source_document_id": duplicate.get("source_document_id"),
            }
        ))
        for duplicate in exact_duplicates
    }

    for left, right in sorted(candidate_pairs):
        if (left, right) in exact_pairs:
            continue
        left_shingles = shingle_sets[left]
        right_shingles = shingle_sets[right]
        union = left_shingles | right_shingles
        if not union:
            continue
        similarity = len(left_shingles & right_shingles) / len(union)
        if similarity >= near_duplicate_threshold:
            near_duplicates.append({
                **_location(materialized[right]),
                "near_duplicate_of": _location(materialized[left]),
                "jaccard_similarity": round(similarity, 6),
            })

    return {
        "parameters": {
            "near_duplicate_method": "word_3_shingle_jaccard",
            "near_duplicate_threshold": near_duplicate_threshold,
            "sensitive_detection": "regex_candidates_manual_review_required",
        },
        "summary": {
            "records_audited": len(materialized),
            "exact_duplicate_records": len(exact_duplicates),
            "near_duplicate_records": len(near_duplicates),
            "records_with_sensitive_data_candidates": len(sensitive_findings),
        },
        "exact_duplicates": exact_duplicates,
        "near_duplicates": near_duplicates,
        "sensitive_data_candidates": sensitive_findings,
        "limitations": [
            "Pattern matches are candidates, not proof of personal or secret data.",
            "Phone-number patterns can produce false positives and require human review.",
            "Near-duplicate detection uses word 3-shingle Jaccard similarity and can miss paraphrases, translations, and short records.",
            "No record is deleted, redacted, approved, or marked training-eligible by this audit.",
            "A clean automated report does not replace source-rights, privacy, safety, or factual-quality review.",
        ],
    }


def build_audit_report(
    raw_dir: Path = RAW_DIR,
    subjects: dict | None = None,
    near_duplicate_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
) -> dict:
    """Read configured raw files and create a deterministic audit report."""
    selected_subjects = SUBJECTS if subjects is None else subjects
    records = []
    input_files = []
    missing_files = []

    for subject, relative_paths in selected_subjects.items():
        for relative_path in relative_paths:
            path = Path(raw_dir) / relative_path
            if not path.is_file():
                missing_files.append(str(relative_path))
                continue
            provenance = load_file_provenance(path, Path(relative_path))
            parsed = parse_records(path.read_text(encoding="utf-8"))
            source_ids = provenance["source_document_ids"]
            if source_ids is not None and len(source_ids) != len(parsed):
                raise ValueError(
                    "source_document_ids count must match parsed record count "
                    f"for {relative_path}: {len(source_ids)} != {len(parsed)}"
                )
            input_files.append({
                "file": str(relative_path),
                "sha256": provenance["content_sha256"],
                "records": len(parsed),
            })
            for index, text in enumerate(parsed, start=1):
                records.append({
                    "subject": subject,
                    "file": str(relative_path),
                    "record": index,
                    "source_id": provenance["source_id"],
                    "source_document_id": (
                        source_ids[index - 1]
                        if source_ids is not None else None
                    ),
                    "text": text,
                })

    report = audit_records(records, near_duplicate_threshold)
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    report["input_files"] = input_files
    report["missing_files"] = missing_files
    report["summary"]["missing_files"] = len(missing_files)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a read-only exact/near-duplicate and sensitive-data audit."
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=RAW_DIR,
        help="Root directory containing configured raw dataset files.",
    )
    parser.add_argument(
        "--output", type=Path,
        default=MANIFEST_DIR / "quality_privacy_audit.json",
        help="Report path; source data is never modified.",
    )
    parser.add_argument(
        "--near-duplicate-threshold", type=float,
        default=DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    )
    args = parser.parse_args()

    report = build_audit_report(
        raw_dir=args.raw_dir,
        near_duplicate_threshold=args.near_duplicate_threshold,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2))
    print("Report:", args.output)


if __name__ == "__main__":
    main()
