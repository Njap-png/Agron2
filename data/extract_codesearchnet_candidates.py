from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
AUDITS = ROOT / "data" / "audits"
INVENTORY_PATH = AUDITS / "nan_do_codesearchnet_repository_inventory.json"
SOURCE_DIR = AUDITS / "nan_do_codesearchnet"
OUTPUT_DIR = ROOT / "data" / "staging" / "codesearchnet_mit_apache"

CLASSIFICATION_FILES = [
    "nan_do_codesearchnet_top20_unified_license_audit.json",
    "nan_do_codesearchnet_21_50_license_classification.json",
    "nan_do_codesearchnet_51_100_license_classification.json",
    "nan_do_codesearchnet_101_200_license_classification.json",
    "nan_do_codesearchnet_201_700_license_classification.json",
    "nan_do_codesearchnet_701_1200_license_classification.json",
]

ALLOWED_LICENSES = {"MIT", "Apache-2.0"}

GENERATED_PATH = re.compile(
    r"(^|/)(build|dist|vendor|generated|node_modules|third_party)(/|$)",
    re.IGNORECASE,
)

COLUMNS = [
    "repo", "path", "func_name", "original_string", "language",
    "code", "docstring", "sha", "url", "summary",
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def records_from_report(data: dict) -> list:
    return data.get("results") or data.get("retrieval_results") or []


def valid_https_url(value) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    parsed = urlparse(value.strip())
    return parsed.scheme == "https" and bool(parsed.netloc)


def load_audit_data():
    classifications = {}
    evidence = {}

    for filename in CLASSIFICATION_FILES:
        path = AUDITS / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing classification report: {path}")

        data = read_json(path)

        if data.get("training_approval_granted") is True:
            raise RuntimeError(
                f"Unexpected training approval flag in {filename}"
            )

        for item in records_from_report(data):
            language = (
                item.get("dataset") or item.get("language") or ""
            ).lower()
            repo = item.get("repository")

            if language not in {"python", "javascript"} or not repo:
                continue

            key = (language, repo)
            if key in classifications:
                raise RuntimeError(f"Duplicate classification: {key}")

            classifications[key] = item

    evidence_files = sorted(
        list(AUDITS.glob("nan_do_codesearchnet_*_license_evidence.json"))
        + list(AUDITS.glob("nan_do_codesearchnet_*_license_recovery.json"))
    )

    for path in evidence_files:
        data = read_json(path)

        if data.get("training_approval_granted") is True:
            raise RuntimeError(
                f"Unexpected training approval flag in {path.name}"
            )

        for item in records_from_report(data):
            language = (
                item.get("dataset") or item.get("language") or ""
            ).lower()
            repo = item.get("repository")

            if language not in {"python", "javascript"} or not repo:
                continue

            nested = item.get("license_evidence")
            nested = nested if isinstance(nested, dict) else {}

            text = (
                nested.get("license_text")
                or nested.get("text")
                or item.get("license_text")
                or ""
            )

            if item.get("license_text_truncated") is True:
                text = ""

            urls = [
                nested.get("license_html_url"),
                nested.get("url"),
                nested.get("license_url"),
                item.get("license_html_url"),
                item.get("url"),
                item.get("license_url"),
            ]

            key = (language, repo)
            evidence.setdefault(key, []).append({
                "text": text if isinstance(text, str) else "",
                "urls": [u for u in urls if valid_https_url(u)],
                "report": path.name,
                "status": item.get("status"),
            })

    return classifications, evidence


def build_license_records(classifications, evidence, inventory):
    licenses = {}
    candidate_keys = set()

    for key, item in classifications.items():
        if item.get("license_category") not in ALLOWED_LICENSES:
            continue

        language, repo = key
        inventory_repos = {
            row["repository"]
            for row in inventory["datasets"][language]["repositories"]
        }

        if repo not in inventory_repos:
            continue

        evidence_items = evidence.get(key, [])

        texts = [
            item.get("license_text") or ""
        ] + [entry["text"] for entry in evidence_items]

        texts = [
            text for text in texts
            if isinstance(text, str) and text.strip()
        ]
        license_text = max(texts, key=len) if texts else ""

        urls = [
            item.get("license_url"),
            item.get("recovery_url"),
        ]

        for entry in evidence_items:
            urls.extend(entry["urls"])

        license_url = next(
            (url.strip() for url in urls if valid_https_url(url)),
            None,
        )

        if not license_text or not license_url:
            continue

        key_id = f"{language}:{repo}"
        licenses[key] = {
            "license_evidence_id": key_id,
            "language": language,
            "repository": repo,
            "license_category": item["license_category"],
            "license_text": license_text,
            "license_text_sha256": sha256_text(license_text),
            "license_source_url": license_url,
            "classification_review_status": item.get("review_status"),
            "classification_method": item.get("license_identification"),
            "rank_in_language": (
                item.get("rank_in_language") or item.get("rank")
            ),
            "review_status": "pending_review",
            "training_approved": False,
            "evidence_reports": sorted({
                entry["report"] for entry in evidence_items
            }),
        }
        candidate_keys.add(key)

    return licenses, candidate_keys


def verify_source_shards(inventory):
    verified = {}

    for language in ("python", "javascript"):
        metadata = inventory["datasets"][language]
        directory = SOURCE_DIR / language / "data"

        if not directory.is_dir():
            raise FileNotFoundError(f"Missing Parquet directory: {directory}")

        total_rows = 0
        shard_results = []

        for shard in metadata["verified_parquet_files"]:
            path = directory / shard["filename"]

            if not path.is_file():
                raise FileNotFoundError(f"Missing shard: {path}")

            actual_size = path.stat().st_size
            if actual_size != shard["size_bytes"]:
                raise RuntimeError(f"Shard size mismatch: {path.name}")

            actual_hash = sha256_file(path)
            if actual_hash != shard["sha256"]:
                raise RuntimeError(f"Shard SHA-256 mismatch: {path.name}")

            parquet = pq.ParquetFile(path)
            actual_rows = parquet.metadata.num_rows

            if actual_rows != shard["records"]:
                raise RuntimeError(f"Shard row-count mismatch: {path.name}")

            total_rows += actual_rows
            shard_results.append({
                "filename": shard["filename"],
                "size_bytes": actual_size,
                "sha256": actual_hash,
                "records": actual_rows,
            })

        if total_rows != metadata["records_read"]:
            raise RuntimeError(
                f"{language} total row count does not match inventory"
            )

        verified[language] = {
            "dataset": metadata["repository"],
            "revision": metadata["revision"],
            "records": total_rows,
            "verified_shards": shard_results,
        }

    return verified


def extract_language(language, candidate_keys, licenses, inventory, temp_dir):
    metadata = inventory["datasets"][language]
    candidate_repos = {
        repo for lang, repo in candidate_keys if lang == language
    }

    output_path = temp_dir / f"{language}_candidates.jsonl"
    seen_code = set()
    stats = Counter()
    repo_counts = Counter()
    path_flags = Counter()
    duplicate_count = 0
    written = 0

    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        parquet_dir = SOURCE_DIR / language / "data"

        for shard in metadata["verified_parquet_files"]:
            path = parquet_dir / shard["filename"]
            parquet = pq.ParquetFile(path)

            for batch in parquet.iter_batches(
                columns=COLUMNS,
                batch_size=2048,
            ):
                for row in batch.to_pylist():
                    repo = row.get("repo")

                    if repo not in candidate_repos:
                        continue

                    stats["matched_source_rows"] += 1

                    code = row.get("code") or ""
                    docstring = row.get("docstring") or ""
                    summary = row.get("summary") or ""
                    source_url = row.get("url") or ""
                    source_path = (row.get("path") or "").replace("\\", "/")

                    if not code.strip() or not docstring.strip() or not summary.strip():
                        stats["incomplete_records_skipped"] += 1
                        continue

                    if not valid_https_url(source_url):
                        stats["records_without_source_url_skipped"] += 1
                        continue

                    code_hash = sha256_text(code)
                    dedup_key = (repo, code_hash)

                    if dedup_key in seen_code:
                        duplicate_count += 1
                        stats["exact_duplicates_skipped"] += 1
                        continue

                    seen_code.add(dedup_key)

                    path_flag = bool(GENERATED_PATH.search(source_path))
                    if path_flag:
                        path_flags["generated_or_vendor"] += 1

                    source_commit = row.get("sha") or ""
                    if not source_commit:
                        stats["records_without_commit_sha"] += 1

                    document_identity = "\n".join([
                        language, repo, source_path,
                        source_commit, code_hash,
                    ])

                    document = {
                        "document_id": sha256_text(document_identity),
                        "source_dataset": metadata["repository"],
                        "source_revision": metadata["revision"],
                        "source_shard": shard["filename"],
                        "language": language,
                        "repository": repo,
                        "path": source_path,
                        "function_name": row.get("func_name") or "",
                        "code": code,
                        "docstring": docstring,
                        "summary": summary,
                        "source_commit_sha": source_commit,
                        "source_url": source_url,
                        "code_sha256": code_hash,
                        "license_evidence_id": f"{language}:{repo}",
                        "license_category": licenses[(language, repo)]["license_category"],
                        "classification_review_status": licenses[(language, repo)]["classification_review_status"],
                        "path_review_required": path_flag,
                        "review_status": "pending_review",
                        "training_approved": False,
                    }

                    output.write(
                        json.dumps(document, ensure_ascii=False) + "\n"
                    )
                    written += 1
                    repo_counts[repo] += 1
                    stats["records_written"] += 1

    return {
        "records_written": written,
        "repositories_with_records": len(repo_counts),
        "repositories_without_usable_records": sorted(
            candidate_repos - set(repo_counts)
        ),
        "exact_duplicates_skipped": duplicate_count,
        "path_review_flags": dict(path_flags),
        "record_statistics": dict(stats),
        "output_file": output_path.name,
    }


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT_DIR}"
        )

    inventory = read_json(INVENTORY_PATH)

    if inventory.get("training_approval_granted") is not False:
        raise RuntimeError("Inventory training approval must remain False")

    if inventory.get("read_only_analysis") is not True:
        raise RuntimeError("Inventory is not marked read-only")

    classifications, evidence = load_audit_data()
    licenses, candidate_keys = build_license_records(
        classifications, evidence, inventory
    )

    print("Candidate repositories with complete license evidence:")
    for language in ("python", "javascript"):
        count = sum(1 for lang, _ in candidate_keys if lang == language)
        print(f"  {language}: {count}")

    if not candidate_keys:
        raise RuntimeError("No eligible repositories found")

    print("\nVerifying all source Parquet shards...")
    verified_sources = verify_source_shards(inventory)
    print("All six source shards passed size, hash, and row-count checks.")

    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(
        prefix=".codesearchnet_mit_apache_",
        dir=OUTPUT_DIR.parent,
    ))

    try:
        print("\nExtracting candidate examples...")
        language_results = {}

        for language in ("python", "javascript"):
            language_results[language] = extract_language(
                language,
                candidate_keys,
                licenses,
                inventory,
                temporary,
            )
            print(
                f"  {language}: "
                f"{language_results[language]['records_written']:,} records"
            )

        license_list = [
            licenses[key] for key in sorted(licenses)
            if key in candidate_keys
        ]

        (temporary / "repository_license_evidence.json").write_text(
            json.dumps({
                "description": (
                    "Repository-level license evidence. "
                    "Classifications are preliminary and require review."
                ),
                "training_approved": False,
                "repositories": license_list,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        manifest = {
            "collection": "Agron2 CodeSearchNet MIT and Apache candidate staging",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "training_approval_granted": False,
            "training_performed": False,
            "legal_approval_granted": False,
            "source_inventory": str(INVENTORY_PATH.relative_to(ROOT)),
            "source_integrity_verified": True,
            "source_datasets": verified_sources,
            "license_policy": {
                "included_categories": sorted(ALLOWED_LICENSES),
                "excluded_categories": "All other categories, including MIT-LIKE",
                "all_documents_pending_review": True,
                "repository_scope_review_required": True,
                "attribution_and_provenance_preserved": True,
            },
            "deduplication": {
                "method": "Exact SHA-256 of code within each repository and language",
                "cross_repository_deduplication": False,
            },
            "path_handling": {
                "generated_vendor_paths_excluded": False,
                "generated_vendor_paths_flagged_for_review": True,
            },
            "language_results": language_results,
            "repository_count": len(candidate_keys),
            "example_count": sum(
                result["records_written"]
                for result in language_results.values()
            ),
        }

        (temporary / "extraction_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        report = {
            "training_approval_granted": False,
            "legal_approval_granted": False,
            "repository_count": len(candidate_keys),
            "example_count": manifest["example_count"],
            "language_results": language_results,
        }

        (temporary / "extraction_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if OUTPUT_DIR.exists():
            raise FileExistsError(
                f"Output appeared during extraction: {OUTPUT_DIR}"
            )

        os.replace(temporary, OUTPUT_DIR)

    except Exception:
        if temporary.exists():
            import shutil
            shutil.rmtree(temporary, ignore_errors=True)
        raise

    print("\nExtraction completed.")
    print("Output:", OUTPUT_DIR)
    print("Repositories:", len(candidate_keys))
    print("Examples:", manifest["example_count"])
    print("Training approved: False")
    print("Existing datasets and manifests were not modified.")


if __name__ == "__main__":
    main()
