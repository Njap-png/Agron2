import ast
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path.cwd()
SOURCE = ROOT / "data/staging/codesearchnet_mit_apache"
QUEUE = ROOT / "data/staging/codesearchnet_dataset_intelligence_v3/prioritized_review_queue_v3.jsonl"
REVIEW = ROOT / "data/staging/codesearchnet_full_review"
ELIGIBLE = ROOT / "data/processed/codesearchnet_eligible"

def sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def read_json(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)

def records(path):
    with path.open("r", encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield number, json.loads(line)
                except Exception as exc:
                    raise RuntimeError(f"Invalid JSON at {path}:{number}: {exc}") from exc

def write_record(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

def license_text_valid(category, text):
    normalized = " ".join(text.lower().split())
    if category == "MIT":
        return "permission is hereby granted" in normalized and "without warranty" in normalized
    if category == "Apache-2.0":
        return "apache license" in normalized and "version 2.0" in normalized
    return False

def document_identity(row):
    identity = "\n".join([
        row.get("language", ""),
        row.get("repository", ""),
        row.get("path", ""),
        row.get("source_commit_sha", ""),
        row.get("code_sha256", ""),
    ])
    return sha256(identity)

def parse_python(code):
    try:
        ast.parse(code, type_comments=True)
        return True, None
    except (SyntaxError, ValueError, TypeError) as exc:
        return False, f"python_syntax_error:{type(exc).__name__}"

def parse_javascript(parser, code):
    try:
        tree = parser.parse(code.encode("utf-8"))
        if tree.root_node.has_error:
            return False, "javascript_syntax_error"
        return True, None
    except Exception as exc:
        return False, f"javascript_parser_error:{type(exc).__name__}"

def classify(row, queued, evidence, js_parser):
    reasons = []
    language = row.get("language")
    code = row.get("code")

    if not isinstance(code, str) or not code.strip():
        reasons.append("missing_or_empty_code")
        code = code if isinstance(code, str) else ""

    actual_hash = sha256(code)
    if actual_hash != row.get("code_sha256"):
        reasons.append("code_hash_mismatch")

    if document_identity(row) != row.get("document_id"):
        reasons.append("document_id_mismatch")

    if queued is None:
        reasons.append("missing_v3_queue_record")
    else:
        for field in ("language", "repository", "path", "code_sha256", "license_category"):
            if queued.get(field) != row.get(field):
                reasons.append(f"v3_join_mismatch:{field}")

    evidence_id = row.get("license_evidence_id")
    ev = evidence.get(evidence_id)
    if ev is None:
        reasons.append("missing_license_evidence")
    else:
        for field in ("language", "repository", "license_category"):
            if ev.get(field) != row.get(field):
                reasons.append(f"license_evidence_mismatch:{field}")

        category = row.get("license_category")
        text = ev.get("license_text") or ""
        if category not in ("MIT", "Apache-2.0"):
            reasons.append("unsupported_license_category")
        if not text.strip():
            reasons.append("empty_license_text")
        elif sha256(text) != ev.get("license_text_sha256"):
            reasons.append("license_text_hash_mismatch")
        elif not license_text_valid(category, text):
            reasons.append("license_text_signature_not_verified")

        license_url = urlparse(ev.get("license_source_url") or "")
        if license_url.scheme != "https" or not license_url.netloc:
            reasons.append("invalid_license_source_url")

    for field in ("source_commit_sha", "source_revision", "source_dataset", "source_shard"):
        if not row.get(field):
            reasons.append(f"missing_{field}")

    source_url = row.get("source_url") or ""
    parsed_url = urlparse(source_url)
    if parsed_url.scheme != "https" or not parsed_url.netloc:
        reasons.append("invalid_source_url")
    if row.get("source_commit_sha") and row["source_commit_sha"] not in source_url:
        reasons.append("source_commit_not_pinned_in_url")

    flags = set(queued.get("priority_flags", [])) if queued else set()
    artifact_signals = set(queued.get("artifact_review_signals_v3", [])) if queued else set()

    if "generated_notice_detected" in flags or "generated_notice_detected" in artifact_signals:
        reasons.append("generated_code_indicator")
    if "bundle_marker_detected" in flags or "bundle_marker_detected" in artifact_signals:
        reasons.append("bundle_indicator")

    if queued and queued.get("quality_band") == "low":
        reasons.append("low_quality_band")
    elif queued and queued.get("quality_band") not in ("high", "medium"):
        reasons.append("unknown_quality_band")

    if language == "python":
        syntax_ok, syntax_reason = parse_python(code)
    elif language == "javascript":
        syntax_ok, syntax_reason = parse_javascript(js_parser, code)
    else:
        syntax_ok, syntax_reason = False, "unsupported_language"

    if not syntax_ok:
        reasons.append(syntax_reason or "syntax_check_failed")

    return {
        "document_id": row.get("document_id"),
        "language": language,
        "eligible": not reasons,
        "reasons": sorted(set(reasons)),
        "syntax_valid": syntax_ok,
        "code_hash_valid": actual_hash == row.get("code_sha256"),
        "license_evidence_present": ev is not None,
        "automated_license_evidence_pass": (
            ev is not None and not any(
                reason.startswith("license_") or reason in (
                    "unsupported_license_category",
                    "empty_license_text",
                    "license_text_hash_mismatch",
                    "license_text_signature_not_verified",
                )
                for reason in reasons
            )
        ),
        "legal_approval_granted": False,
        "training_approved": False,
    }

class PipelineTests(unittest.TestCase):
    def test_sha256(self):
        self.assertEqual(sha256("abc"),
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_python_parser(self):
        self.assertTrue(parse_python("def f():\n    return 1\n")[0])
        self.assertFalse(parse_python("def f(:\n")[0])

    def test_license_signature(self):
        self.assertTrue(license_text_valid(
            "MIT", "MIT License. Permission is hereby granted. THE SOFTWARE IS PROVIDED WITHOUT WARRANTY."
        ))
        self.assertFalse(license_text_valid("GPL", "some text"))

    def test_document_identity_stable(self):
        row = {
            "language": "python", "repository": "owner/repo",
            "path": "a.py", "source_commit_sha": "abc",
            "code_sha256": "123"
        }
        self.assertEqual(document_identity(row), document_identity(row))

def main():
    print("=" * 78)
    print("AGRON2 CODESEARCHNET — AUTOMATED FULL PIPELINE")
    print("=" * 78)

    for path in (SOURCE / "python_candidates.jsonl",
                 SOURCE / "javascript_candidates.jsonl",
                 SOURCE / "repository_license_evidence.json", QUEUE):
        if not path.is_file():
            raise RuntimeError(f"Missing required source: {path}")

    if REVIEW.exists() or ELIGIBLE.exists():
        raise RuntimeError("Output directory conflict. Nothing will be overwritten.")

    print("\nPHASE 1 — INTERNAL TESTS")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PipelineTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Internal tests failed. Dataset processing stopped.")

    print("\nPHASE 2 — PARSER INITIALIZATION")
    from tree_sitter import Language, Parser
    import tree_sitter_javascript
    js_language = Language(tree_sitter_javascript.language())
    js_parser = Parser(js_language)
    if js_parser.parse(b"function sample() { return 1; }").root_node.has_error:
        raise RuntimeError("JavaScript parser smoke test failed.")

    print("\nPHASE 3 — LOAD LICENSE EVIDENCE AND QUEUE")
    evidence_data = read_json(SOURCE / "repository_license_evidence.json")
    evidence = {}
    for item in evidence_data.get("repositories", []):
        key = item.get("license_evidence_id")
        if not key or key in evidence:
            raise RuntimeError("Missing or duplicate license evidence ID.")
        evidence[key] = item

    queue = {}
    for _, item in records(QUEUE):
        key = item.get("document_id")
        if not key or key in queue:
            raise RuntimeError("Missing or duplicate V3 document ID.")
        queue[key] = item

    if len(queue) != 188289:
        raise RuntimeError(f"Unexpected V3 queue count: {len(queue)}")

    print("Unique license evidence records:", len(evidence))
    print("Unique V3 queue records:", len(queue))

    print("\nPHASE 4 — PREPARE ISOLATED OUTPUTS")
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    ELIGIBLE.parent.mkdir(parents=True, exist_ok=True)
    review_tmp = Path(tempfile.mkdtemp(prefix="codesearchnet_review_", dir=REVIEW.parent))
    eligible_tmp = Path(tempfile.mkdtemp(prefix="codesearchnet_eligible_", dir=ELIGIBLE.parent))

    counts = Counter()
    reason_counts = Counter()
    language_counts = Counter()
    score_bands = Counter()
    seen_ids = set()
    seen_hashes = set()
    output_handles = {}

    try:
        for subdir in ("classifications", "eligible", "excluded", "reports"):
            (review_tmp / subdir).mkdir(parents=True, exist_ok=True)
        (eligible_tmp / "python").mkdir()
        (eligible_tmp / "javascript").mkdir()
        (eligible_tmp / "manifests").mkdir()

        for language in ("python", "javascript"):
            output_handles[("all", language)] = (
                review_tmp / "classifications" / f"{language}.jsonl"
            ).open("w", encoding="utf-8", newline="\n")
            output_handles[("eligible", language)] = (
                review_tmp / "eligible" / f"{language}.jsonl"
            ).open("w", encoding="utf-8", newline="\n")
            output_handles[("excluded", language)] = (
                review_tmp / "excluded" / f"{language}.jsonl"
            ).open("w", encoding="utf-8", newline="\n")
            output_handles[("export", language)] = (
                eligible_tmp / language / "training_candidates.jsonl"
            ).open("w", encoding="utf-8", newline="\n")

        source_files = (
            ("python", SOURCE / "python_candidates.jsonl"),
            ("javascript", SOURCE / "javascript_candidates.jsonl"),
        )

        for language, source_file in source_files:
            print(f"\nProcessing {language} candidates...")
            for line_number, row in records(source_file):
                counts["total"] += 1
                language_counts[language] += 1
                document_id = row.get("document_id")

                if document_id in seen_ids:
                    raise RuntimeError(f"Duplicate candidate document ID: {document_id}")
                seen_ids.add(document_id)

                queued = queue.get(document_id)
                classification = classify(row, queued, evidence, js_parser)
                result_row = dict(row)
                result_row["automatic_classification"] = classification
                result_row["training_approved"] = False
                result_row["legal_approval_granted"] = False

                write_record(output_handles[("all", language)], result_row)
                counts["classified"] += 1

                for reason in classification["reasons"]:
                    reason_counts[reason] += 1

                if queued:
                    score_bands[str(queued.get("quality_band"))] += 1

                if classification["eligible"]:
                    write_record(output_handles[("eligible", language)], result_row)
                    export_row = dict(row)
                    export_row["eligible_for_training_dataset"] = True
                    export_row["training_approved"] = False
                    export_row["legal_approval_granted"] = False
                    write_record(output_handles[("export", language)], export_row)
                    counts["eligible"] += 1
                    if (language, row.get("code_sha256")) in seen_hashes:
                        raise RuntimeError("Duplicate eligible language/code hash.")
                    seen_hashes.add((language, row.get("code_sha256")))
                else:
                    write_record(output_handles[("excluded", language)], result_row)
                    counts["excluded"] += 1

                if counts["total"] % 10000 == 0:
                    print(f"  Processed {counts['total']:,} records...")

        for handle in output_handles.values():
            handle.close()

        print("\nPHASE 5 — INDEPENDENT OUTPUT VALIDATION")
        if counts["total"] != 188289 or counts["classified"] != 188289:
            raise RuntimeError("Candidate count does not match expected total.")
        if len(seen_ids) != 188289:
            raise RuntimeError("Candidate ID uniqueness validation failed.")
        if len(queue) != len(seen_ids):
            raise RuntimeError("Queue and candidate counts differ.")

        for language in ("python", "javascript"):
            export_file = eligible_tmp / language / "training_candidates.jsonl"
            export_count = sum(1 for _ in records(export_file))
            if export_count != sum(
                1 for _, r in records(review_tmp / "eligible" / f"{language}.jsonl")
            ):
                raise RuntimeError(f"Export count mismatch for {language}.")
            counts[f"{language}_export_readback"] = export_count

        if counts["eligible"] + counts["excluded"] != counts["total"]:
            raise RuntimeError("Eligible/excluded totals do not reconcile.")

        report = {
            "pipeline": "Agron2 CodeSearchNet automated classification",
            "source": "CodeSearchNet MIT/Apache candidate extraction + V3 queue",
            "total_candidates": counts["total"],
            "classified": counts["classified"],
            "eligible_candidates": counts["eligible"],
            "excluded_candidates": counts["excluded"],
            "language_counts": dict(language_counts),
            "quality_band_counts": dict(score_bands),
            "exclusion_reason_counts": dict(reason_counts),
            "all_candidates_preserved": True,
            "source_candidate_files_modified": False,
            "v3_queue_modified": False,
            "candidate_code_executed": False,
            "human_review_required": True,
            "legal_approval_granted": False,
            "training_approved": False,
            "training_performed": False,
            "license_note": (
                "Automated license-text and provenance evidence checks are not "
                "legal clearance or verification of historical source-revision scope."
            ),
        }

        with (review_tmp / "reports" / "pipeline_report.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        manifest = {
            "dataset": "CodeSearchNet automatically eligible candidates",
            "counts": {
                "total": counts["total"],
                "eligible": counts["eligible"],
                "excluded": counts["excluded"],
                "python_eligible": counts["python_export_readback"],
                "javascript_eligible": counts["javascript_export_readback"],
            },
            "training_approved": False,
            "legal_approval_granted": False,
            "training_performed": False,
            "source_data_modified": False,
            "code_executed": False,
            "eligibility_is_not_legal_clearance": True,
        }
        with (eligible_tmp / "manifests" / "manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        with (review_tmp / "reports" / "exclusion_reason_counts.json").open("w", encoding="utf-8") as f:
            json.dump(dict(reason_counts), f, indent=2)

        # Verify every export record still has both approval flags false.
        for language in ("python", "javascript"):
            for _, row in records(eligible_tmp / language / "training_candidates.jsonl"):
                if row.get("training_approved") is not False:
                    raise RuntimeError("Training approval safeguard failed.")
                if row.get("legal_approval_granted") is not False:
                    raise RuntimeError("Legal approval safeguard failed.")

        print("\nPHASE 6 — FINALIZE OUTPUT DIRECTORIES")
        if REVIEW.exists() or ELIGIBLE.exists():
            raise RuntimeError("Output path appeared during build; refusing to overwrite.")
        review_tmp.rename(REVIEW)
        eligible_tmp.rename(ELIGIBLE)

    except Exception:
        for handle in output_handles.values():
            if not handle.closed:
                handle.close()
        print("\nBUILD FAILED. Temporary output has been retained for diagnosis:")
        print("Review temporary:", review_tmp)
        print("Eligible temporary:", eligible_tmp)
        raise

    print("\n" + "=" * 78)
    print("PIPELINE COMPLETED AND VALIDATED")
    print("=" * 78)
    print("Total candidates:", counts["total"])
    print("Eligible candidates:", counts["eligible"])
    print("Excluded candidates:", counts["excluded"])
    print("Python eligible:", counts["python_export_readback"])
    print("JavaScript eligible:", counts["javascript_export_readback"])
    print("Exclusion reasons:")
    for reason, count in reason_counts.most_common():
        print(f"  {reason}: {count}")
    print("\nReview reports:", REVIEW)
    print("Eligible exports:", ELIGIBLE)
    print("Legal approval: FALSE")
    print("Training approval: FALSE")
    print("Training performed: FALSE")
    print("Candidate code executed: FALSE")

if __name__ == "__main__":
    main()
