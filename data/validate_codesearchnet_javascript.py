import json
from pathlib import Path
from collections import Counter
from importlib.metadata import version
import tree_sitter
import tree_sitter_javascript

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/staging/codesearchnet_quality_scoring_v2/javascript_quality_scored.jsonl"
OUTPUT_DIR = ROOT / "data/staging/codesearchnet_javascript_syntax_v1"
OUTPUT_FILE = OUTPUT_DIR / "javascript_syntax_results.jsonl"
MANIFEST_FILE = OUTPUT_DIR / "javascript_syntax_manifest.json"
REPORT_FILE = OUTPUT_DIR / "javascript_syntax_report.txt"

if not INPUT.is_file():
    raise FileNotFoundError(f"Input file not found: {INPUT}")

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output already exists; refusing to overwrite: {OUTPUT_DIR}"
    )

language = tree_sitter.Language(tree_sitter_javascript.language())
parser = tree_sitter.Parser(language)

counts = Counter()
total = 0
error_examples = []
score_file = INPUT.stat()

OUTPUT_DIR.mkdir(parents=True)

try:
    with INPUT.open("r", encoding="utf-8") as source, \
         OUTPUT_FILE.open("w", encoding="utf-8", newline="\n") as destination:

        for line_number, line in enumerate(source, 1):
            record = json.loads(line)
            code = record.get("code")

            result = {
                "document_id": record.get("document_id"),
                "code_sha256": record.get("code_sha256"),
                "syntax_status": None,
                "error_node_count": 0,
                "missing_node_count": 0,
                "diagnostics": []
            }

            if not isinstance(code, str) or not code.strip():
                result["syntax_status"] = "missing_code"
                counts["missing_code"] += 1
            else:
                try:
                    tree = parser.parse(code.encode("utf-8"))
                    stack = [tree.root_node]
                    diagnostics = []

                    while stack:
                        node = stack.pop()

                        if node.is_error:
                            result["error_node_count"] += 1
                        if node.is_missing:
                            result["missing_node_count"] += 1

                        if (node.is_error or node.is_missing) and len(diagnostics) < 5:
                            diagnostics.append({
                                "type": node.type,
                                "is_error": node.is_error,
                                "is_missing": node.is_missing,
                                "start_row": node.start_point.row + 1,
                                "start_column": node.start_point.column + 1,
                                "end_row": node.end_point.row + 1,
                                "end_column": node.end_point.column + 1
                            })

                        stack.extend(reversed(node.children))

                    result["diagnostics"] = diagnostics

                    if tree.root_node.has_error:
                        result["syntax_status"] = "syntax_error"
                        counts["syntax_error"] += 1

                        if len(error_examples) < 10:
                            error_examples.append({
                                "line": line_number,
                                "document_id": record.get("document_id"),
                                "diagnostics": diagnostics
                            })
                    else:
                        result["syntax_status"] = "valid"
                        counts["valid"] += 1

                except Exception as exc:
                    result["syntax_status"] = "parser_error"
                    result["diagnostics"] = [{
                        "type": type(exc).__name__,
                        "message": str(exc)[:500]
                    }]
                    counts["parser_error"] += 1

            destination.write(json.dumps(result, ensure_ascii=False) + "\n")
            total += 1

            if total % 10000 == 0:
                print(f"Processed {total:,} records...")

    manifest = {
        "name": "Agron2 CodeSearchNet JavaScript syntax validation v1",
        "input_file": str(INPUT.relative_to(ROOT)),
        "output_file": str(OUTPUT_FILE.relative_to(ROOT)),
        "total_records": total,
        "syntax_status": dict(counts),
        "parser": "Tree-sitter JavaScript",
        "tree_sitter_version": version("tree-sitter"),
        "javascript_grammar_version": version("tree-sitter-javascript"),
        "source_execution_performed": False,
        "original_candidates_modified": False,
        "quality_scored_records_modified": False,
        "training_approved": False,
        "legal_approval_granted": False,
        "manual_review_required": True,
        "error_examples": error_examples
    }

    MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    report = [
        "AGRON2 JAVASCRIPT SYNTAX VALIDATION V1",
        "=" * 45,
        f"Records processed: {total:,}",
        f"Valid: {counts['valid']:,}",
        f"Syntax errors: {counts['syntax_error']:,}",
        f"Missing code: {counts['missing_code']:,}",
        f"Parser errors: {counts['parser_error']:,}",
        "",
        f"Tree-sitter version: {version('tree-sitter')}",
        f"JavaScript grammar version: {version('tree-sitter-javascript')}",
        "JavaScript execution: NOT PERFORMED",
        "Training approval: FALSE",
        "Legal approval: FALSE",
        "Original candidate files modified: FALSE",
        "Quality-scored files modified: FALSE",
        "",
        f"Results: {OUTPUT_FILE}",
        f"Manifest: {MANIFEST_FILE}"
    ]

    REPORT_FILE.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\n".join(report))
    print("\nVALIDATION GENERATION: COMPLETE")

except Exception:
    print("\nValidation stopped because of an error.")
    print("Any partial output remains isolated in the new staging directory.")
    raise
