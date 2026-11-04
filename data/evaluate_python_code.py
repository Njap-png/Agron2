import ast
import json
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

INPUT_PATH = MANIFEST_DIR / "evaluation_review_queue.json"
OUTPUT_PATH = MANIFEST_DIR / "python_code_report.json"

RISKY_CALLS = {
    "eval": "Dynamic code execution",
    "exec": "Dynamic code execution",
    "compile": "Dynamic code compilation",
    "os.system": "Operating system command execution",
    "pickle.load": "Unsafe if the pickle file is untrusted",
    "pickle.loads": "Unsafe if the pickle data is untrusted",
    "subprocess.run": "External process execution",
    "subprocess.Popen": "External process execution",
}

DEPRECATED_CALLS = {
    "draw.textsize": "Consider Pillow textbbox() instead."
}




def extract_code_sections(record):
    """Extract complete Python functions from either record section."""

    sections = re.split(r"(?m)^Assistant:", record, maxsplit=1)

    if len(sections) != 2:
        return []

    snippets = []

    for section_name, section in [
        ("question", sections[0]),
        ("answer", sections[1]),
    ]:
        fenced = re.findall(
            r"```(?:python)?\s*(.*?)```",
            section,
            flags=re.DOTALL | re.IGNORECASE,
        )

        if fenced:
            for snippet in fenced:
                cleaned = textwrap.dedent(snippet).strip()
                if cleaned:
                    snippets.append((section_name, cleaned))
            continue

        lines = section.splitlines()
        start_index = None

        for index, line in enumerate(lines):
            stripped = line.lstrip()

            if stripped.startswith(("def ", "async def ", "class ")):
                start_index = index
                break

        if start_index is not None:
            snippet = textwrap.dedent(
                "\n".join(lines[start_index:])
            ).strip()

            if snippet:
                snippets.append((section_name, snippet))

    return snippets


def dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id

    if isinstance(node, ast.Attribute):
        parent = dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr

    return ""


class CodeInspector(ast.NodeVisitor):
    def __init__(self):
        self.functions = []
        self.classes = []
        self.imports = []
        self.risks = []
        self.deprecated = []

    def visit_FunctionDef(self, node):
        self.functions.append(node.name)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node):
        self.functions.append(node.name)
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self.classes.append(node.name)
        self.generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            self.imports.append(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.module:
            self.imports.append(node.module)
        self.generic_visit(node)

    def visit_Call(self, node):
        name = dotted_name(node.func)

        if name in RISKY_CALLS:
            self.risks.append({
                "operation": name,
                "description": RISKY_CALLS[name],
                "line": node.lineno,
            })

        if name in DEPRECATED_CALLS:
            self.deprecated.append({
                "operation": name,
                "description": DEPRECATED_CALLS[name],
                "line": node.lineno,
            })

        self.generic_visit(node)


def inspect_snippet(section, snippet):
    result = {
        "section": section,
        "syntax": "not_checked",
        "functions": [],
        "classes": [],
        "imports": [],
        "risks": [],
        "deprecated": [],
        "issues": [],
    }

    try:
        tree = ast.parse(snippet)
        result["syntax"] = "valid"
    except SyntaxError as error:
        result["syntax"] = "invalid"
        result["issues"].append(
            f"Syntax error at line {error.lineno}: {error.msg}"
        )
        return result

    inspector = CodeInspector()
    inspector.visit(tree)

    result["functions"] = inspector.functions
    result["classes"] = inspector.classes
    result["imports"] = sorted(set(inspector.imports))
    result["risks"] = inspector.risks
    result["deprecated"] = inspector.deprecated

    if not inspector.functions and not inspector.classes:
        result["issues"].append(
            "No function or class definition detected."
        )

    return result


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    queue = json.loads(INPUT_PATH.read_text(encoding="utf-8"))

    python_records = [
        item for item in queue["records"]
        if item["subject"] == "python"
    ]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "Static AST inspection",
        "code_execution_performed": False,
        "records": [],
        "summary": {},
    }

    for item in python_records:
        snippets = extract_code_sections(item["record"])

        inspected = [
            inspect_snippet(section, snippet)
            for section, snippet in snippets
        ]

        record_result = {
            "id": item["id"],
            "source_file": item["source_file"],
            "source_record": item["source_record"],
            "snippet_count": len(inspected),
            "valid_snippets": sum(
                x["syntax"] == "valid" for x in inspected
            ),
            "invalid_snippets": sum(
                x["syntax"] == "invalid" for x in inspected
            ),
            "risky_operations": sum(
                len(x["risks"]) for x in inspected
            ),
            "deprecated_operations": sum(
                len(x["deprecated"]) for x in inspected
            ),
            "snippets": inspected,
        }

        report["records"].append(record_result)

        print("\n" + "=" * 55)
        print("RECORD:", item["id"])
        print("Code snippets:", record_result["snippet_count"])
        print("Valid:", record_result["valid_snippets"])
        print("Invalid:", record_result["invalid_snippets"])
        print("Risk warnings:", record_result["risky_operations"])
        print("Deprecated APIs:", record_result["deprecated_operations"])

        for snippet in inspected:
            for issue in snippet["issues"]:
                print("ISSUE:", issue)

            for risk in snippet["risks"]:
                print("RISK:", risk["operation"], "-", risk["description"])

            for warning in snippet["deprecated"]:
                print(
                    "DEPRECATED:",
                    warning["operation"],
                    "-",
                    warning["description"],
                )

    report["summary"] = {
        "records_reviewed": len(python_records),
        "records_with_code": sum(
            x["snippet_count"] > 0 for x in report["records"]
        ),
        "total_snippets": sum(
            x["snippet_count"] for x in report["records"]
        ),
        "valid_snippets": sum(
            x["valid_snippets"] for x in report["records"]
        ),
        "invalid_snippets": sum(
            x["invalid_snippets"] for x in report["records"]
        ),
        "code_execution_performed": False,
    }

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 55)
    print("AGRON PYTHON STATIC EVALUATION")
    print("=" * 55)

    for key, value in report["summary"].items():
        print(f"{key.replace('_', ' ').title()}: {value}")

    print("\nReport saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
