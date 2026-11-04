
import json
from datetime import datetime, timezone
from pathlib import Path

from validate_datasets import SUBJECTS, parse_records


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

# Approved improvements. Record numbers are one-based.
APPROVED_IMPROVEMENTS = {
    "javascript": {
        2: """The function discovers and reads TypeScript declaration and source files starting from the supplied entry points.

It uses a queue to process modules and an in_queue object to prevent processing the same module more than once. For each module, it first checks whether a .d.ts file exists and reads it if available. Otherwise, it skips existing .js files or reads the corresponding .ts file.

It then uses the TypeScript preProcessFile function to identify imports. Relative imports are resolved against the current module's directory, while imports matching the ignore pattern are skipped. Newly discovered modules are added to the queue.

Finally, the function returns a FILES object containing the collected file contents.""",

        9: """This function wraps Node.js's native require operation with recording functionality.

First, it records a NodeBeginNativeRequire event with the requested module name. It then calls the original require function and returns its result.

The finally block records a NodeEndNativeRequire event regardless of whether the require operation succeeds or throws an error. This allows the module manager to track the beginning and completion of native module loading."""
    }
}


def replace_answer(record, new_answer):
    """Replace only the Assistant answer while preserving the question."""

    marker = "Assistant:"

    if marker not in record:
        raise ValueError("Record has no Assistant section.")

    question, _old_answer = record.split(marker, 1)

    return question.rstrip() + "\nAssistant: " + new_answer.strip()


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_directory": "data/raw",
        "output_directory": "data/processed",
        "originals_modified": False,
        "improvements": [],
        "subjects": {}
    }

    total_examples = 0
    total_improved = 0

    for subject, files in SUBJECTS.items():
        subject_records = []
        source_details = []

        for relative_path in files:
            source_path = RAW_DIR / relative_path

            if not source_path.exists():
                raise FileNotFoundError(
                    f"Missing source dataset: {source_path}"
                )

            content = source_path.read_text(encoding="utf-8")
            records = parse_records(content)

            for number, original_record in enumerate(records, start=1):
                processed_record = original_record
                improved = False

                replacement = APPROVED_IMPROVEMENTS.get(
                    subject, {}
                ).get(number)

                if replacement is not None:
                    processed_record = replace_answer(
                        original_record, replacement
                    )
                    improved = True
                    total_improved += 1

                    manifest["improvements"].append({
                        "subject": subject,
                        "source_file": relative_path,
                        "record": number,
                        "change": "Replaced answer with approved improvement"
                    })

                subject_records.append(processed_record)

                source_details.append({
                    "source_file": relative_path,
                    "record": number,
                    "improved": improved
                })

                total_examples += 1

        output_path = PROCESSED_DIR / f"{subject}.txt"

        output_path.write_text(
            "\n\n".join(subject_records) + "\n",
            encoding="utf-8"
        )

        manifest["subjects"][subject] = {
            "examples": len(subject_records),
            "output_file": str(output_path.relative_to(PROJECT_ROOT)),
            "sources": source_details
        }

        print(
            f"{subject.upper()}: "
            f"{len(subject_records)} examples processed"
        )

    manifest["summary"] = {
        "total_examples": total_examples,
        "improved_examples": total_improved,
        "unchanged_examples": total_examples - total_improved
    }

    manifest_path = MANIFEST_DIR / "processed_dataset_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("AGRON 2.0 PROCESSED DATASET")
    print("=" * 50)
    print("Total examples:", total_examples)
    print("Improved examples:", total_improved)
    print("Unchanged examples:", total_examples - total_improved)
    print("Original datasets modified: NO")
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
