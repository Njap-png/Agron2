import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

DATASETS = {
    "alpaca_cleaned": {
        "repo": "yahma/alpaca-cleaned",
        "config": None,
        "split": "train",
        "subject": "english",
        "license": "Check source dataset card before redistribution.",
        "question_field": "instruction",
        "context_field": "input",
        "answer_field": "output",
    },
    "gsm8k": {
        "repo": "openai/gsm8k",
        "config": "main",
        "split": "train",
        "subject": "mathematics",
        "license": "MIT",
        "question_field": "question",
        "context_field": None,
        "answer_field": "answer",
    },
    "nan_do_python": {
        "repo": "Nan-Do/instructional_code-search-net-python",
        "config": None,
        "split": "train",
        "subject": "python",
        "license": "Apache-2.0",
        "question_field": "INSTRUCTION",
        "context_field": None,
        "answer_field": "RESPONSE",
    },
    "nan_do_javascript": {
        "repo": "Nan-Do/instructional_code-search-net-javacript",
        "config": None,
        "split": "train",
        "subject": "programming",
        "license": "Apache-2.0",
        "question_field": "INSTRUCTION",
        "context_field": None,
        "answer_field": "RESPONSE",
    },
    "heimdall_cybersecurity": {
        "repo": "AlicanKiraz0/Cybersecurity-Dataset-Heimdall-v1.1",
        "config": None,
        "split": "train",
        "subject": "cybersecurity",
        "license": "Apache-2.0",
        "system_field": "system",
        "question_field": "user",
        "context_field": None,
        "answer_field": "assistant",
    },
    "physgym": {
        "repo": "YimengChen/PhysGym",
        "config": None,
        "split": "train",
        "subject": "science_physics",
        "license": "CC0-1.0",
        "question_field": "content",
        "context_field": "tag",
        "answer_field": "solution",
        "additional_fields": {
            "Final answer": "answer",
            "Equation": "equation",
            "Python simulation": "python_code",
        },
    },
}


def save_manifest(path, data):
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(data, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def load_manifest(path):
    if not path.exists():
        return None

    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid manifest JSON in {path}: {exc}"
        ) from exc

    if not isinstance(manifest, dict):
        raise ValueError(
            f"Manifest must contain a JSON object: {path}"
        )

    return manifest


def count_saved_examples(path):
    if not path.exists():
        return 0

    content = path.read_text(encoding="utf-8")
    return sum(
        1 for line in content.splitlines()
        if line.startswith("User: ")
    )


def format_example(example, config):
    question = str(
        example.get(config["question_field"], "") or ""
    ).strip()

    answer = str(
        example.get(config["answer_field"], "") or ""
    ).strip()

    if not question or not answer:
        return None

    parts = []

    system_field = config.get("system_field")
    if system_field:
        system = str(example.get(system_field, "") or "").strip()
        if system:
            parts.append("System: " + system)

    parts.append("User: " + question)

    context_field = config.get("context_field")
    if context_field:
        context = str(example.get(context_field, "") or "").strip()
        if context:
            parts.append("Additional context: " + context)

    parts.append("Assistant: " + answer)

    for label, field in config.get("additional_fields", {}).items():
        value = example.get(field)
        if value is not None and str(value).strip():
            parts.append(label + ": " + str(value).strip())

    return "\n".join(parts)


def extract_source_document_id(example):
    """Return an explicit upstream document ID, or None if unavailable."""
    for field in ("id", "_id", "uuid", "document_id", "doc_id"):
        value = example.get(field)

        if isinstance(value, bool):
            continue

        if isinstance(value, int):
            return str(value)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def download_dataset(dataset_name, max_examples, revision):
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    if max_examples <= 0:
        raise ValueError("max_examples must be positive.")

    if not isinstance(revision, str) or not re.fullmatch(
        r"[0-9a-f]{40}", revision
    ):
        raise ValueError(
            "revision must be a full 40-character lowercase "
            "Hugging Face commit hash."
        )

    config = DATASETS[dataset_name]

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = MANIFEST_DIR / f"{dataset_name}.json"
    manifest = load_manifest(manifest_path)

    if manifest is not None:
        required_identity = {
            "dataset_name": dataset_name,
            "repository": config["repo"],
            "subject": config["subject"],
        }

        for field, expected_value in required_identity.items():
            if manifest.get(field) != expected_value:
                raise RuntimeError(
                    f"Dataset manifest {field} does not match "
                    f"the selected dataset configuration."
                )

        if manifest.get("source_revision") != revision:
            raise RuntimeError(
                "Dataset manifest source_revision does not match "
                "the requested commit. Resume refused."
            )

        optional_identity = {
            "configuration": config["config"],
            "split": config["split"],
        }

        for field, expected_value in optional_identity.items():
            if field in manifest and manifest[field] != expected_value:
                raise RuntimeError(
                    f"Dataset manifest {field} does not match "
                    f"the selected dataset configuration."
                )

        saved_count_value = manifest.get("examples_saved")

        if (
            isinstance(saved_count_value, bool)
            or not isinstance(saved_count_value, int)
            or saved_count_value < 0
        ):
            raise ValueError(
                "Manifest examples_saved must be a non-negative integer."
            )

        valid_statuses = {"in_progress", "incomplete", "completed"}
        status = manifest.get("status")

        if not isinstance(status, str) or status not in valid_statuses:
            raise ValueError(
                f"Manifest status must be one of: {', '.join(sorted(valid_statuses))}."
            )

    subject_dir = RAW_DIR / config["subject"]
    subject_dir.mkdir(parents=True, exist_ok=True)
    output_path = subject_dir / f"{dataset_name}.txt"

    if manifest is None:
        saved_count = 0
        manifest = {
            "dataset_name": dataset_name,
            "repository": config["repo"],
            "source_revision": revision,
            "configuration": config["config"],
            "split": config["split"],
            "subject": config["subject"],
            "license": config["license"],
            "dataset_card": (
                "https://huggingface.co/datasets/"
                + config["repo"]
            ),
            "output_file": str(output_path.relative_to(PROJECT_ROOT)),
            "examples_saved": 0,
            "source_document_ids": [],
            "status": "in_progress",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    else:
        saved_count = manifest["examples_saved"]

        if saved_count > 0 and not output_path.exists():
            raise RuntimeError(
                "Manifest exists but its dataset file is missing."
            )

    actual_count = count_saved_examples(output_path)

    if actual_count != saved_count:
        raise RuntimeError(
            "Dataset/manifest mismatch. "
            f"Manifest says {saved_count}; file contains {actual_count}. "
            "No changes were made. Investigate before continuing."
        )

    if manifest is not None:
        source_ids_migrated = False

        if "source_document_ids" not in manifest:
            manifest["source_document_ids"] = [None] * saved_count
            source_ids_migrated = True
        else:
            source_document_ids = manifest["source_document_ids"]

            if (
                not isinstance(source_document_ids, list)
                or len(source_document_ids) != saved_count
            ):
                raise ValueError(
                    "Manifest source_document_ids must be a list "
                    "aligned with examples_saved."
                )

            if any(
                value is not None
                and (
                    not isinstance(value, str)
                    or not value.strip()
                )
                for value in source_document_ids
            ):
                raise ValueError(
                    "Manifest source_document_ids entries must be "
                    "non-empty strings or null."
                )

        migration_metadata = {
            "configuration": config["config"],
            "split": config["split"],
            "license": config["license"],
            "dataset_card": (
                "https://huggingface.co/datasets/" + config["repo"]
            ),
        }

        if "output_file" not in manifest:
            try:
                migration_metadata["output_file"] = str(
                    output_path.relative_to(PROJECT_ROOT)
                )
            except ValueError:
                migration_metadata["output_file"] = str(output_path)

        manifest_changed = source_ids_migrated

        for field, value in migration_metadata.items():
            if field not in manifest:
                manifest[field] = value
                manifest_changed = True

        if manifest_changed:
            save_manifest(manifest_path, manifest)
            print("Older dataset manifest upgraded safely.")

    if actual_count >= max_examples:
        print("Requested dataset size already available.")
        print("Examples:", actual_count)
        print("File:", output_path)
        return

    print("=" * 55)
    print("AGRON 2.0 DATASET DOWNLOADER")
    print("=" * 55)
    print("Dataset:", dataset_name)
    print("Repository:", config["repo"])
    print("Subject:", config["subject"])
    print("License:", config["license"])
    print("Existing examples:", saved_count)
    print("New examples required:", max_examples - saved_count)
    print("Target examples:", max_examples)

    print("\nConnecting to Hugging Face...")

    if config["config"]:
        dataset = load_dataset(
            path=config["repo"],
            name=config["config"],
            revision=revision,
            split=config["split"],
            streaming=True,
        )
    else:
        dataset = load_dataset(
            path=config["repo"],
            revision=revision,
            split=config["split"],
            streaming=True,
        )

    current_count = saved_count
    matched_existing_count = 0
    mode = "a" if saved_count else "w"

    try:
        with output_path.open(
            mode,
            encoding="utf-8",
            newline="\n",
        ) as output_file:

            for example in dataset:
                text = format_example(example, config)

                if not text:
                    continue

                # Resume by counting valid formatted examples, not raw rows.
                if matched_existing_count < saved_count:
                    matched_existing_count += 1
                    continue

                output_file.write(text + "\n\n")
                output_file.flush()

                current_count += 1
                manifest["source_document_ids"].append(
                    extract_source_document_id(example)
                )

                manifest["examples_saved"] = current_count
                manifest["status"] = "in_progress"
                manifest["last_updated"] = (
                    datetime.now(timezone.utc).isoformat()
                )

                save_manifest(manifest_path, manifest)

                if current_count % 10 == 0:
                    print(
                        f"Saved {current_count}/{max_examples} examples"
                    )

                if current_count >= max_examples:
                    break

            if matched_existing_count != saved_count:
                raise RuntimeError(
                    "The source dataset no longer contains enough valid "
                    "examples to match the existing download. "
                    "No new examples were appended."
                )

    except KeyboardInterrupt:
        print("\nDownload interrupted. Saved progress is retained.")
        raise

    except Exception:
        print("\nDownload failed. Saved progress is retained.")
        raise

    manifest["examples_saved"] = current_count
    manifest["status"] = (
        "completed"
        if current_count >= max_examples
        else "incomplete"
    )
    manifest["last_updated"] = datetime.now(timezone.utc).isoformat()

    save_manifest(manifest_path, manifest)

    print("\n========== DOWNLOAD RESULT ==========")
    print("Examples saved:", current_count)
    print("Status:", manifest["status"])
    print("Text file:", output_path)
    print("Manifest:", manifest_path)


def main():
    parser = argparse.ArgumentParser(
        description="Download public datasets for Agron 2.0."
    )

    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()),
        default="alpaca_cleaned",
    )

    parser.add_argument(
        "--max-examples",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--revision",
        required=True,
        help="Full 40-character Hugging Face dataset commit hash.",
    )

    args = parser.parse_args()

    if args.max_examples <= 0:
        parser.error("--max-examples must be positive.")

    download_dataset(args.dataset, args.max_examples, args.revision)


if __name__ == "__main__":
    main()
