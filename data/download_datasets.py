import argparse
import json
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
    return json.loads(path.read_text(encoding="utf-8"))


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


def download_dataset(dataset_name, max_examples):
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    if max_examples <= 0:
        raise ValueError("max_examples must be positive.")

    config = DATASETS[dataset_name]

    subject_dir = RAW_DIR / config["subject"]
    subject_dir.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    output_path = subject_dir / f"{dataset_name}.txt"
    manifest_path = MANIFEST_DIR / f"{dataset_name}.json"

    manifest = load_manifest(manifest_path)

    if manifest is None:
        saved_count = 0
        manifest = {
            "dataset_name": dataset_name,
            "repository": config["repo"],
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
            "status": "in_progress",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    else:
        saved_count = int(manifest.get("examples_saved", 0))

        if manifest.get("repository") != config["repo"]:
            raise RuntimeError("Dataset repository does not match manifest.")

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

    arguments = {
        "path": config["repo"],
        "split": config["split"],
        "streaming": True,
    }

    if config["config"]:
        arguments["name"] = config["config"]

    dataset = load_dataset(**arguments).skip(saved_count)

    current_count = saved_count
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

                output_file.write(text + "\n\n")
                output_file.flush()

                current_count += 1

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

    args = parser.parse_args()

    if args.max_examples <= 0:
        parser.error("--max-examples must be positive.")

    download_dataset(args.dataset, args.max_examples)


if __name__ == "__main__":
    main()
