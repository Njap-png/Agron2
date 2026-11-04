import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"


# Initial source: instruction-following and general English.
# More subject-specific sources will be added after this pipeline works.
DATASETS = {
    "alpaca_cleaned": {
        "repo": "yahma/alpaca-cleaned",
        "split": "train",
        "subject": "english",
        "instruction_field": "instruction",
        "input_field": "input",
        "response_field": "output",
    }
}


def save_manifest(path, data):
    """Save manifest atomically to protect progress."""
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


def download_dataset(dataset_name, max_examples):
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Available: {', '.join(DATASETS)}"
        )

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
            "subject": config["subject"],
            "output_file": str(output_path.relative_to(PROJECT_ROOT)),
            "examples_saved": 0,
            "status": "in_progress",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    else:
        saved_count = int(manifest.get("examples_saved", 0))

        if not output_path.exists() and saved_count > 0:
            raise RuntimeError(
                "Manifest reports saved examples, but the text file "
                "is missing. Restore the file or inspect the manifest."
            )

        if manifest.get("status") == "completed":
            if saved_count >= max_examples:
                print("Dataset already has the requested examples.")
                print("Saved examples:", saved_count)
                print("File:", output_path)
                return

            print(
                "Dataset was previously completed with "
                f"{saved_count} examples."
            )
            print("No automatic extension is performed.")
            print("Use a new dataset name or manage the data manually.")
            return

    if saved_count >= max_examples:
        print("Requested example limit already reached.")
        return

    print("=" * 55)
    print("AGRON 2.0 DATASET DOWNLOADER")
    print("=" * 55)
    print("Dataset:", dataset_name)
    print("Source:", config["repo"])
    print("Subject:", config["subject"])
    print("Existing examples:", saved_count)
    print("Target examples:", max_examples)

    print("\nConnecting to Hugging Face...")

    dataset = load_dataset(
        config["repo"],
        split=config["split"],
        streaming=True,
    )

    # Resume from the number of examples already saved.
    dataset = dataset.skip(saved_count)

    mode = "a" if saved_count else "w"
    current_count = saved_count

    try:
        with output_path.open(
            mode,
            encoding="utf-8",
            newline="\n",
        ) as output_file:

            for example in dataset:
                instruction = str(
                    example.get(config["instruction_field"], "")
                ).strip()

                extra_input = str(
                    example.get(config["input_field"], "") or ""
                ).strip()

                response = str(
                    example.get(config["response_field"], "")
                ).strip()

                if not instruction or not response:
                    continue

                text_parts = [
                    "User: " + instruction
                ]

                if extra_input:
                    text_parts.append(
                        "Additional context: " + extra_input
                    )

                text_parts.append(
                    "Assistant: " + response
                )

                text = "\n".join(text_parts)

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
        print("\nDownload interrupted by user.")
        print("Progress has been saved.")
        raise

    except Exception:
        print("\nDownload encountered an error.")
        print("Progress already saved will be retained.")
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
        description="Download controlled public datasets for Agron 2.0."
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
        parser.error("--max-examples must be greater than zero.")

    download_dataset(
        args.dataset,
        args.max_examples,
    )


if __name__ == "__main__":
    main()
