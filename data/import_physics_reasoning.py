import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import re
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from data.validate_datasets import (
    MAX_EXAMPLE_LENGTH,
    MIN_ANSWER_LENGTH,
    MIN_QUESTION_LENGTH,
    inspect_record,
    normalize,
    parse_records,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

SOURCE_REPOSITORY = "convaiinnovations/physics-reasoning-dataset"
SOURCE_URL_TEMPLATE = (
    "https://huggingface.co/datasets/"
    + SOURCE_REPOSITORY
    + "/resolve/{revision}/physics_dataset_streaming.jsonl"
)

EXISTING_PHYSICS_FILE = RAW_DIR / "science_physics" / "physgym.txt"
OUTPUT_TEXT = RAW_DIR / "science_physics" / "physics_reasoning_dataset.txt"
OUTPUT_ARCHIVE = (
    RAW_DIR / "science_physics" / "physics_reasoning_dataset.jsonl"
)
OUTPUT_MANIFEST = MANIFEST_DIR / "physics_reasoning_dataset.json"


def _source_url(revision):
    """Build the fixed Hugging Face URL for an immutable source revision."""

    if not isinstance(revision, str) or not re.fullmatch(
        r"[0-9a-f]{40}", revision
    ):
        raise ValueError(
            "revision must be a full 40-character lowercase commit hash."
        )

    url = SOURCE_URL_TEMPLATE.format(revision=revision)
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "huggingface.co"
        or parsed.port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("Dataset source URL is not an approved HTTPS endpoint.")

    return url


def download_source(revision, timeout=120):
    """Download the JSONL source from a pinned Hugging Face commit."""

    url = _source_url(revision)
    request = Request(
        url,
        headers={"User-Agent": "Agron2-dataset-import/1.0"},
    )

    # The URL is constructed above from a fixed host and validated commit hash.
    with urlopen(request, timeout=timeout) as response:  # nosec B310
        return response.read()


def parse_source_records(source_bytes):
    """Flatten JSONL dictionary/list rows into individual dictionaries."""

    if not isinstance(source_bytes, bytes):
        raise TypeError("source_bytes must be bytes.")

    records = []

    for line_number, raw_line in enumerate(
        source_bytes.decode("utf-8-sig").splitlines(),
        start=1,
    ):
        if not raw_line.strip():
            continue

        try:
            value = json.loads(raw_line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON on source line {line_number}."
            ) from error

        if isinstance(value, dict):
            records.append(value)
        elif isinstance(value, list):
            if not all(isinstance(item, dict) for item in value):
                raise ValueError(
                    f"Source line {line_number} contains a non-object list item."
                )
            records.extend(value)
        else:
            raise ValueError(
                f"Source line {line_number} must contain an object or list."
            )

    return records


def _pair_key(question, answer):
    return normalize(question) + "\n" + normalize(answer)


def existing_question_answer_pairs(path=EXISTING_PHYSICS_FILE):
    """Read existing physics pairs so the import cannot duplicate PhysGym."""

    if not path.exists():
        raise FileNotFoundError(
            f"Existing physics dataset not found: {path}"
        )

    pairs = set()

    for record in parse_records(path.read_text(encoding="utf-8")):
        result = inspect_record(record)
        if result["question"] and result["answer"]:
            pairs.add(
                _pair_key(result["question"], result["answer"])
            )

    return pairs


def select_examples(records, existing_pairs, max_examples=903):
    """Select the first eligible, unique question-answer pairs."""

    if isinstance(max_examples, bool) or not isinstance(max_examples, int):
        raise TypeError("max_examples must be an integer.")
    if max_examples <= 0:
        raise ValueError("max_examples must be positive.")

    selected = []
    seen = set(existing_pairs)
    missing_fields = 0
    duplicates = 0
    quality_rejected = 0

    for record in records:
        question = record.get("x_t")
        answer = record.get("x_next")

        if (
            not isinstance(question, str)
            or not question.strip()
            or not isinstance(answer, str)
            or not answer.strip()
        ):
            missing_fields += 1
            continue

        question = question.strip()
        answer = answer.strip()

        if (
            len(question) < MIN_QUESTION_LENGTH
            or len(answer) < MIN_ANSWER_LENGTH
        ):
            quality_rejected += 1
            continue

        candidate = dict(record)
        candidate["x_t"] = question
        candidate["x_next"] = answer
        formatted = format_training_record(candidate)
        validation = inspect_record(formatted)

        if (
            not validation["valid"]
            or "Unusually long example" in validation["issues"]
            or len(formatted) > MAX_EXAMPLE_LENGTH
        ):
            quality_rejected += 1
            continue

        key = _pair_key(question, answer)

        if key in seen:
            duplicates += 1
            continue

        seen.add(key)
        selected.append(candidate)

        if len(selected) == max_examples:
            break

    if len(selected) != max_examples:
        raise ValueError(
            f"Only {len(selected)} eligible unique examples were found; "
            f"{max_examples} are required. No output files were created."
        )

    statistics = {
        "selected_examples": len(selected),
        "duplicates_skipped": duplicates,
        "records_missing_question_or_answer": missing_fields,
        "records_rejected_by_quality_checks": quality_rejected,
    }

    return selected, statistics


def format_training_record(record):
    """Convert a source record into Agron2 conversation format."""

    question = record["x_t"].strip()
    answer = record["x_next"].strip()
    concept = record.get("property")

    parts = ["User: " + question]

    if isinstance(concept, str) and concept.strip():
        parts.append("Additional context: Physics concept: " + concept.strip())

    parts.append("Assistant: " + answer)

    return "\n".join(parts)


def _manifest_path(path):
    """Return a repository-relative path when possible."""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def _write_temp_file(directory, suffix, content):
    directory.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        suffix=suffix,
        prefix=".physics_import_",
        dir=directory,
        delete=False,
    ) as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
        return Path(handle.name)


def import_physics_reasoning(
    max_examples=903,
    *,
    source_bytes=None,
    existing_physics_path=EXISTING_PHYSICS_FILE,
    output_text=OUTPUT_TEXT,
    output_archive=OUTPUT_ARCHIVE,
    output_manifest=OUTPUT_MANIFEST,
    source_revision=None,
):
    """Import a verified selection without overwriting existing files."""

    destinations = (output_text, output_archive, output_manifest)

    for destination in destinations:
        if destination.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing file: {destination}"
            )

    source_url = None
    if source_revision is not None:
        source_url = _source_url(source_revision)
    if source_bytes is None:
        if source_revision is None:
            raise ValueError(
                "source_revision is required when downloading the remote dataset."
            )
        source_bytes = download_source(source_revision)

    source_records = parse_source_records(source_bytes)
    existing_pairs = existing_question_answer_pairs(
        existing_physics_path
    )

    selected, statistics = select_examples(
        source_records,
        existing_pairs,
        max_examples=max_examples,
    )

    text_content = "\n\n".join(
        format_training_record(record) for record in selected
    ) + "\n"

    archive_content = "".join(
        json.dumps(record, ensure_ascii=False) + "\n"
        for record in selected
    )

    manifest = {
        "dataset_name": "physics_reasoning_dataset",
        "repository": SOURCE_REPOSITORY,
        "subject": "science_physics",
        "license": "MIT",
        "dataset_card": (
            "https://huggingface.co/datasets/" + SOURCE_REPOSITORY
        ),
        "source_url": source_url,
        "source_schema": {
            "x_t": "Original physics question",
            "x_next": "Worked solution or answer",
            "x_prime": "Alternate question, retained in archive",
            "x_cf": "Counterfactual question, retained in archive",
            "property": "Physics concept",
        },
        "schema_note": (
            "The imported JSONL was inspected directly. Its actual fields "
            "differ from some older README and dataset-card descriptions."
        ),
        "selection": (
            "First eligible unique question-answer pairs in source order; "
            "exact question-and-answer duplicates against PhysGym and within "
            "this import are excluded."
        ),
        "source_records_parsed": len(source_records),
        "examples_saved": len(selected),
        **statistics,
        "status": "completed",
        "archive_file": _manifest_path(output_archive),
        "output_file": _manifest_path(output_text),
        "existing_physics_file": _manifest_path(existing_physics_path),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    manifest_content = json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False,
    ) + "\n"

    temporary_files = []
    created_files = []

    try:
        temporary_files.append(
            _write_temp_file(output_text.parent, ".txt", text_content)
        )
        temporary_files.append(
            _write_temp_file(
                output_archive.parent,
                ".jsonl",
                archive_content,
            )
        )
        temporary_files.append(
            _write_temp_file(
                output_manifest.parent,
                ".json",
                manifest_content,
            )
        )

        for temporary, destination in zip(
            temporary_files,
            destinations,
        ):
            if destination.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing file: {destination}"
                )

            os.replace(temporary, destination)
            created_files.append(destination)

    except Exception:
        for destination in created_files:
            destination.unlink(missing_ok=True)
        raise

    finally:
        for temporary in temporary_files:
            temporary.unlink(missing_ok=True)

    print("Physics Reasoning import completed.")
    print("Source records parsed:", len(source_records))
    print("Examples imported:", len(selected))
    print("Duplicates skipped:", statistics["duplicates_skipped"])
    print("Training text:", output_text)
    print("Original-record archive:", output_archive)
    print("Manifest:", output_manifest)

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Import Physics Reasoning examples into Agron2."
    )
    parser.add_argument(
        "--revision",
        required=True,
        help="Full 40-character commit hash of the reviewed source revision.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=903,
        help="Number of unique examples to import (default: 903).",
    )
    args = parser.parse_args()

    import_physics_reasoning(
        max_examples=args.max_examples,
        source_revision=args.revision,
    )


if __name__ == "__main__":
    main()
