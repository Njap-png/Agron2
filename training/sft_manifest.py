import json
import os
from pathlib import Path

from training.fingerprints import fingerprint_file, sha256_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "manifests" / "sft_split_manifest.json"
)

DEFAULT_FILE_PATHS = {
    "tokenizer": PROJECT_ROOT / "data" / "processed_expanded" / "agron_tokenizer.json",
    "tokenizer_metadata": PROJECT_ROOT / "data" / "processed_expanded" / "tokenizer_metadata.json",
    "model_config": PROJECT_ROOT / "configs" / "model_config.json",
    "processed_dataset_manifest": PROJECT_ROOT / "data" / "manifests" / "processed_dataset_expanded_manifest.json",
    "source_registry": PROJECT_ROOT / "data" / "manifests" / "pretraining_source_registry.json",
    "training_data_eligibility": PROJECT_ROOT / "data" / "manifests" / "sft_training_eligibility.json",
}


def _validate_split(split):
    if not isinstance(split, dict):
        raise TypeError("split must be a dictionary.")

    required = {"seed", "validation_fraction", "train", "validation"}

    if set(split) != required:
        raise ValueError("Split contains missing or unexpected fields.")

    if isinstance(split["seed"], bool) or not isinstance(split["seed"], int):
        raise ValueError("Split seed must be an integer.")

    fraction = split["validation_fraction"]

    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, (int, float))
        or not 0 < fraction < 1
    ):
        raise ValueError("Invalid validation fraction.")

    train = split["train"]
    validation = split["validation"]

    if not isinstance(train, dict) or not isinstance(validation, dict):
        raise TypeError("Train and validation selections must be dictionaries.")

    if not train or set(train) != set(validation):
        raise ValueError("Train and validation subjects must match.")

    normalized = {
        "seed": split["seed"],
        "validation_fraction": float(fraction),
        "train": {},
        "validation": {},
    }

    for subject in train:
        if not isinstance(subject, str) or not subject:
            raise ValueError("Invalid subject name.")

        for name, source in (
            ("train", train),
            ("validation", validation),
        ):
            ids = source[subject]

            if not isinstance(ids, (list, tuple)):
                raise TypeError(f"{name} IDs for {subject} must be a list.")

            if any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
                for value in ids
            ):
                raise ValueError(f"Invalid {name} IDs for {subject}.")

            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate {name} IDs for {subject}.")

            if list(ids) != sorted(ids):
                raise ValueError(f"{name} IDs for {subject} must be sorted.")

            normalized[name][subject] = list(ids)

        train_set = set(normalized["train"][subject])
        validation_set = set(normalized["validation"][subject])

        if train_set & validation_set:
            raise ValueError(f"Train/validation overlap detected for {subject}.")

        if train_set | validation_set != set(
            range(
                1,
                len(train_set) + len(validation_set) + 1,
            )
        ):
            raise ValueError(f"Missing or non-contiguous IDs for {subject}.")

    return normalized


def build_sft_manifest(
    split,
    data_dir,
    file_paths=None,
):
    """Build a reproducible SFT split manifest with source fingerprints."""
    split = _validate_split(split)
    data_dir = Path(data_dir)

    fingerprints = {}

    for subject in split["train"]:
        path = data_dir / f"{subject}.txt"

        if not path.is_file():
            raise FileNotFoundError(path)

        fingerprints[f"dataset:{subject}"] = fingerprint_file(path)

    paths = DEFAULT_FILE_PATHS if file_paths is None else file_paths

    if not isinstance(paths, dict) or not paths:
        raise ValueError("file_paths must be a non-empty dictionary.")

    for name, path in paths.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Fingerprint names must be non-empty strings.")

        fingerprints[name] = fingerprint_file(path)

    manifest = {
        "format_version": 1,
        "split": split,
        "source_example_counts": {
            subject: len(split["train"][subject]) + len(split["validation"][subject])
            for subject in split["train"]
        },
        "fingerprints": fingerprints,
    }

    manifest["manifest_fingerprint"] = sha256_json(manifest)

    return manifest


def validate_sft_manifest(manifest, expected_fingerprints=None):
    """Validate manifest structure, identity, split integrity, and files."""
    if not isinstance(manifest, dict):
        raise TypeError("Manifest must be a dictionary.")

    required = {
        "format_version",
        "split",
        "source_example_counts",
        "fingerprints",
        "manifest_fingerprint",
    }

    if set(manifest) != required:
        raise ValueError("Manifest contains missing or unexpected fields.")

    if manifest["format_version"] != 1:
        raise ValueError("Unsupported SFT manifest format version.")

    split = _validate_split(manifest["split"])

    expected_counts = {
        subject: len(split["train"][subject]) + len(split["validation"][subject])
        for subject in split["train"]
    }

    if manifest["source_example_counts"] != expected_counts:
        raise ValueError("Manifest source counts do not match split IDs.")

    fingerprints = manifest["fingerprints"]

    if not isinstance(fingerprints, dict) or not fingerprints:
        raise ValueError("Manifest fingerprints are missing.")

    if expected_fingerprints is not None and fingerprints != expected_fingerprints:
        raise ValueError("Source file fingerprints do not match.")

    supplied_fingerprint = manifest["manifest_fingerprint"]

    payload = {
        key: value
        for key, value in manifest.items()
        if key != "manifest_fingerprint"
    }

    if supplied_fingerprint != sha256_json(payload):
        raise ValueError("Manifest fingerprint verification failed.")

    return True


def save_sft_manifest(
    manifest,
    path=DEFAULT_MANIFEST_PATH,
):
    """Atomically save a new manifest without overwriting an existing one."""
    validate_sft_manifest(manifest)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing SFT manifest: {path}"
        )

    temporary_path = path.with_name(path.name + ".tmp")

    try:
        with temporary_path.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(
                manifest,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        # Hard-link creation is atomic and fails if the destination exists.
        os.link(temporary_path, path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return path


def load_sft_manifest(
    path=DEFAULT_MANIFEST_PATH,
    expected_fingerprints=None,
):
    """Load and validate a saved SFT split manifest."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig") as file:
        manifest = json.load(file)

    validate_sft_manifest(
        manifest,
        expected_fingerprints=expected_fingerprints,
    )

    return manifest
