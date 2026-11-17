import json

from data import download_datasets


REVISION = "a" * 40


class FakeDataset:
    def __init__(self, records):
        self.records = records

    def skip(self, count):
        return iter(self.records[count:])

    def __iter__(self):
        return iter(self.records)


def test_resume_does_not_duplicate_examples_after_invalid_records(
    tmp_path,
    monkeypatch,
):
    raw_dir = tmp_path / "raw"
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir(parents=True)

    monkeypatch.setattr(download_datasets, "RAW_DIR", raw_dir)
    monkeypatch.setattr(download_datasets, "MANIFEST_DIR", manifest_dir)

    dataset_name = "gsm8k"
    config = download_datasets.DATASETS[dataset_name]

    subject_dir = raw_dir / config["subject"]
    subject_dir.mkdir(parents=True)

    output_path = subject_dir / f"{dataset_name}.txt"
    manifest_path = manifest_dir / f"{dataset_name}.json"

    first_example = {
        "question": "What is 2 + 2?",
        "answer": "4",
        "id": "upstream-first",
    }
    second_example = {
        "question": "What is 3 + 3?",
        "answer": "6",
        "id": "upstream-second",
    }
    third_example = {
        "question": "What is 4 + 4?",
        "answer": "8",
        "id": "upstream-third",
    }

    invalid_example = {
        "question": "This record has no answer.",
        "answer": "",
        "id": "invalid-record-id",
    }

    output_path.write_text(
        download_datasets.format_example(first_example, config) + "\n\n"
        + download_datasets.format_example(second_example, config) + "\n\n",
        encoding="utf-8",
    )

    manifest = {
        "dataset_name": dataset_name,
        "repository": config["repo"],
        "source_revision": REVISION,
        "configuration": config["config"],
        "split": config["split"],
        "subject": config["subject"],
        "license": config["license"],
        "output_file": str(output_path.relative_to(tmp_path)),
        "examples_saved": 2,
        "status": "in_progress",
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    source_records = [
        first_example,
        invalid_example,
        second_example,
        third_example,
    ]

    captured_arguments = {}

    def fake_load_dataset(**kwargs):
        captured_arguments.update(kwargs)
        return FakeDataset(source_records)

    monkeypatch.setattr(
        download_datasets,
        "load_dataset",
        fake_load_dataset,
    )

    download_datasets.download_dataset(
        dataset_name, max_examples=3, revision=REVISION
    )

    saved_text = output_path.read_text(encoding="utf-8")

    assert saved_text.count("User: What is 2 + 2?") == 1
    assert saved_text.count("User: What is 3 + 3?") == 1
    assert saved_text.count("User: What is 4 + 4?") == 1
    assert download_datasets.count_saved_examples(output_path) == 3
    assert captured_arguments["revision"] == REVISION

    updated_manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    assert updated_manifest["examples_saved"] == 3
    assert updated_manifest["status"] == "completed"
    assert updated_manifest["source_revision"] == REVISION
    assert updated_manifest["source_document_ids"] == [
        None,
        None,
        "upstream-third",
    ]
import pytest


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("id", "record-1", "record-1"),
        ("_id", "record-2", "record-2"),
        ("uuid", "record-3", "record-3"),
        ("document_id", "record-4", "record-4"),
        ("doc_id", "record-5", "record-5"),
        ("id", 123, "123"),
        ("id", True, None),
        ("id", "", None),
        ("id", "   ", None),
        ("id", None, None),
    ],
)
def test_extract_source_document_id(field, value, expected):
    assert download_datasets.extract_source_document_id(
        {field: value}
    ) == expected


def test_extract_source_document_id_uses_first_supported_nonempty_field():
    example = {
        "id": "",
        "_id": "upstream-id",
        "uuid": "another-id",
    }

    assert download_datasets.extract_source_document_id(example) == "upstream-id"


def test_extract_source_document_id_does_not_invent_an_id():
    assert download_datasets.extract_source_document_id(
        {"question": "A question", "answer": "An answer"}
    ) is None


def test_load_manifest_rejects_malformed_json(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid manifest JSON"):
        download_datasets.load_manifest(manifest_path)


@pytest.mark.parametrize(
    "invalid_content",
    ['[]', '"not a manifest"', 'null', '42'],
)
def test_load_manifest_rejects_non_object_json(tmp_path, invalid_content):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(invalid_content, encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a JSON object"):
        download_datasets.load_manifest(manifest_path)


def test_load_manifest_returns_none_when_file_is_missing(tmp_path):
    assert download_datasets.load_manifest(tmp_path / "missing.json") is None
@pytest.mark.parametrize(
    ("field", "wrong_value"),
    [
        ("dataset_name", "alpaca_cleaned"),
        ("configuration", "different_config"),
        ("split", "validation"),
        ("subject", "programming"),
        ("source_revision", "b" * 40),
    ],
)
def test_download_rejects_manifest_configuration_mismatch(
    tmp_path,
    monkeypatch,
    field,
    wrong_value,
):
    raw_dir = tmp_path / "raw"
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir(parents=True)

    monkeypatch.setattr(download_datasets, "RAW_DIR", raw_dir)
    monkeypatch.setattr(download_datasets, "MANIFEST_DIR", manifest_dir)

    dataset_name = "gsm8k"
    config = download_datasets.DATASETS[dataset_name]

    subject_dir = raw_dir / config["subject"]
    subject_dir.mkdir(parents=True)

    output_path = subject_dir / f"{dataset_name}.txt"
    manifest_path = manifest_dir / f"{dataset_name}.json"

    existing_example = {
        "question": "What is 2 + 2?",
        "answer": "4",
    }
    original_text = (
        download_datasets.format_example(existing_example, config) + "\n\n"
    )
    output_path.write_text(original_text, encoding="utf-8")

    manifest = {
        "dataset_name": dataset_name,
        "repository": config["repo"],
        "source_revision": REVISION,
        "configuration": config["config"],
        "split": config["split"],
        "subject": config["subject"],
        "license": config["license"],
        "examples_saved": 1,
        "status": "in_progress",
    }
    manifest[field] = wrong_value

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="does not match"):
        download_datasets.download_dataset(
            dataset_name, max_examples=2, revision=REVISION
        )

    assert output_path.read_text(encoding="utf-8") == original_text
def test_download_rejects_legacy_manifest_without_revision(
    tmp_path, monkeypatch
):
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir(parents=True)
    raw_dir = tmp_path / "raw"
    monkeypatch.setattr(download_datasets, "RAW_DIR", raw_dir)
    monkeypatch.setattr(download_datasets, "MANIFEST_DIR", manifest_dir)

    dataset_name = "gsm8k"
    config = download_datasets.DATASETS[dataset_name]
    manifest = {
        "dataset_name": dataset_name,
        "repository": config["repo"],
        "configuration": config["config"],
        "split": config["split"],
        "subject": config["subject"],
        "license": config["license"],
        "examples_saved": 0,
        "status": "in_progress",
    }
    (manifest_dir / f"{dataset_name}.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="source_revision"):
        download_datasets.download_dataset(
            dataset_name, max_examples=10, revision=REVISION
        )

    assert not raw_dir.exists()


@pytest.mark.parametrize(
    "invalid_count",
    [-1, 1.5, "5", None, True],
)
def test_download_rejects_invalid_manifest_example_count(
    tmp_path,
    monkeypatch,
    invalid_count,
):
    raw_dir = tmp_path / "raw"
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir(parents=True)

    monkeypatch.setattr(download_datasets, "RAW_DIR", raw_dir)
    monkeypatch.setattr(download_datasets, "MANIFEST_DIR", manifest_dir)

    dataset_name = "gsm8k"
    config = download_datasets.DATASETS[dataset_name]

    manifest = {
        "dataset_name": dataset_name,
        "repository": config["repo"],
        "source_revision": REVISION,
        "configuration": config["config"],
        "split": config["split"],
        "subject": config["subject"],
        "license": config["license"],
        "examples_saved": invalid_count,
        "status": "in_progress",
    }

    (manifest_dir / f"{dataset_name}.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="examples_saved"):
        download_datasets.download_dataset(
            dataset_name, max_examples=10, revision=REVISION
        )

    assert not (raw_dir / config["subject"] / f"{dataset_name}.txt").exists()
@pytest.mark.parametrize(
    "invalid_status",
    ["failed", "pending", "", None, 42],
)
def test_download_rejects_invalid_manifest_status(
    tmp_path,
    monkeypatch,
    invalid_status,
):
    raw_dir = tmp_path / "raw"
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir(parents=True)

    monkeypatch.setattr(download_datasets, "RAW_DIR", raw_dir)
    monkeypatch.setattr(download_datasets, "MANIFEST_DIR", manifest_dir)

    dataset_name = "gsm8k"
    config = download_datasets.DATASETS[dataset_name]

    manifest = {
        "dataset_name": dataset_name,
        "repository": config["repo"],
        "source_revision": REVISION,
        "configuration": config["config"],
        "split": config["split"],
        "subject": config["subject"],
        "license": config["license"],
        "examples_saved": 0,
        "status": invalid_status,
    }

    (manifest_dir / f"{dataset_name}.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="status"):
        download_datasets.download_dataset(
            dataset_name, max_examples=10, revision=REVISION
        )

    assert not (raw_dir / config["subject"] / f"{dataset_name}.txt").exists()
