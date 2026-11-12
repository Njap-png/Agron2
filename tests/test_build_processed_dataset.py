import json

import pytest

from data.build_processed_dataset import build_processed_dataset


def write_source(root, relative_path, records):
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(records) + "\n", encoding="utf-8")
    return path


def test_builder_excludes_invalid_records_and_records_reasons(tmp_path):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed_expanded"
    manifest_path = tmp_path / "expanded_manifest.json"

    write_source(raw_dir, "english.txt", [
        "User: Explain a useful programming concept.\nAssistant: A variable stores a value for later use.",
        "User: This record has no assistant response.",
    ])

    manifest = build_processed_dataset(
        raw_dir=raw_dir,
        output_dir=output_dir,
        manifest_path=manifest_path,
        subjects={"english": ["english.txt"]},
        improvements={},
    )

    records = (output_dir / "english.txt").read_text(encoding="utf-8")
    assert records.count("User:") == 1
    assert "This record has no assistant response" not in records

    excluded = manifest["subjects"]["english"]["excluded_records"]
    assert len(excluded) == 1
    assert excluded[0]["record"] == 2
    assert excluded[0]["issues"] == ["Missing Assistant section"]
    assert manifest["summary"]["total_examples"] == 1
    assert manifest["summary"]["excluded_examples"] == 1
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest


def test_builder_retains_valid_records_with_warnings(tmp_path):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed_expanded"
    manifest_path = tmp_path / "expanded_manifest.json"

    write_source(raw_dir, "english.txt", [
        "User: Hi\nAssistant: Hello",
    ])

    manifest = build_processed_dataset(
        raw_dir=raw_dir,
        output_dir=output_dir,
        manifest_path=manifest_path,
        subjects={"english": ["english.txt"]},
        improvements={},
    )

    assert manifest["summary"]["total_examples"] == 1
    assert manifest["summary"]["excluded_examples"] == 0
    assert manifest["subjects"]["english"]["warnings"] == 2
    assert (output_dir / "english.txt").read_text(encoding="utf-8").count("User:") == 1


def test_builder_preserves_approved_improvements(tmp_path):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed_expanded"
    manifest_path = tmp_path / "expanded_manifest.json"

    write_source(raw_dir, "javascript.txt", [
        "User: Explain this function in detail.\nAssistant: Original explanation.",
    ])

    manifest = build_processed_dataset(
        raw_dir=raw_dir,
        output_dir=output_dir,
        manifest_path=manifest_path,
        subjects={"javascript": ["javascript.txt"]},
        improvements={"javascript": {1: "Improved explanation with useful details."}},
    )

    output = (output_dir / "javascript.txt").read_text(encoding="utf-8")
    assert "Improved explanation with useful details." in output
    assert "Original explanation." not in output
    assert manifest["summary"]["improved_examples"] == 1


def test_builder_refuses_to_overwrite_existing_outputs(tmp_path):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed_expanded"
    manifest_path = tmp_path / "expanded_manifest.json"

    write_source(raw_dir, "english.txt", [
        "User: Explain a useful programming concept.\nAssistant: A variable stores a value.",
    ])

    output_dir.mkdir()
    existing_output = output_dir / "english.txt"
    existing_output.write_text("PRESERVE THIS FILE", encoding="utf-8")
    manifest_path.write_text('{"preserve": true}', encoding="utf-8")

    with pytest.raises(FileExistsError):
        build_processed_dataset(
            raw_dir=raw_dir,
            output_dir=output_dir,
            manifest_path=manifest_path,
            subjects={"english": ["english.txt"]},
            improvements={},
        )

    assert existing_output.read_text(encoding="utf-8") == "PRESERVE THIS FILE"
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == {"preserve": True}


def test_builder_fails_when_source_file_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_processed_dataset(
            raw_dir=tmp_path / "raw",
            output_dir=tmp_path / "processed_expanded",
            manifest_path=tmp_path / "expanded_manifest.json",
            subjects={"english": ["missing.txt"]},
            improvements={},
        )
