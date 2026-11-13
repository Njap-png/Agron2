import hashlib
import json

import pytest

from training.fingerprints import (
    fingerprint_file,
    sha256_file,
    sha256_json,
)


def test_sha256_file_matches_standard_hash(tmp_path):
    path = tmp_path / "sample.bin"
    content = b"Agron2 fingerprint verification"
    path.write_bytes(content)

    assert sha256_file(path) == hashlib.sha256(content).hexdigest()


def test_sha256_file_supports_string_paths(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("Agron2", encoding="utf-8")

    assert sha256_file(str(path)) == hashlib.sha256(
        b"Agron2"
    ).hexdigest()


def test_sha256_file_handles_empty_files(tmp_path):
    path = tmp_path / "empty.bin"
    path.write_bytes(b"")

    assert sha256_file(path) == hashlib.sha256(b"").hexdigest()


def test_sha256_file_reads_multiple_chunks(tmp_path):
    path = tmp_path / "large.bin"
    content = b"Agron2" * 100
    path.write_bytes(content)

    assert sha256_file(path, chunk_size=7) == hashlib.sha256(
        content
    ).hexdigest()


def test_sha256_file_rejects_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "missing.bin")


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5, True, "10"])
def test_sha256_file_rejects_invalid_chunk_sizes(
    tmp_path,
    chunk_size,
):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"data")

    with pytest.raises(ValueError):
        sha256_file(path, chunk_size=chunk_size)


def test_sha256_json_is_independent_of_dictionary_order():
    first = {"name": "Agron2", "version": 2, "enabled": True}
    second = {"enabled": True, "version": 2, "name": "Agron2"}

    assert sha256_json(first) == sha256_json(second)


def test_sha256_json_supports_unicode():
    data = {"model": "Agron2", "description": "Mathematics and physics"}

    expected = hashlib.sha256(
        json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()

    assert sha256_json(data) == expected


@pytest.mark.parametrize(
    "data",
    [
        {"value": float("nan")},
        {"value": float("inf")},
        {"value": object()},
    ],
)
def test_sha256_json_rejects_invalid_json_values(data):
    with pytest.raises(ValueError):
        sha256_json(data)


def test_fingerprint_file_returns_size_and_hash(tmp_path):
    path = tmp_path / "model.bin"
    content = b"Agron2 model initialization"
    path.write_bytes(content)

    result = fingerprint_file(path)

    assert result == {
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def test_fingerprint_file_rejects_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        fingerprint_file(tmp_path / "missing.bin")
