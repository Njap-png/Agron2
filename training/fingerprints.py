import hashlib
import json
from pathlib import Path


def sha256_file(path, chunk_size=1024 * 1024):
    """Calculate a file's SHA-256 hash without loading it all into memory."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer.")

    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)

    return digest.hexdigest()


def sha256_json(data):
    """Calculate a stable SHA-256 hash of JSON-compatible data."""
    try:
        serialized = json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Data must contain valid JSON-compatible values."
        ) from error

    return hashlib.sha256(serialized).hexdigest()


def fingerprint_file(path):
    """Return the file size and SHA-256 hash."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    return {
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
