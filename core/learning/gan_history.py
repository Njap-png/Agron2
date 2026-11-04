import csv
import os
import tempfile
from pathlib import Path

from core.learning.gan_training import GANTrainingRunner


class GANTrainingHistoryExporter:
    """Exports completed GAN training history to a CSV file."""

    FIELDS = (
        "epoch",
        "generator_loss",
        "discriminator_loss",
        "steps",
        "samples",
    )

    @staticmethod
    def export(runner: GANTrainingRunner, path) -> Path:
        if not isinstance(runner, GANTrainingRunner):
            raise TypeError("runner must be a GANTrainingRunner")

        if not isinstance(path, (str, os.PathLike)):
            raise TypeError("path must be a valid filesystem path")

        destination = Path(path)

        if not destination.name:
            raise ValueError("path must identify a file")

        history = runner.history

        if not isinstance(history, list):
            raise TypeError("runner history must be a list")

        rows = []

        for index, entry in enumerate(history, start=1):
            if not isinstance(entry, dict):
                raise TypeError(f"history entry {index} must be a dictionary")

            missing = [
                field for field in GANTrainingHistoryExporter.FIELDS
                if field not in entry
            ]

            if missing:
                raise ValueError(
                    f"history entry {index} is missing fields: {missing}"
                )

            row = {}

            for field in GANTrainingHistoryExporter.FIELDS:
                value = entry[field]

                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(
                        f"history field '{field}' must be numeric"
                    )

                if not __import__("math").isfinite(value):
                    raise ValueError(
                        f"history field '{field}' must be finite"
                    )

                row[field] = value

            rows.append(row)

        destination.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8",
                dir=destination.parent,
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

                writer = csv.DictWriter(
                    temporary_file,
                    fieldnames=GANTrainingHistoryExporter.FIELDS,
                )
                writer.writeheader()
                writer.writerows(rows)

            os.replace(temporary_path, destination)

        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

        return destination
