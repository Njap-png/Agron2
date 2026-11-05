import csv
import math
import os
import tempfile
from pathlib import Path
from collections.abc import Mapping


class GANAdvancedEvaluationHistoryExporter:
    """Exports advanced GAN evaluation metrics to a separate CSV."""

    FIELDS = (
        "epoch",
        "frechet_feature_distance",
    )

    @classmethod
    def export(cls, evaluations, path) -> Path:
        if not isinstance(evaluations, list):
            raise TypeError("evaluations must be a list")

        if not evaluations:
            raise ValueError("evaluations must not be empty")

        if not isinstance(path, (str, os.PathLike)):
            raise TypeError("path must be a valid filesystem path")

        destination = Path(path)

        if not destination.name:
            raise ValueError("path must identify a file")

        rows = []

        for index, evaluation in enumerate(evaluations, start=1):
            if not isinstance(evaluation, Mapping):
                raise TypeError(
                    f"evaluation {index} must be a mapping"
                )

            missing = set(cls.FIELDS) - set(evaluation)

            if missing:
                raise ValueError(
                    f"evaluation {index} is missing fields: "
                    f"{sorted(missing)}"
                )

            epoch = evaluation["epoch"]
            distance = evaluation["frechet_feature_distance"]

            if isinstance(epoch, bool) or not isinstance(epoch, (int, float)):
                raise TypeError("epoch must be numeric")

            if not math.isfinite(epoch) or epoch <= 0 or not float(epoch).is_integer():
                raise ValueError("epoch must be a positive integer")

            if isinstance(distance, bool) or not isinstance(distance, (int, float)):
                raise TypeError(
                    "frechet_feature_distance must be numeric"
                )

            if not math.isfinite(distance):
                raise ValueError(
                    "frechet_feature_distance must be finite"
                )

            if distance < 0:
                raise ValueError(
                    "frechet_feature_distance must be nonnegative"
                )

            rows.append({
                "epoch": int(epoch),
                "frechet_feature_distance": float(distance),
            })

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
                    fieldnames=cls.FIELDS,
                )
                writer.writeheader()
                writer.writerows(rows)

            os.replace(temporary_path, destination)

        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

        return destination
