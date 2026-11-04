import csv
import math
import os
import tempfile
from pathlib import Path
from collections.abc import Mapping


class GANEvaluationHistoryExporter:
    """Exports GAN evaluation metrics to a separate CSV file."""

    FIELDS = (
        "epoch",
        "real_score_mean",
        "fake_score_mean",
        "real_accuracy",
        "fake_accuracy",
        "discriminator_accuracy",
        "feature_mean_l2_distance",
        "feature_std_l2_distance",
        "real_feature_std_mean",
        "fake_feature_std_mean",
        "feature_diversity_ratio",
    )

    @classmethod
    def export(cls, evaluations, path) -> Path:
        """Export evaluation records as CSV.

        evaluations must be a list of dictionaries. Each dictionary
        contains an epoch and all metrics returned by GANEvaluator.
        """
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
        expected_metrics = set(cls.FIELDS) - {"epoch"}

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

            row = {}

            for field in cls.FIELDS:
                value = evaluation[field]

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                ):
                    raise TypeError(
                        f"evaluation field '{field}' must be numeric"
                    )

                if not math.isfinite(value):
                    raise ValueError(
                        f"evaluation field '{field}' must be finite"
                    )

                if field == "epoch":
                    if value <= 0 or not float(value).is_integer():
                        raise ValueError(
                            "epoch must be a positive integer"
                        )

                    row[field] = int(value)
                else:
                    row[field] = float(value)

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
                    fieldnames=cls.FIELDS,
                )
                writer.writeheader()
                writer.writerows(rows)

            os.replace(temporary_path, destination)

        finally:
            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

        return destination
