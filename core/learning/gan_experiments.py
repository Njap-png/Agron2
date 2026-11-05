import csv
import math
from pathlib import Path
from collections.abc import Mapping


class GANExperimentComparator:
    """Compare completed GAN training and evaluation experiments."""

    REQUIRED_FIELDS = {
        "epoch",
        "generator_loss",
        "discriminator_loss",
        "steps",
        "samples",
    }

    EVALUATION_FIELDS = {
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
    }

    @classmethod
    def _read_experiment(cls, name, csv_path):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("experiment name must be a non-empty string")

        if not isinstance(csv_path, (str, Path)):
            raise TypeError("csv_path must be a filesystem path")

        path = Path(csv_path)

        if not path.is_file():
            raise FileNotFoundError(f"Experiment CSV not found: {path}")

        history = []

        with path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError(f"Experiment '{name}' has no CSV header")

            missing = cls.REQUIRED_FIELDS - set(reader.fieldnames)

            if missing:
                raise ValueError(
                    f"Experiment '{name}' is missing fields: {sorted(missing)}"
                )

            for row_number, row in enumerate(reader, start=2):
                metrics = {}

                for field in cls.REQUIRED_FIELDS:
                    try:
                        value = float(row[field])
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"Invalid {field} in experiment '{name}', "
                            f"row {row_number}"
                        ) from None

                    if not math.isfinite(value):
                        raise ValueError(
                            f"Non-finite {field} in experiment '{name}', "
                            f"row {row_number}"
                        )

                    metrics[field] = value

                if metrics["epoch"] <= 0:
                    raise ValueError("Epoch values must be positive")

                if metrics["steps"] < 0 or metrics["samples"] < 0:
                    raise ValueError("Steps and samples cannot be negative")

                history.append(metrics)

        if not history:
            raise ValueError(f"Experiment '{name}' has no training history")

        return history

    @classmethod
    def _read_evaluation(cls, name, csv_path):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("experiment name must be a non-empty string")

        if not isinstance(csv_path, (str, Path)):
            raise TypeError("evaluation CSV path must be a filesystem path")

        path = Path(csv_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Evaluation CSV not found for '{name}': {path}"
            )

        history = []

        with path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError(
                    f"Evaluation experiment '{name}' has no CSV header"
                )

            missing = cls.EVALUATION_FIELDS - set(reader.fieldnames)

            if missing:
                raise ValueError(
                    f"Evaluation experiment '{name}' is missing fields: "
                    f"{sorted(missing)}"
                )

            for row_number, row in enumerate(reader, start=2):
                metrics = {}

                for field in cls.EVALUATION_FIELDS:
                    try:
                        value = float(row[field])
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"Invalid {field} in evaluation experiment "
                            f"'{name}', row {row_number}"
                        ) from None

                    if not math.isfinite(value):
                        raise ValueError(
                            f"Non-finite {field} in evaluation experiment "
                            f"'{name}', row {row_number}"
                        )

                    metrics[field] = value

                epoch = metrics["epoch"]

                if epoch <= 0 or not epoch.is_integer():
                    raise ValueError(
                        f"Epoch must be a positive integer in evaluation "
                        f"experiment '{name}', row {row_number}"
                    )

                for field in (
                    "real_score_mean",
                    "fake_score_mean",
                    "real_accuracy",
                    "fake_accuracy",
                    "discriminator_accuracy",
                ):
                    if not 0 <= metrics[field] <= 1:
                        raise ValueError(
                            f"{field} must be between 0 and 1 in "
                            f"evaluation experiment '{name}', "
                            f"row {row_number}"
                        )

                for field in (
                    "feature_mean_l2_distance",
                    "feature_std_l2_distance",
                    "real_feature_std_mean",
                    "fake_feature_std_mean",
                    "feature_diversity_ratio",
                ):
                    if metrics[field] < 0:
                        raise ValueError(
                            f"{field} cannot be negative in evaluation "
                            f"experiment '{name}', row {row_number}"
                        )

                history.append(metrics)

        if not history:
            raise ValueError(
                f"Evaluation experiment '{name}' has no evaluation history"
            )

        return history

    @classmethod
    def compare(cls, experiments):
        """Compare named training experiments supplied as {name: CSV path}."""
        if not isinstance(experiments, Mapping):
            raise TypeError("experiments must be a mapping of names to CSV paths")

        if len(experiments) < 2:
            raise ValueError("At least two experiments are required")

        results = {}

        for name, csv_path in experiments.items():
            history = cls._read_experiment(name, csv_path)
            final = history[-1]

            results[name] = {
                "completed_epochs": len(history),
                "final_generator_loss": final["generator_loss"],
                "final_discriminator_loss": final["discriminator_loss"],
                "best_generator_loss": min(
                    item["generator_loss"] for item in history
                ),
                "best_discriminator_loss": min(
                    item["discriminator_loss"] for item in history
                ),
                "total_steps": final["steps"],
                "total_samples": sum(item["samples"] for item in history),
            }

        return results

    @classmethod
    def _read_advanced_evaluation(cls, name, csv_path):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("experiment name must be a non-empty string")

        if not isinstance(csv_path, (str, Path)):
            raise TypeError("advanced evaluation CSV path must be a filesystem path")

        path = Path(csv_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Advanced evaluation CSV not found for '{name}': {path}"
            )

        history = []

        with path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required_fields = {"epoch", "frechet_feature_distance"}

            if reader.fieldnames is None:
                raise ValueError(
                    f"Advanced evaluation experiment '{name}' has no CSV header"
                )

            missing = required_fields - set(reader.fieldnames)

            if missing:
                raise ValueError(
                    f"Advanced evaluation experiment '{name}' is missing fields: "
                    f"{sorted(missing)}"
                )

            for row_number, row in enumerate(reader, start=2):
                try:
                    epoch = float(row["epoch"])
                    distance = float(row["frechet_feature_distance"])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Invalid advanced evaluation metric in experiment "
                        f"'{name}', row {row_number}"
                    ) from None

                if not math.isfinite(epoch) or not epoch.is_integer() or epoch <= 0:
                    raise ValueError(
                        f"Epoch must be a positive integer in advanced "
                        f"evaluation experiment '{name}', row {row_number}"
                    )

                if not math.isfinite(distance) or distance < 0:
                    raise ValueError(
                        f"Fréchet feature distance must be finite and "
                        f"non-negative in experiment '{name}', row {row_number}"
                    )

                history.append({
                    "epoch": epoch,
                    "frechet_feature_distance": distance,
                })

        if not history:
            raise ValueError(
                f"Advanced evaluation experiment '{name}' has no evaluation history"
            )

        return history
    @classmethod
    def compare_advanced_evaluations(cls, advanced_evaluation_experiments):
        """Compare advanced evaluation CSVs supplied as {name: CSV path}."""
        if not isinstance(advanced_evaluation_experiments, Mapping):
            raise TypeError(
                "advanced_evaluation_experiments must be a mapping "
                "of names to CSV paths"
            )

        if len(advanced_evaluation_experiments) < 2:
            raise ValueError(
                "At least two advanced evaluation experiments are required"
            )

        results = {}

        for name, csv_path in advanced_evaluation_experiments.items():
            history = cls._read_advanced_evaluation(name, csv_path)
            final = history[-1]

            results[name] = {
                "evaluation_count": len(history),
                "final_epoch": int(final["epoch"]),
                "final_frechet_feature_distance": (
                    final["frechet_feature_distance"]
                ),
                "best_frechet_feature_distance": min(
                    item["frechet_feature_distance"] for item in history
                ),
            }

        return results
    @classmethod
    def compare_evaluations(cls, evaluation_experiments):
        """Compare evaluation CSVs supplied as {name: CSV path}."""
        if not isinstance(evaluation_experiments, Mapping):
            raise TypeError(
                "evaluation_experiments must be a mapping of names to CSV paths"
            )

        if len(evaluation_experiments) < 2:
            raise ValueError("At least two evaluation experiments are required")

        results = {}

        for name, csv_path in evaluation_experiments.items():
            history = cls._read_evaluation(name, csv_path)
            final = history[-1]

            results[name] = {
                "evaluation_count": len(history),
                "final_epoch": int(final["epoch"]),
                **{
                    f"final_{field}": final[field]
                    for field in cls.EVALUATION_FIELDS
                    if field != "epoch"
                },
            }

        return results

    @staticmethod
    def rankings(results):
        """Rank experiments by final training losses, separately."""
        if not isinstance(results, Mapping) or len(results) < 2:
            raise ValueError("At least two experiment results are required")

        required = {
            "final_generator_loss",
            "final_discriminator_loss",
        }

        for name, metrics in results.items():
            if not isinstance(metrics, Mapping):
                raise TypeError(f"Results for '{name}' must be a mapping")

            if not required.issubset(metrics):
                raise ValueError(f"Results for '{name}' are incomplete")

            for field in required:
                value = metrics[field]

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(f"{field} for '{name}' must be finite")

        return {
            "generator_loss": sorted(
                results,
                key=lambda name: results[name]["final_generator_loss"],
            ),
            "discriminator_loss": sorted(
                results,
                key=lambda name: results[name]["final_discriminator_loss"],
            ),
        }

    @staticmethod
    def advanced_evaluation_rankings(results):
        """Rank advanced GAN evaluations by final and best Fréchet distance."""
        if not isinstance(results, Mapping) or len(results) < 2:
            raise ValueError(
                "At least two advanced evaluation results are required"
            )

        required = {
            "final_frechet_feature_distance",
            "best_frechet_feature_distance",
        }

        for name, metrics in results.items():
            if not isinstance(metrics, Mapping):
                raise TypeError(
                    f"Advanced evaluation results for '{name}' must be a mapping"
                )

            if not required.issubset(metrics):
                raise ValueError(
                    f"Advanced evaluation results for '{name}' are incomplete"
                )

            for field in required:
                value = metrics[field]

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(
                        f"{field} for '{name}' must be finite and non-negative"
                    )

        return {
            "final_distance": sorted(
                results,
                key=lambda name: results[name][
                    "final_frechet_feature_distance"
                ],
            ),
            "best_distance": sorted(
                results,
                key=lambda name: results[name][
                    "best_frechet_feature_distance"
                ],
            ),
        }
    @staticmethod
    def evaluation_rankings(results):
        """Rank feature-distribution diagnostics independently."""
        if not isinstance(results, Mapping) or len(results) < 2:
            raise ValueError("At least two evaluation results are required")

        required = {
            "final_feature_mean_l2_distance",
            "final_feature_std_l2_distance",
            "final_feature_diversity_ratio",
        }

        for name, metrics in results.items():
            if not isinstance(metrics, Mapping):
                raise TypeError(
                    f"Evaluation results for '{name}' must be a mapping"
                )

            if not required.issubset(metrics):
                raise ValueError(
                    f"Evaluation results for '{name}' are incomplete"
                )

            for field in required:
                value = metrics[field]

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(
                        f"{field} for '{name}' must be finite and non-negative"
                    )

        return {
            "feature_mean_distance": sorted(
                results,
                key=lambda name: results[name][
                    "final_feature_mean_l2_distance"
                ],
            ),
            "feature_std_distance": sorted(
                results,
                key=lambda name: results[name][
                    "final_feature_std_l2_distance"
                ],
            ),
            "diversity_ratio_closeness": sorted(
                results,
                key=lambda name: abs(
                    results[name]["final_feature_diversity_ratio"] - 1.0
                ),
            ),
        }
