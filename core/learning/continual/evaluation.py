"""Evaluation utilities for continual learning."""

from collections.abc import Callable, Iterable, Mapping
import math

import torch
from torch import nn


class ContinualEvaluator:
    """Evaluate task performance and measure continual-learning forgetting."""

    @staticmethod
    def evaluate_task(
        model: nn.Module,
        batches: Iterable[Mapping],
        evaluation_fn: Callable[[nn.Module, Mapping], Mapping[str, float]],
    ) -> dict[str, float]:
        """Evaluate a task without modifying model parameters."""

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")

        if isinstance(batches, (str, bytes, Mapping)):
            raise TypeError("batches must be an iterable of batch mappings.")

        if not callable(evaluation_fn):
            raise TypeError("evaluation_fn must be callable.")

        try:
            parameters = list(model.parameters())
        except Exception as error:
            raise ValueError("Could not inspect model parameters.") from error

        if not parameters:
            raise ValueError("model must contain parameters.")

        model_device = parameters[0].device

        if any(parameter.device != model_device for parameter in parameters):
            raise ValueError("All model parameters must share one device.")

        previous_training_mode = model.training
        model.eval()

        totals: dict[str, float] = {}
        total_samples = 0

        try:
            with torch.no_grad():
                for batch in batches:
                    if not isinstance(batch, Mapping):
                        raise TypeError("Each batch must be a mapping.")

                    metrics = evaluation_fn(model, batch)

                    if not isinstance(metrics, Mapping) or not metrics:
                        raise ValueError(
                            "evaluation_fn must return a non-empty metric mapping."
                        )

                    batch_size = None

                    for value in batch.values():
                        if isinstance(value, torch.Tensor) and value.ndim > 0:
                            batch_size = int(value.shape[0])
                            break

                    if batch_size is None or batch_size <= 0:
                        raise ValueError(
                            "Each batch must contain a non-empty batch tensor."
                        )

                    validated_metrics = {}

                    for name, value in metrics.items():
                        if not isinstance(name, str) or not name:
                            raise ValueError("Metric names must be non-empty strings.")

                        if isinstance(value, bool) or not isinstance(
                            value, (int, float)
                        ):
                            raise TypeError("Metric values must be real numbers.")

                        value = float(value)

                        if not math.isfinite(value):
                            raise ValueError("Metric values must be finite.")

                        validated_metrics[name] = value

                    if totals and set(validated_metrics) != set(totals):
                        raise ValueError(
                            "Every batch must return the same metric names."
                        )

                    for name, value in validated_metrics.items():
                        totals[name] = totals.get(name, 0.0) + value * batch_size

                    total_samples += batch_size

            if total_samples == 0:
                raise ValueError("Cannot evaluate an empty collection of batches.")

            result = {
                name: value / total_samples
                for name, value in totals.items()
            }
            result["samples"] = float(total_samples)
            return result

        finally:
            model.train(previous_training_mode)

    @staticmethod
    def calculate_forgetting(
        history: Mapping[str, Iterable[float]],
        higher_is_better: bool = True,
    ) -> dict[str, float]:
        """Calculate forgetting for each task from its performance history."""

        if not isinstance(history, Mapping):
            raise TypeError("history must be a mapping of task names to scores.")

        if not isinstance(higher_is_better, bool):
            raise TypeError("higher_is_better must be a boolean.")

        if not history:
            raise ValueError("history cannot be empty.")

        forgetting = {}

        for task, scores in history.items():
            if not isinstance(task, str) or not task:
                raise ValueError("Task names must be non-empty strings.")

            if isinstance(scores, (str, bytes, Mapping)):
                raise TypeError("Each task history must be an iterable of scores.")

            try:
                values = list(scores)
            except TypeError as error:
                raise TypeError(
                    "Each task history must be an iterable of scores."
                ) from error

            if len(values) < 2:
                raise ValueError(
                    f"Task '{task}' needs at least two historical scores."
                )

            validated = []

            for score in values:
                if isinstance(score, bool) or not isinstance(score, (int, float)):
                    raise TypeError("Historical scores must be real numbers.")

                score = float(score)

                if not math.isfinite(score):
                    raise ValueError("Historical scores must be finite.")

                validated.append(score)

            previous_best = (
                max(validated[:-1])
                if higher_is_better
                else min(validated[:-1])
            )

            current = validated[-1]

            forgetting[task] = (
                previous_best - current
                if higher_is_better
                else current - previous_best
            )

        return forgetting
