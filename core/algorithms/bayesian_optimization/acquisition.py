"""Acquisition functions for Bayesian optimization."""

from __future__ import annotations

import math
from numbers import Real

import numpy as np


def _validate_predictions(
    means: object,
    standard_deviations: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate predictive means and standard deviations."""
    try:
        normalized_means = np.asarray(means, dtype=np.float64)
        normalized_std = np.asarray(
            standard_deviations,
            dtype=np.float64,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("Predictions must contain numeric values.") from exc

    if normalized_means.ndim != 1 or normalized_std.ndim != 1:
        raise ValueError("Predictions must be one-dimensional arrays.")

    if normalized_means.shape != normalized_std.shape:
        raise ValueError(
            "Means and standard deviations must have matching shapes."
        )

    if normalized_means.size == 0:
        raise ValueError("Predictions must not be empty.")

    if not np.all(np.isfinite(normalized_means)):
        raise ValueError("Means must contain only finite values.")

    if not np.all(np.isfinite(normalized_std)):
        raise ValueError(
            "Standard deviations must contain only finite values."
        )

    if np.any(normalized_std < 0.0):
        raise ValueError(
            "Standard deviations must be non-negative."
        )

    return normalized_means, normalized_std


def _validate_non_negative(value: object, name: str) -> float:
    """Validate a finite, non-negative real number."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Real, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number.")

    normalized = float(value)

    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite.")

    if normalized < 0.0:
        raise ValueError(f"{name} must be non-negative.")

    return normalized


def _validate_best_value(value: object) -> float:
    """Validate the best observed objective value."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Real, np.integer, np.floating)
    ):
        raise TypeError("best_value must be a real number.")

    normalized = float(value)

    if not math.isfinite(normalized):
        raise ValueError("best_value must be finite.")

    return normalized


def expected_improvement(
    means: object,
    standard_deviations: object,
    best_value: float,
    exploration: float = 0.01,
    maximize: bool = False,
) -> np.ndarray:
    """Calculate Expected Improvement for candidate predictions.

    Higher scores indicate more promising candidates.
    """
    normalized_means, normalized_std = _validate_predictions(
        means,
        standard_deviations,
    )
    best = _validate_best_value(best_value)
    xi = _validate_non_negative(exploration, "exploration")

    if not isinstance(maximize, (bool, np.bool_)):
        raise TypeError("maximize must be a boolean.")

    if maximize:
        improvement = normalized_means - best - xi
    else:
        improvement = best - normalized_means - xi

    result = np.maximum(improvement, 0.0)
    uncertain = normalized_std > 0.0

    if np.any(uncertain):
        z_scores = (
            improvement[uncertain] / normalized_std[uncertain]
        )

        cdf = np.fromiter(
            (
                0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))
                for z in z_scores
            ),
            dtype=np.float64,
            count=z_scores.size,
        )

        pdf = np.exp(-0.5 * z_scores * z_scores) / math.sqrt(
            2.0 * math.pi
        )

        result[uncertain] = (
            improvement[uncertain] * cdf
            + normalized_std[uncertain] * pdf
        )

    if not np.all(np.isfinite(result)):
        raise FloatingPointError(
            "Expected Improvement produced non-finite scores."
        )

    return result


def upper_confidence_bound(
    means: object,
    standard_deviations: object,
    beta: float = 2.0,
) -> np.ndarray:
    """Calculate the Upper Confidence Bound.

    Appropriate for maximization. Higher scores are preferred.
    """
    normalized_means, normalized_std = _validate_predictions(
        means,
        standard_deviations,
    )
    exploration_weight = _validate_non_negative(beta, "beta")

    with np.errstate(over="ignore", invalid="ignore"):
        scores = (
            normalized_means
            + exploration_weight * normalized_std
        )

    if not np.all(np.isfinite(scores)):
        raise FloatingPointError(
            "Upper Confidence Bound produced non-finite scores."
        )

    return scores


def lower_confidence_bound(
    means: object,
    standard_deviations: object,
    beta: float = 2.0,
) -> np.ndarray:
    """Calculate the Lower Confidence Bound.

    Appropriate for minimization. Lower scores are preferred.
    """
    normalized_means, normalized_std = _validate_predictions(
        means,
        standard_deviations,
    )
    exploration_weight = _validate_non_negative(beta, "beta")

    with np.errstate(over="ignore", invalid="ignore"):
        scores = (
            normalized_means
            - exploration_weight * normalized_std
        )

    if not np.all(np.isfinite(scores)):
        raise FloatingPointError(
            "Lower Confidence Bound produced non-finite scores."
        )

    return scores


__all__ = [
    "expected_improvement",
    "upper_confidence_bound",
    "lower_confidence_bound",
]
