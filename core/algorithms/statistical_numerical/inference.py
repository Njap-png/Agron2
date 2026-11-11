"""Statistical inference utilities implemented with NumPy and the standard library."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike

from .descriptive import _numeric_array
from .distributions import student_t_cdf


@dataclass(frozen=True)
class ConfidenceInterval:
    """Immutable estimate and confidence interval."""

    estimate: float
    lower: float
    upper: float
    confidence_level: float
    standard_error: float


@dataclass(frozen=True)
class HypothesisTestResult:
    """Immutable result of a statistical hypothesis test."""

    statistic: float
    p_value: float
    alpha: float
    reject_null: bool
    alternative: str


def _validate_probability(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")

    result = float(value)

    if not math.isfinite(result) or not 0.0 < result < 1.0:
        raise ValueError(f"{name} must be finite and strictly between 0 and 1.")

    return result


def _validate_finite_real(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")

    result = float(value)

    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")

    return result


def _validate_positive(value: Real, name: str) -> float:
    result = _validate_finite_real(value, name)

    if result <= 0.0:
        raise ValueError(f"{name} must be greater than zero.")

    return result


def _validate_alternative(alternative: str) -> str:
    if not isinstance(alternative, str):
        raise TypeError("alternative must be a string.")

    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError(
            "alternative must be 'two-sided', 'less', or 'greater'."
        )

    return alternative


def _normal_p_value(statistic: float, alternative: str) -> float:
    """Calculate a normal-theory p-value with stable tail probabilities."""
    if alternative == "two-sided":
        result = math.erfc(abs(statistic) / math.sqrt(2.0))
    elif alternative == "less":
        result = 0.5 * math.erfc(-statistic / math.sqrt(2.0))
    else:
        result = 0.5 * math.erfc(statistic / math.sqrt(2.0))

    return float(min(1.0, max(0.0, result)))


def mean_confidence_interval(
    data: ArrayLike,
    population_std: Real,
    confidence_level: Real = 0.95,
) -> ConfidenceInterval:
    """Calculate a two-sided confidence interval for a mean.

    The population standard deviation must be known. The interval uses
    the standard normal distribution.
    """
    sample = _numeric_array(data, "data").reshape(-1)
    sigma = _validate_positive(population_std, "population_std")
    confidence = _validate_probability(confidence_level, "confidence_level")

    sample_size = sample.size
    estimate = float(np.mean(sample))
    standard_error = sigma / math.sqrt(sample_size)

    alpha = 1.0 - confidence
    critical_value = -NormalDist().inv_cdf(alpha / 2.0)
    margin = critical_value * standard_error

    return ConfidenceInterval(
        estimate=estimate,
        lower=estimate - margin,
        upper=estimate + margin,
        confidence_level=confidence,
        standard_error=standard_error,
    )


def proportion_confidence_interval(
    successes: Integral,
    trials: Integral,
    confidence_level: Real = 0.95,
) -> ConfidenceInterval:
    """Calculate a two-sided Wilson score confidence interval for a proportion."""
    if isinstance(successes, bool) or not isinstance(successes, Integral):
        raise TypeError("successes must be an integer.")

    if isinstance(trials, bool) or not isinstance(trials, Integral):
        raise TypeError("trials must be an integer.")

    if trials <= 0:
        raise ValueError("trials must be greater than zero.")

    if successes < 0 or successes > trials:
        raise ValueError("successes must be between zero and trials.")

    confidence = _validate_probability(confidence_level, "confidence_level")

    n = int(trials)
    estimate = int(successes) / n
    standard_error = math.sqrt(estimate * (1.0 - estimate) / n)

    alpha = 1.0 - confidence
    z = -NormalDist().inv_cdf(alpha / 2.0)
    z_squared = z * z

    denominator = 1.0 + z_squared / n
    center = (estimate + z_squared / (2.0 * n)) / denominator

    margin = (
        z
        * math.sqrt(
            estimate * (1.0 - estimate) / n
            + z_squared / (4.0 * n * n)
        )
        / denominator
    )

    return ConfidenceInterval(
        estimate=estimate,
        lower=max(0.0, center - margin),
        upper=min(1.0, center + margin),
        confidence_level=confidence,
        standard_error=standard_error,
    )


def one_sample_z_test(
    data: ArrayLike,
    population_std: Real,
    hypothesized_mean: Real,
    alpha: Real = 0.05,
    alternative: str = "two-sided",
) -> HypothesisTestResult:
    """Perform a one-sample z-test when population standard deviation is known."""
    sample = _numeric_array(data, "data").reshape(-1)
    sigma = _validate_positive(population_std, "population_std")
    null_mean = _validate_finite_real(hypothesized_mean, "hypothesized_mean")
    significance = _validate_probability(alpha, "alpha")
    direction = _validate_alternative(alternative)

    estimate = float(np.mean(sample))
    standard_error = sigma / math.sqrt(sample.size)
    statistic = (estimate - null_mean) / standard_error

    if not math.isfinite(statistic):
        raise ValueError("The test statistic is not finite.")

    p_value = _normal_p_value(statistic, direction)

    return HypothesisTestResult(
        statistic=statistic,
        p_value=p_value,
        alpha=significance,
        reject_null=p_value < significance,
        alternative=direction,
    )


def one_proportion_z_test(
    successes: Integral,
    trials: Integral,
    hypothesized_proportion: Real,
    alpha: Real = 0.05,
    alternative: str = "two-sided",
) -> HypothesisTestResult:
    """Perform a one-sample z-test for a population proportion."""
    if isinstance(successes, bool) or not isinstance(successes, Integral):
        raise TypeError("successes must be an integer.")

    if isinstance(trials, bool) or not isinstance(trials, Integral):
        raise TypeError("trials must be an integer.")

    if trials <= 0:
        raise ValueError("trials must be greater than zero.")

    if successes < 0 or successes > trials:
        raise ValueError("successes must be between zero and trials.")

    null_proportion = _validate_probability(
        hypothesized_proportion, "hypothesized_proportion"
    )
    significance = _validate_probability(alpha, "alpha")
    direction = _validate_alternative(alternative)

    n = int(trials)
    estimate = int(successes) / n
    standard_error = math.sqrt(null_proportion * (1.0 - null_proportion) / n)
    statistic = (estimate - null_proportion) / standard_error
    p_value = _normal_p_value(statistic, direction)

    return HypothesisTestResult(
        statistic=statistic,
        p_value=p_value,
        alpha=significance,
        reject_null=p_value < significance,
        alternative=direction,
    )

from .distributions import student_t_cdf


def _sample_for_t_test(data: ArrayLike, name: str) -> np.ndarray:
    """Validate a sample used by a t-test."""
    sample = _numeric_array(data, name).reshape(-1)

    if sample.size < 2:
        raise ValueError(f"{name} must contain at least two observations.")

    return sample


def _student_t_p_value(
    statistic: float,
    degrees_of_freedom: float,
    alternative: str,
) -> float:
    """Calculate a Student's t-test p-value."""
    if math.isinf(statistic):
        if alternative == "two-sided":
            return 0.0
        if alternative == "greater":
            return 0.0 if statistic > 0.0 else 1.0
        return 0.0 if statistic < 0.0 else 1.0

    cumulative = float(student_t_cdf(statistic, degrees_of_freedom))

    if alternative == "two-sided":
        result = 2.0 * min(cumulative, 1.0 - cumulative)
    elif alternative == "less":
        result = cumulative
    else:
        result = 1.0 - cumulative

    return float(min(1.0, max(0.0, result)))


def _build_t_test_result(
    statistic: float,
    degrees_of_freedom: float,
    significance: float,
    direction: str,
) -> HypothesisTestResult:
    """Build a consistent result for a Student's t-test."""
    p_value = _student_t_p_value(
        statistic,
        degrees_of_freedom,
        direction,
    )

    return HypothesisTestResult(
        statistic=float(statistic),
        p_value=p_value,
        alpha=significance,
        reject_null=p_value < significance,
        alternative=direction,
    )


def one_sample_t_test(
    data: ArrayLike,
    hypothesized_mean: Real,
    alpha: Real = 0.05,
    alternative: str = "two-sided",
) -> HypothesisTestResult:
    """Perform a one-sample t-test with unknown population variance."""
    sample = _sample_for_t_test(data, "data")
    null_mean = _validate_finite_real(
        hypothesized_mean,
        "hypothesized_mean",
    )
    significance = _validate_probability(alpha, "alpha")
    direction = _validate_alternative(alternative)

    sample_mean = float(np.mean(sample))
    sample_std = float(np.std(sample, ddof=1))
    standard_error = sample_std / math.sqrt(sample.size)
    difference = sample_mean - null_mean

    if standard_error == 0.0:
        statistic = 0.0 if difference == 0.0 else math.copysign(
            math.inf,
            difference,
        )
    else:
        statistic = difference / standard_error

    return _build_t_test_result(
        statistic,
        float(sample.size - 1),
        significance,
        direction,
    )


def independent_t_test(
    first: ArrayLike,
    second: ArrayLike,
    alpha: Real = 0.05,
    alternative: str = "two-sided",
) -> HypothesisTestResult:
    """Perform an independent two-sample t-test assuming equal variances."""
    sample_a = _sample_for_t_test(first, "first")
    sample_b = _sample_for_t_test(second, "second")
    significance = _validate_probability(alpha, "alpha")
    direction = _validate_alternative(alternative)

    size_a = sample_a.size
    size_b = sample_b.size
    variance_a = float(np.var(sample_a, ddof=1))
    variance_b = float(np.var(sample_b, ddof=1))

    degrees = float(size_a + size_b - 2)
    pooled_variance = (
        (size_a - 1) * variance_a + (size_b - 1) * variance_b
    ) / degrees

    standard_error = math.sqrt(
        pooled_variance * (1.0 / size_a + 1.0 / size_b)
    )
    difference = float(np.mean(sample_a) - np.mean(sample_b))

    if standard_error == 0.0:
        statistic = 0.0 if difference == 0.0 else math.copysign(
            math.inf,
            difference,
        )
    else:
        statistic = difference / standard_error

    return _build_t_test_result(
        statistic,
        degrees,
        significance,
        direction,
    )


def welch_t_test(
    first: ArrayLike,
    second: ArrayLike,
    alpha: Real = 0.05,
    alternative: str = "two-sided",
) -> HypothesisTestResult:
    """Perform Welch's independent two-sample t-test."""
    sample_a = _sample_for_t_test(first, "first")
    sample_b = _sample_for_t_test(second, "second")
    significance = _validate_probability(alpha, "alpha")
    direction = _validate_alternative(alternative)

    size_a = sample_a.size
    size_b = sample_b.size
    variance_a = float(np.var(sample_a, ddof=1))
    variance_b = float(np.var(sample_b, ddof=1))

    component_a = variance_a / size_a
    component_b = variance_b / size_b
    variance_sum = component_a + component_b

    difference = float(np.mean(sample_a) - np.mean(sample_b))
    standard_error = math.sqrt(variance_sum)

    if variance_sum == 0.0:
        statistic = 0.0 if difference == 0.0 else math.copysign(
            math.inf,
            difference,
        )
        degrees = float(size_a + size_b - 2)
    else:
        statistic = difference / standard_error
        degrees = variance_sum**2 / (
            component_a**2 / (size_a - 1)
            + component_b**2 / (size_b - 1)
        )

    return _build_t_test_result(
        statistic,
        degrees,
        significance,
        direction,
    )


def paired_t_test(
    first: ArrayLike,
    second: ArrayLike,
    alpha: Real = 0.05,
    alternative: str = "two-sided",
) -> HypothesisTestResult:
    """Perform a paired t-test using pairwise differences."""
    sample_a = _sample_for_t_test(first, "first")
    sample_b = _sample_for_t_test(second, "second")

    if sample_a.size != sample_b.size:
        raise ValueError("Paired samples must have the same number of observations.")

    significance = _validate_probability(alpha, "alpha")
    direction = _validate_alternative(alternative)

    differences = sample_a - sample_b
    difference_mean = float(np.mean(differences))
    difference_std = float(np.std(differences, ddof=1))
    standard_error = difference_std / math.sqrt(differences.size)

    if standard_error == 0.0:
        statistic = (
            0.0
            if difference_mean == 0.0
            else math.copysign(math.inf, difference_mean)
        )
    else:
        statistic = difference_mean / standard_error

    return _build_t_test_result(
        statistic,
        float(differences.size - 1),
        significance,
        direction,
    )

