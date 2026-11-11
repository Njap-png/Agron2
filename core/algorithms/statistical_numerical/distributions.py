"""Probability distributions and information-theoretic functions."""

from __future__ import annotations

import math
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .descriptive import _numeric_array


def _validate_axis(axis: int, ndim: int) -> None:
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError("axis must be an integer.")
    if not -ndim <= axis < ndim:
        raise ValueError("axis is invalid for the input dimensions.")


def _validate_positive(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and greater than zero.")
    return result


def _probabilities(
    data: ArrayLike,
    name: str,
    axis: int,
) -> NDArray[np.float64]:
    array = _numeric_array(data, name)
    _validate_axis(axis, array.ndim)

    if np.any(array < 0):
        raise ValueError(f"{name} cannot contain negative probabilities.")

    totals = np.sum(array, axis=axis, keepdims=True)
    if not np.allclose(totals, 1.0, rtol=1e-7, atol=1e-9):
        raise ValueError(f"{name} must sum to 1 along the selected axis.")

    return array


def normal_pdf(
    x: ArrayLike,
    mean: Real = 0.0,
    std: Real = 1.0,
) -> NDArray[np.float64] | np.float64:
    """Evaluate the normal probability density function."""
    center = float(mean) if isinstance(mean, Real) and not isinstance(mean, bool) else None
    if center is None or not math.isfinite(center):
        raise ValueError("mean must be a finite real number.")

    scale = _validate_positive(std, "std")
    values = _numeric_array(x, "x")
    standardized = (values - center) / scale
    result = np.exp(-0.5 * np.square(standardized))
    result /= scale * math.sqrt(2.0 * math.pi)
    return result


def normal_cdf(
    x: ArrayLike,
    mean: Real = 0.0,
    std: Real = 1.0,
) -> NDArray[np.float64] | np.float64:
    """Evaluate the normal cumulative distribution function."""
    center = float(mean) if isinstance(mean, Real) and not isinstance(mean, bool) else None
    if center is None or not math.isfinite(center):
        raise ValueError("mean must be a finite real number.")

    scale = _validate_positive(std, "std")
    values = _numeric_array(x, "x")
    standardized = (values - center) / (scale * math.sqrt(2.0))
    erf_values = np.fromiter(
        (math.erf(float(value)) for value in standardized.flat),
        dtype=np.float64,
        count=standardized.size,
    ).reshape(standardized.shape)
    return 0.5 * (1.0 + erf_values)


def softmax(
    logits: ArrayLike,
    axis: int = -1,
) -> NDArray[np.float64]:
    """Convert logits to probabilities using a stable softmax."""
    values = _numeric_array(logits, "logits")
    _validate_axis(axis, values.ndim)
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=axis, keepdims=True)


def log_softmax(
    logits: ArrayLike,
    axis: int = -1,
) -> NDArray[np.float64]:
    """Compute log-softmax without first calculating softmax probabilities."""
    values = _numeric_array(logits, "logits")
    _validate_axis(axis, values.ndim)
    maximum = np.max(values, axis=axis, keepdims=True)
    shifted = values - maximum
    log_normalizer = np.log(
        np.sum(np.exp(shifted), axis=axis, keepdims=True)
    )
    return shifted - log_normalizer


def entropy(
    probabilities: ArrayLike,
    axis: int = -1,
    base: Real = math.e,
) -> NDArray[np.float64] | np.float64:
    """Calculate Shannon entropy; zero-probability terms contribute zero."""
    values = _probabilities(probabilities, "probabilities", axis)
    logarithm_base = _validate_positive(base, "base")
    if logarithm_base == 1.0:
        raise ValueError("base cannot equal 1.")

    terms = np.zeros_like(values)
    positive = values > 0
    terms[positive] = values[positive] * np.log(values[positive])
    return -np.sum(terms, axis=axis) / math.log(logarithm_base)


def kl_divergence(
    p: ArrayLike,
    q: ArrayLike,
    axis: int = -1,
    base: Real = math.e,
) -> NDArray[np.float64] | np.float64:
    """Calculate KL divergence D_KL(p || q), in the requested log base."""
    first = _probabilities(p, "p", axis)
    second = _probabilities(q, "q", axis)

    if first.shape != second.shape:
        raise ValueError("p and q must have identical shapes.")

    logarithm_base = _validate_positive(base, "base")
    if logarithm_base == 1.0:
        raise ValueError("base cannot equal 1.")

    positive = first > 0
    impossible = positive & (second == 0)
    safe_second = np.where(second == 0, 1.0, second)

    terms = np.zeros_like(first)
    terms[positive] = (
        first[positive]
        * (np.log(first[positive]) - np.log(safe_second[positive]))
    )

    result = np.sum(terms, axis=axis) / math.log(logarithm_base)

    if np.any(impossible):
        result = np.where(
            np.any(impossible, axis=axis),
            np.inf,
            result,
        )

    return result

def _regularized_incomplete_beta(
    x: float,
    a: float,
    b: float,
) -> float:
    """Evaluate the regularized incomplete beta function."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    def continued_fraction(
        alpha: float,
        beta: float,
        value: float,
    ) -> float:
        max_iterations = 300
        epsilon = 3.0e-14
        tiny = 1.0e-300

        qab = alpha + beta
        qap = alpha + 1.0
        qam = alpha - 1.0

        c = 1.0
        d = 1.0 - qab * value / qap
        if abs(d) < tiny:
            d = tiny
        d = 1.0 / d
        result = d

        for iteration in range(1, max_iterations + 1):
            m2 = 2 * iteration

            coefficient = (
                iteration * (beta - iteration) * value
                / ((qam + m2) * (alpha + m2))
            )
            d = 1.0 + coefficient * d
            if abs(d) < tiny:
                d = tiny
            c = 1.0 + coefficient / c
            if abs(c) < tiny:
                c = tiny
            d = 1.0 / d
            result *= d * c

            coefficient = (
                -(alpha + iteration)
                * (qab + iteration)
                * value
                / ((alpha + m2) * (qap + m2))
            )
            d = 1.0 + coefficient * d
            if abs(d) < tiny:
                d = tiny
            c = 1.0 + coefficient / c
            if abs(c) < tiny:
                c = tiny
            d = 1.0 / d
            delta = d * c
            result *= delta

            if abs(delta - 1.0) < epsilon:
                return result

        raise ArithmeticError(
            "Incomplete beta continued fraction did not converge."
        )

    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_front)

    if x < (a + 1.0) / (a + b + 2.0):
        return front * continued_fraction(a, b, x) / a

    return 1.0 - (
        front * continued_fraction(b, a, 1.0 - x) / b
    )


def _distribution_values(
    data: ArrayLike,
    name: str,
) -> NDArray[np.float64]:
    """Convert finite numeric input while allowing scalar values."""
    try:
        values = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must contain numeric values.") from exc

    if values.size == 0:
        raise ValueError(f"{name} must contain at least one value.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")

    return values

def _validate_degrees_of_freedom(df: Real) -> float:
    """Validate positive finite Student's t degrees of freedom."""
    if isinstance(df, bool) or not isinstance(df, Real):
        raise TypeError("df must be a real number.")

    result = float(df)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("df must be finite and greater than zero.")

    return result


def student_t_pdf(
    x: ArrayLike,
    df: Real,
) -> NDArray[np.float64] | np.float64:
    """Evaluate the Student's t probability density function."""
    degrees = _validate_degrees_of_freedom(df)
    values = _distribution_values(x, "x")

    log_normalizer = (
        math.lgamma((degrees + 1.0) / 2.0)
        - math.lgamma(degrees / 2.0)
        - 0.5 * math.log(degrees * math.pi)
    )

    result = np.exp(
        log_normalizer
        - ((degrees + 1.0) / 2.0)
        * np.log1p(np.square(values) / degrees)
    )
    return result


def student_t_cdf(
    x: ArrayLike,
    df: Real,
) -> NDArray[np.float64] | np.float64:
    """Evaluate the Student's t cumulative distribution function."""
    degrees = _validate_degrees_of_freedom(df)
    values = _distribution_values(x, "x")

    result = np.empty_like(values)

    for index, value in enumerate(values.flat):
        if value == 0.0:
            probability = 0.5
        else:
            beta_argument = degrees / (degrees + float(value) ** 2)
            beta_value = _regularized_incomplete_beta(
                beta_argument,
                degrees / 2.0,
                0.5,
            )
            probability = (
                0.5 * beta_value
                if value < 0.0
                else 1.0 - 0.5 * beta_value
            )

        result.flat[index] = probability

    return result[()] if result.ndim == 0 else result
