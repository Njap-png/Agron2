"""Numerical integration methods."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Callable

import numpy as np


DEFAULT_INTERVALS = 1000


def _validate_function(function: Callable) -> None:
    if not callable(function):
        raise TypeError("function must be callable.")


def _validate_bounds(a: Real, b: Real) -> tuple[float, float]:
    if (
        isinstance(a, bool)
        or isinstance(b, bool)
        or not isinstance(a, Real)
        or not isinstance(b, Real)
    ):
        raise TypeError("Integration bounds must be real numbers.")

    lower = float(a)
    upper = float(b)

    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError("Integration bounds must be finite.")

    return lower, upper


def _validate_intervals(intervals: Integral) -> int:
    if isinstance(intervals, bool) or not isinstance(intervals, Integral):
        raise TypeError("intervals must be an integer.")

    count = int(intervals)

    if count <= 0:
        raise ValueError("intervals must be greater than zero.")

    return count


def _evaluate(function: Callable, point: float) -> float:
    try:
        result = np.asarray(function(point), dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "function must return a finite numeric scalar."
        ) from exc

    if result.ndim != 0:
        raise ValueError("function must return a scalar value.")

    value = float(result)

    if not np.isfinite(value):
        raise ValueError("function must return a finite numeric scalar.")

    return value


def trapezoidal_rule(
    function: Callable[[float], Real],
    a: Real,
    b: Real,
    intervals: Integral = DEFAULT_INTERVALS,
) -> float:
    """Approximate a definite integral using the trapezoidal rule."""
    _validate_function(function)
    lower, upper = _validate_bounds(a, b)
    count = _validate_intervals(intervals)

    if lower == upper:
        return 0.0

    step = (upper - lower) / count
    total = (
        _evaluate(function, lower)
        + _evaluate(function, upper)
    ) / 2.0

    for index in range(1, count):
        point = lower + index * step
        total += _evaluate(function, point)

    result = total * step

    if not np.isfinite(result):
        raise ValueError("Numerical integration produced a non-finite result.")

    return float(result)


def simpson_rule(
    function: Callable[[float], Real],
    a: Real,
    b: Real,
    intervals: Integral = DEFAULT_INTERVALS,
) -> float:
    """Approximate a definite integral using composite Simpson's 1/3 rule."""
    _validate_function(function)
    lower, upper = _validate_bounds(a, b)
    count = _validate_intervals(intervals)

    if count % 2 != 0:
        raise ValueError("Simpson's rule requires an even interval count.")

    if lower == upper:
        return 0.0

    step = (upper - lower) / count
    total = (
        _evaluate(function, lower)
        + _evaluate(function, upper)
    )

    for index in range(1, count):
        point = lower + index * step
        weight = 4.0 if index % 2 == 1 else 2.0
        total += weight * _evaluate(function, point)

    result = (step / 3.0) * total

    if not np.isfinite(result):
        raise ValueError("Numerical integration produced a non-finite result.")

    return float(result)
