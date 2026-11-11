"""Validated descriptive statistics implemented with NumPy."""

from __future__ import annotations

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _numeric_array(data: ArrayLike, name: str = "data") -> NDArray[np.float64]:
    """Convert non-empty finite numeric input to a float64 NumPy array."""
    try:
        array = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must contain numeric values.") from exc

    if array.ndim == 0 or array.size == 0:
        raise ValueError(f"{name} must contain at least one value.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")

    return array


def _validate_ddof(ddof: int) -> None:
    if isinstance(ddof, bool) or not isinstance(ddof, int):
        raise TypeError("ddof must be an integer.")
    if ddof < 0:
        raise ValueError("ddof cannot be negative.")


def _validate_quantile(q: Real) -> float:
    if isinstance(q, bool) or not isinstance(q, Real):
        raise TypeError("q must be a real number.")
    value = float(q)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("q must be finite and between 0 and 1.")
    return value


def mean(data: ArrayLike, axis: int | tuple[int, ...] | None = None):
    """Return the arithmetic mean."""
    return np.mean(_numeric_array(data), axis=axis)


def median(data: ArrayLike, axis: int | tuple[int, ...] | None = None):
    """Return the median."""
    return np.median(_numeric_array(data), axis=axis)


def variance(
    data: ArrayLike,
    axis: int | tuple[int, ...] | None = None,
    ddof: int = 0,
):
    """Return population (ddof=0) or sample (ddof=1) variance."""
    _validate_ddof(ddof)
    array = _numeric_array(data)

    if axis is None:
        sample_count = array.size
    else:
        try:
            sample_count = int(np.prod([array.shape[a] for a in (
                (axis,) if isinstance(axis, int) else axis
            )]))
        except (IndexError, TypeError) as exc:
            raise ValueError("axis is invalid for the input dimensions.") from exc

    if sample_count <= ddof:
        raise ValueError("ddof must be smaller than the number of observations.")

    return np.var(array, axis=axis, ddof=ddof)


def standard_deviation(
    data: ArrayLike,
    axis: int | tuple[int, ...] | None = None,
    ddof: int = 0,
):
    """Return population or sample standard deviation."""
    result = variance(data, axis=axis, ddof=ddof)
    return np.sqrt(result)


def quantile(
    data: ArrayLike,
    q: Real,
    axis: int | tuple[int, ...] | None = None,
):
    """Return a quantile using NumPy's linear interpolation convention."""
    value = _validate_quantile(q)
    return np.quantile(_numeric_array(data), value, axis=axis, method="linear")


def covariance(
    x: ArrayLike,
    y: ArrayLike | None = None,
    ddof: int = 1,
) -> float:
    """Return sample covariance between two equally sized vectors."""
    _validate_ddof(ddof)
    first = _numeric_array(x, "x").reshape(-1)

    if y is None:
        if first.size <= ddof:
            raise ValueError("ddof must be smaller than the number of observations.")
        return float(np.var(first, ddof=ddof))

    second = _numeric_array(y, "y").reshape(-1)

    if first.size != second.size:
        raise ValueError("x and y must contain the same number of observations.")
    if first.size <= ddof:
        raise ValueError("ddof must be smaller than the number of observations.")

    return float(np.cov(first, second, ddof=ddof)[0, 1])


def correlation(x: ArrayLike, y: ArrayLike) -> float:
    """Return Pearson's correlation coefficient for two vectors."""
    first = _numeric_array(x, "x").reshape(-1)
    second = _numeric_array(y, "y").reshape(-1)

    if first.size != second.size:
        raise ValueError("x and y must contain the same number of observations.")
    if first.size < 2:
        raise ValueError("At least two observations are required.")

    if np.ptp(first) == 0 or np.ptp(second) == 0:
        raise ValueError("Correlation is undefined for constant input.")

    result = float(np.corrcoef(first, second)[0, 1])
    return float(np.clip(result, -1.0, 1.0))


def z_scores(
    data: ArrayLike,
    axis: int | None = None,
    ddof: int = 0,
) -> NDArray[np.float64]:
    """Calculate z-scores; constant groups are mapped to zero."""
    _validate_ddof(ddof)
    array = _numeric_array(data)

    if axis is None:
        count = array.size
    else:
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise TypeError("axis must be an integer or None.")
        if not -array.ndim <= axis < array.ndim:
            raise ValueError("axis is invalid for the input dimensions.")
        count = array.shape[axis]

    if count <= ddof:
        raise ValueError("ddof must be smaller than the number of observations.")

    center = np.mean(array, axis=axis, keepdims=True)
    spread = np.std(array, axis=axis, ddof=ddof, keepdims=True)
    safe_spread = np.where(spread == 0, 1.0, spread)

    return (array - center) / safe_spread
