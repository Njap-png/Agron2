"""Numerically safe data scaling utilities."""

from __future__ import annotations

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .descriptive import _numeric_array


def _validate_axis(axis: int | None, ndim: int) -> None:
    if axis is None:
        return
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError("axis must be an integer or None.")
    if not -ndim <= axis < ndim:
        raise ValueError("axis is invalid for the input dimensions.")


def standardize(
    data: ArrayLike,
    axis: int | None = 0,
    ddof: int = 0,
) -> NDArray[np.float64]:
    """Center data and divide by its standard deviation.

    Constant groups produce zeros instead of NaN or infinity.
    """
    array = _numeric_array(data)
    _validate_axis(axis, array.ndim)

    if isinstance(ddof, bool) or not isinstance(ddof, int):
        raise TypeError("ddof must be an integer.")
    if ddof < 0:
        raise ValueError("ddof cannot be negative.")

    count = array.size if axis is None else array.shape[axis]
    if count <= ddof:
        raise ValueError("ddof must be smaller than the number of observations.")

    center = np.mean(array, axis=axis, keepdims=True)
    spread = np.std(array, axis=axis, ddof=ddof, keepdims=True)
    safe_spread = np.where(spread == 0, 1.0, spread)

    return (array - center) / safe_spread


def minmax_scale(
    data: ArrayLike,
    feature_range: tuple[Real, Real] = (0.0, 1.0),
    axis: int | None = 0,
) -> NDArray[np.float64]:
    """Scale values into a requested range along an axis.

    Constant groups map to the lower endpoint of the requested range.
    """
    array = _numeric_array(data)
    _validate_axis(axis, array.ndim)

    if not isinstance(feature_range, (tuple, list)) or len(feature_range) != 2:
        raise TypeError("feature_range must contain exactly two real numbers.")

    lower, upper = feature_range
    if (
        isinstance(lower, bool) or not isinstance(lower, Real)
        or isinstance(upper, bool) or not isinstance(upper, Real)
    ):
        raise TypeError("feature_range endpoints must be real numbers.")

    lower, upper = float(lower), float(upper)
    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError("feature_range endpoints must be finite.")
    if lower >= upper:
        raise ValueError("feature_range lower endpoint must be below upper endpoint.")

    minimum = np.min(array, axis=axis, keepdims=True)
    maximum = np.max(array, axis=axis, keepdims=True)
    span = maximum - minimum
    safe_span = np.where(span == 0, 1.0, span)

    scaled = (array - minimum) / safe_span
    return scaled * (upper - lower) + lower
