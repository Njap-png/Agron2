"""Numerical differentiation using central finite differences."""

from __future__ import annotations

from numbers import Real
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray


DEFAULT_STEP = 1e-5


def _validate_function(function: Callable) -> None:
    if not callable(function):
        raise TypeError("function must be callable.")


def _validate_step(step: Real) -> float:
    if isinstance(step, bool) or not isinstance(step, Real):
        raise TypeError("step must be a real number.")

    value = float(step)

    if not np.isfinite(value) or value <= 0:
        raise ValueError("step must be finite and greater than zero.")

    return value


def _numeric_point(
    point: ArrayLike,
    name: str = "point",
) -> NDArray[np.float64]:
    try:
        values = np.asarray(point, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must contain numeric values.") from exc

    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional vector.")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")

    return values.copy()


def _scalar_output(function: Callable, point: float | NDArray) -> float:
    try:
        result = np.asarray(function(point), dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("function must return a finite numeric scalar.") from exc

    if result.ndim != 0:
        raise ValueError("function must return a scalar value.")

    value = float(result)

    if not np.isfinite(value):
        raise ValueError("function must return a finite numeric scalar.")

    return value


def _vector_output(function: Callable, point: NDArray) -> NDArray[np.float64]:
    try:
        result = np.asarray(function(point.copy()), dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "function must return a finite numeric vector."
        ) from exc

    if result.ndim != 1 or result.size == 0:
        raise ValueError("function must return a non-empty one-dimensional vector.")

    if not np.all(np.isfinite(result)):
        raise ValueError("function output must contain only finite values.")

    return result


def numerical_derivative(
    function: Callable[[float], Real],
    point: Real,
    step: Real = DEFAULT_STEP,
) -> float:
    """Approximate the derivative of a scalar function at a point."""
    _validate_function(function)
    h = _validate_step(step)

    if isinstance(point, bool) or not isinstance(point, Real):
        raise TypeError("point must be a real number.")

    x = float(point)

    if not np.isfinite(x):
        raise ValueError("point must be finite.")

    result = (
        _scalar_output(function, x + h)
        - _scalar_output(function, x - h)
    ) / (2.0 * h)

    if not np.isfinite(result):
        raise ValueError("Numerical derivative is not finite.")

    return float(result)


def numerical_gradient(
    function: Callable[[NDArray[np.float64]], Real],
    point: ArrayLike,
    step: Real = DEFAULT_STEP,
) -> NDArray[np.float64]:
    """Approximate the gradient of a scalar multivariable function."""
    _validate_function(function)
    h = _validate_step(step)
    values = _numeric_point(point)

    gradient = np.empty(values.size, dtype=np.float64)

    for index in range(values.size):
        forward = values.copy()
        backward = values.copy()

        forward[index] += h
        backward[index] -= h

        gradient[index] = (
            _scalar_output(function, forward)
            - _scalar_output(function, backward)
        ) / (2.0 * h)

    if not np.all(np.isfinite(gradient)):
        raise ValueError("Numerical gradient contains non-finite values.")

    return gradient


def numerical_jacobian(
    function: Callable[[NDArray[np.float64]], ArrayLike],
    point: ArrayLike,
    step: Real = DEFAULT_STEP,
) -> NDArray[np.float64]:
    """Approximate the Jacobian matrix of a vector-valued function."""
    _validate_function(function)
    h = _validate_step(step)
    values = _numeric_point(point)

    baseline = _vector_output(function, values)
    jacobian = np.empty(
        (baseline.size, values.size),
        dtype=np.float64,
    )

    for index in range(values.size):
        forward = values.copy()
        backward = values.copy()

        forward[index] += h
        backward[index] -= h

        forward_output = _vector_output(function, forward)
        backward_output = _vector_output(function, backward)

        if forward_output.shape != baseline.shape:
            raise ValueError("function output dimensions must remain consistent.")

        if backward_output.shape != baseline.shape:
            raise ValueError("function output dimensions must remain consistent.")

        jacobian[:, index] = (
            forward_output - backward_output
        ) / (2.0 * h)

    if not np.all(np.isfinite(jacobian)):
        raise ValueError("Numerical Jacobian contains non-finite values.")

    return jacobian
