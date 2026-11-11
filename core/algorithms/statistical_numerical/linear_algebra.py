"""Validated vector and matrix operations implemented with NumPy."""

from __future__ import annotations

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _numeric_array(
    data: ArrayLike,
    name: str,
    dimensions: int,
) -> NDArray[np.float64]:
    """Convert input to a finite float64 array with the required dimensions."""
    try:
        array = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must contain numeric values.") from exc

    if array.ndim != dimensions:
        expected = "a vector" if dimensions == 1 else "a matrix"
        raise ValueError(f"{name} must be {expected}.")

    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")

    return array


def _validate_same_vector_length(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
) -> None:
    if first.size != second.size:
        raise ValueError("Vectors must have the same number of elements.")


def vector_add(first: ArrayLike, second: ArrayLike) -> NDArray[np.float64]:
    """Return the element-wise sum of two equally sized vectors."""
    left = _numeric_array(first, "first", 1)
    right = _numeric_array(second, "second", 1)
    _validate_same_vector_length(left, right)
    return left + right


def vector_subtract(first: ArrayLike, second: ArrayLike) -> NDArray[np.float64]:
    """Return the element-wise difference between two vectors."""
    left = _numeric_array(first, "first", 1)
    right = _numeric_array(second, "second", 1)
    _validate_same_vector_length(left, right)
    return left - right


def dot_product(first: ArrayLike, second: ArrayLike) -> float:
    """Return the dot product of two equally sized vectors."""
    left = _numeric_array(first, "first", 1)
    right = _numeric_array(second, "second", 1)
    _validate_same_vector_length(left, right)
    return float(np.dot(left, right))


def vector_norm(
    vector: ArrayLike,
    ord: Real | None = None,
) -> float:
    """Return a vector norm, using the Euclidean norm by default."""
    values = _numeric_array(vector, "vector", 1)

    if ord is not None:
        if isinstance(ord, bool) or not isinstance(ord, Real):
            raise TypeError("ord must be a real number or None.")
        if np.isnan(float(ord)):
            raise ValueError("ord cannot be NaN.")

    with np.errstate(over="ignore", invalid="ignore"):
        result = float(np.linalg.norm(values, ord=ord))

    if not np.isfinite(result):
        raise ValueError("The vector norm is not finite.")

    return result


def matrix_multiply(first: ArrayLike, second: ArrayLike) -> NDArray[np.float64]:
    """Return the matrix product of two compatible matrices."""
    left = _numeric_array(first, "first", 2)
    right = _numeric_array(second, "second", 2)

    if left.shape[1] != right.shape[0]:
        raise ValueError("Matrix dimensions are incompatible for multiplication.")

    with np.errstate(over="ignore", invalid="ignore"):
        result = left @ right

    if not np.all(np.isfinite(result)):
        raise ValueError("Matrix multiplication produced non-finite values.")

    return result


def matrix_transpose(matrix: ArrayLike) -> NDArray[np.float64]:
    """Return the transpose of a matrix."""
    values = _numeric_array(matrix, "matrix", 2)
    return values.T.copy()


def _square_matrix(matrix: ArrayLike) -> NDArray[np.float64]:
    """Validate and return a square matrix."""
    values = _numeric_array(matrix, "matrix", 2)

    if values.shape[0] != values.shape[1]:
        raise ValueError("Matrix must be square.")

    return values


def matrix_determinant(matrix: ArrayLike) -> float:
    """Return the determinant of a square matrix."""
    values = _square_matrix(matrix)

    with np.errstate(over="ignore", invalid="ignore"):
        result = float(np.linalg.det(values))

    if not np.isfinite(result):
        raise ValueError("The determinant is not finite.")

    return result


def matrix_inverse(matrix: ArrayLike) -> NDArray[np.float64]:
    """Return the inverse of a nonsingular square matrix."""
    values = _square_matrix(matrix)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = np.linalg.inv(values)

    if not np.all(np.isfinite(result)):
        raise ValueError("Matrix inversion produced non-finite values.")

    return result


def solve_linear_system(
    coefficients: ArrayLike,
    constants: ArrayLike,
) -> NDArray[np.float64]:
    """Solve a square linear system A x = b."""
    matrix = _square_matrix(coefficients)
    vector = _numeric_array(constants, "constants", 1)

    if matrix.shape[0] != vector.size:
        raise ValueError(
            "The number of constants must match the matrix dimension."
        )

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        solution = np.linalg.solve(matrix, vector)

    if not np.all(np.isfinite(solution)):
        raise ValueError("Solving the system produced non-finite values.")

    return solution
