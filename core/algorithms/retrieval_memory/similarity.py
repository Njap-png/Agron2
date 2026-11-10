"""Numerical similarity and distance functions for memory embeddings."""

from __future__ import annotations

from math import fsum, hypot, isfinite
from numbers import Real
from collections.abc import Sequence


def _validate_vector(vector: object, label: str) -> tuple[float, ...]:
    if not isinstance(vector, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple.")

    if not vector:
        raise ValueError(f"{label} cannot be empty.")

    values = []

    for index, value in enumerate(vector):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(
                f"{label}[{index}] must be a real number."
            )

        try:
            normalized = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(
                f"{label}[{index}] cannot be represented as a finite float."
            ) from exc

        if not isfinite(normalized):
            raise ValueError(
                f"{label}[{index}] must be finite."
            )

        values.append(normalized)

    return tuple(values)


def _validate_pair(
    first: object,
    second: object,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    left = _validate_vector(first, "first vector")
    right = _validate_vector(second, "second vector")

    if len(left) != len(right):
        raise ValueError(
            "Vectors must have the same number of dimensions."
        )

    return left, right


def dot_product(
    first: Sequence[Real],
    second: Sequence[Real],
) -> float:
    """Calculate the dot product of two equally sized vectors."""
    left, right = _validate_pair(first, second)

    try:
        result = fsum(a * b for a, b in zip(left, right))
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            "Dot product produced a non-finite result."
        ) from exc

    if not isfinite(result):
        raise ValueError("Dot product produced a non-finite result.")

    return result


def cosine_similarity(
    first: Sequence[Real],
    second: Sequence[Real],
) -> float:
    """Calculate cosine similarity in the range [-1, 1].

    A zero vector has similarity 0.0 because its direction is undefined.
    """
    left, right = _validate_pair(first, second)

    left_norm = hypot(*left)
    right_norm = hypot(*right)

    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0

    normalized_left = (value / left_norm for value in left)
    normalized_right = (value / right_norm for value in right)

    similarity = fsum(
        a * b
        for a, b in zip(normalized_left, normalized_right)
    )

    return max(-1.0, min(1.0, similarity))


def euclidean_distance(
    first: Sequence[Real],
    second: Sequence[Real],
) -> float:
    """Calculate the Euclidean distance between two vectors."""
    left, right = _validate_pair(first, second)

    distance = hypot(*(a - b for a, b in zip(left, right)))

    if not isfinite(distance):
        raise ValueError("Euclidean distance is non-finite.")

    return distance
