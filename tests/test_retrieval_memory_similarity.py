import math

import pytest

from core.algorithms.retrieval_memory.similarity import (
    cosine_similarity,
    dot_product,
    euclidean_distance,
)


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ((1, 0), (1, 0), 1.0),
        ((1, 0), (0, 1), 0.0),
        ((1, 0), (-1, 0), -1.0),
        ((1, 2), (1, 2), 1.0),
        ((1, 2), (-1, -2), -1.0),
    ],
)
def test_cosine_similarity_known_values(first, second, expected):
    assert cosine_similarity(first, second) == pytest.approx(expected)


def test_cosine_similarity_is_symmetric():
    first = (0.2, 0.5, 0.8)
    second = (0.9, 0.1, 0.3)

    assert cosine_similarity(first, second) == pytest.approx(
        cosine_similarity(second, first)
    )


def test_cosine_similarity_is_scale_invariant():
    first = (1, 2, 3)
    second = (2, 4, 6)

    assert cosine_similarity(first, second) == pytest.approx(1.0)


def test_cosine_similarity_zero_vector_returns_zero():
    assert cosine_similarity((0, 0), (1, 2)) == 0.0
    assert cosine_similarity((1, 2), (0, 0)) == 0.0
    assert cosine_similarity((0, 0), (0, 0)) == 0.0


def test_cosine_similarity_stays_within_valid_range():
    similarity = cosine_similarity(
        (0.123, 0.456, 0.789),
        (0.987, 0.654, 0.321),
    )

    assert -1.0 <= similarity <= 1.0


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ((1, 2), (3, 4), 11.0),
        ((1, 0), (0, 1), 0.0),
        ((-1, 2), (3, -4), -11.0),
        ((0, 0), (5, 6), 0.0),
    ],
)
def test_dot_product_known_values(first, second, expected):
    assert dot_product(first, second) == pytest.approx(expected)


def test_dot_product_is_symmetric():
    assert dot_product((1, 2, 3), (4, 5, 6)) == dot_product(
        (4, 5, 6), (1, 2, 3)
    )


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ((0, 0), (3, 4), 5.0),
        ((1, 2), (1, 2), 0.0),
        ((1, 1), (-1, -1), math.sqrt(8)),
        ((0, 0, 0), (1, 2, 2), 3.0),
    ],
)
def test_euclidean_distance_known_values(first, second, expected):
    assert euclidean_distance(first, second) == pytest.approx(expected)


def test_euclidean_distance_is_symmetric():
    first = (1, 2, 3)
    second = (4, 5, 6)

    assert euclidean_distance(first, second) == pytest.approx(
        euclidean_distance(second, first)
    )


def test_euclidean_distance_obeys_triangle_inequality():
    first = (0, 0)
    middle = (3, 0)
    last = (3, 4)

    direct = euclidean_distance(first, last)
    indirect = (
        euclidean_distance(first, middle)
        + euclidean_distance(middle, last)
    )

    assert direct <= indirect


@pytest.mark.parametrize(
    "function",
    [cosine_similarity, dot_product, euclidean_distance],
)
@pytest.mark.parametrize(
    "first,second",
    [
        ((), (1,)),
        ((1,), (1, 2)),
    ],
)
def test_similarity_functions_reject_invalid_dimensions(
    function, first, second
):
    with pytest.raises(ValueError):
        function(first, second)


@pytest.mark.parametrize(
    "invalid",
    [
        "invalid",
        123,
        None,
    ],
)
@pytest.mark.parametrize(
    "function",
    [cosine_similarity, dot_product, euclidean_distance],
)
def test_similarity_functions_reject_invalid_vector_types(
    function, invalid
):
    with pytest.raises(TypeError):
        function(invalid, (1, 2))


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
@pytest.mark.parametrize(
    "function",
    [cosine_similarity, dot_product, euclidean_distance],
)
def test_similarity_functions_reject_non_finite_values(function, value):
    with pytest.raises(ValueError):
        function((value, 1), (1, 2))


@pytest.mark.parametrize(
    "function",
    [cosine_similarity, dot_product, euclidean_distance],
)
def test_similarity_functions_reject_boolean_values(function):
    with pytest.raises(TypeError):
        function((True, 1), (1, 2))


def test_similarity_functions_accept_integer_vectors():
    assert cosine_similarity((1, 0), (1, 0)) == pytest.approx(1.0)
    assert dot_product((1, 2), (3, 4)) == 11.0
    assert euclidean_distance((0, 0), (3, 4)) == 5.0


def test_similarity_functions_accept_large_finite_components():
    result = cosine_similarity(
        (1e200, 0.0),
        (1e200, 0.0),
    )

    assert result == pytest.approx(1.0)


def test_dot_product_rejects_overflowing_result():
    with pytest.raises(ValueError):
        dot_product((1e308,), (1e308,))


def test_euclidean_distance_rejects_overflowing_result():
    with pytest.raises(ValueError):
        euclidean_distance((1e308,), (-1e308,))
