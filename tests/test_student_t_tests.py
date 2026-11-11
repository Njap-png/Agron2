import math

import numpy as np
import pytest

from core.algorithms.statistical_numerical.inference import (
    one_sample_t_test,
    independent_t_test,
    welch_t_test,
    paired_t_test,
)


def test_one_sample_t_test_known_result():
    result = one_sample_t_test([2, 4, 6, 8, 10], 6)

    assert result.statistic == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)
    assert result.reject_null is False


def test_one_sample_t_test_detects_difference():
    result = one_sample_t_test([5, 6, 7, 8, 9], 3)

    assert result.statistic > 0
    assert result.p_value < 0.05
    assert result.reject_null is True


@pytest.mark.parametrize(
    ("alternative", "expected_reject"),
    [
        ("greater", True),
        ("less", False),
        ("two-sided", True),
    ],
)
def test_one_sample_t_test_alternatives(alternative, expected_reject):
    result = one_sample_t_test(
        [10, 11, 12, 13, 14],
        5,
        alternative=alternative,
    )

    assert result.reject_null is expected_reject


def test_independent_t_test_equal_samples():
    result = independent_t_test(
        [2, 4, 6, 8, 10],
        [1, 3, 5, 7, 9],
    )

    assert result.statistic == pytest.approx(0.5)
    assert 0.0 < result.p_value < 1.0


def test_independent_t_test_detects_difference():
    result = independent_t_test(
        [10, 11, 12, 13, 14],
        [1, 2, 3, 4, 5],
    )

    assert result.statistic > 0
    assert result.p_value < 0.05
    assert result.reject_null is True


def test_welch_t_test_handles_unequal_variances():
    result = welch_t_test(
        [10, 11, 12, 13, 14],
        [1, 2, 3, 4, 5, 6],
    )

    assert math.isfinite(result.statistic)
    assert 0.0 <= result.p_value <= 1.0


def test_welch_t_test_supports_fractional_degrees_of_freedom():
    result = welch_t_test(
        [1, 2, 3, 4],
        [2, 4, 8, 16, 32],
    )

    assert math.isfinite(result.statistic)
    assert 0.0 <= result.p_value <= 1.0


def test_paired_t_test_detects_difference():
    result = paired_t_test(
        [10, 12, 14, 16, 18],
        [1, 2, 3, 4, 5],
    )

    assert result.statistic > 0
    assert result.p_value < 0.05
    assert result.reject_null is True


def test_paired_t_test_uses_pairwise_differences():
    result = paired_t_test(
        [3, 5, 7, 9],
        [2, 4, 6, 8],
    )

    assert result.statistic == pytest.approx(math.inf)


@pytest.mark.parametrize(
    "function",
    [
        lambda: one_sample_t_test([1], 0),
        lambda: one_sample_t_test([], 0),
        lambda: independent_t_test([1], [2, 3]),
        lambda: independent_t_test([1, 2], []),
        lambda: welch_t_test([1], [2, 3]),
        lambda: paired_t_test([1, 2], [1]),
        lambda: paired_t_test([], []),
    ],
)
def test_t_tests_reject_invalid_samples(function):
    with pytest.raises((ValueError, TypeError)):
        function()


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.1, float("nan")])
def test_one_sample_t_test_rejects_invalid_alpha(alpha):
    with pytest.raises((ValueError, TypeError)):
        one_sample_t_test([1, 2, 3], 2, alpha=alpha)


def test_t_tests_reject_non_finite_data():
    with pytest.raises(ValueError):
        one_sample_t_test([1, float("nan"), 3], 2)

    with pytest.raises(ValueError):
        independent_t_test([1, 2], [3, float("inf")])

    with pytest.raises(ValueError):
        welch_t_test([1, 2], [3, float("nan")])

    with pytest.raises(ValueError):
        paired_t_test([1, 2], [3, float("inf")])

