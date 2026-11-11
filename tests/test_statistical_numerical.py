import math

import numpy as np
import pytest

from core.algorithms.statistical_numerical import (
    correlation,
    covariance,
    mean,
    median,
    minmax_scale,
    quantile,
    standard_deviation,
    standardize,
    variance,
    z_scores,
)


# Descriptive statistics

def test_mean():
    assert mean([1, 2, 3, 4]) == pytest.approx(2.5)


def test_mean_with_axis():
    result = mean([[1, 2], [3, 4]], axis=0)
    np.testing.assert_allclose(result, [2, 3])


def test_median():
    assert median([1, 4, 2, 3]) == pytest.approx(2.5)


def test_median_with_axis():
    result = median([[1, 9], [3, 5]], axis=1)
    np.testing.assert_allclose(result, [5, 4])


def test_population_variance():
    assert variance([1, 2, 3]) == pytest.approx(2 / 3)


def test_sample_variance():
    assert variance([1, 2, 3], ddof=1) == pytest.approx(1.0)


def test_variance_with_axis():
    result = variance([[1, 2], [3, 4]], axis=0)
    np.testing.assert_allclose(result, [1, 1])


def test_standard_deviation():
    assert standard_deviation([1, 2, 3], ddof=1) == pytest.approx(1.0)


def test_quantile():
    assert quantile([0, 10, 20, 30], 0.25) == pytest.approx(7.5)


def test_quantile_endpoints():
    assert quantile([2, 4, 8], 0) == pytest.approx(2)
    assert quantile([2, 4, 8], 1) == pytest.approx(8)


def test_covariance():
    assert covariance([1, 2, 3], [2, 4, 6]) == pytest.approx(2.0)


def test_covariance_population():
    assert covariance([1, 2, 3], [2, 4, 6], ddof=0) == pytest.approx(4 / 3)


def test_covariance_without_second_vector():
    assert covariance([1, 2, 3]) == pytest.approx(1.0)


def test_correlation_perfect_positive():
    assert correlation([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)


def test_correlation_perfect_negative():
    assert correlation([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)


def test_correlation_is_symmetric():
    x = [1, 4, 2, 8]
    y = [3, 2, 7, 5]
    assert correlation(x, y) == pytest.approx(correlation(y, x))


def test_z_scores():
    result = z_scores([1, 2, 3])
    np.testing.assert_allclose(result, [-math.sqrt(1.5), 0, math.sqrt(1.5)])


def test_z_scores_with_axis():
    result = z_scores([[1, 3], [3, 7]], axis=0)
    np.testing.assert_allclose(result, [[-1, -1], [1, 1]])


def test_z_scores_constant_data_returns_zero():
    np.testing.assert_array_equal(z_scores([5, 5, 5]), [0, 0, 0])


# Input validation

@pytest.mark.parametrize("function", [
    mean, median, variance, standard_deviation, z_scores
])
@pytest.mark.parametrize("data", [[], np.array([]), 5])
def test_statistics_reject_empty_or_scalar_data(function, data):
    with pytest.raises(ValueError):
        function(data)


@pytest.mark.parametrize("data", [
    [1, np.nan],
    [1, np.inf],
    [-np.inf, 2],
])
def test_mean_rejects_non_finite_data(data):
    with pytest.raises(ValueError, match="finite"):
        mean(data)


@pytest.mark.parametrize("data", [
    ["a", "b"],
    [1, "invalid"],
])
def test_mean_rejects_non_numeric_data(data):
    with pytest.raises(TypeError, match="numeric"):
        mean(data)


@pytest.mark.parametrize("ddof", [-1, 1.5, True])
def test_variance_rejects_invalid_ddof(ddof):
    with pytest.raises((TypeError, ValueError)):
        variance([1, 2, 3], ddof=ddof)


def test_variance_rejects_ddof_equal_to_sample_count():
    with pytest.raises(ValueError):
        variance([1, 2], ddof=2)


@pytest.mark.parametrize("q", [-0.1, 1.1, np.nan, np.inf])
def test_quantile_rejects_invalid_probability(q):
    with pytest.raises(ValueError):
        quantile([1, 2, 3], q)


@pytest.mark.parametrize("q", ["0.5", True, None])
def test_quantile_rejects_non_numeric_probability(q):
    with pytest.raises(TypeError):
        quantile([1, 2, 3], q)


def test_covariance_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same number"):
        covariance([1, 2], [1, 2, 3])


def test_correlation_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same number"):
        correlation([1, 2], [1, 2, 3])


def test_correlation_rejects_constant_input():
    with pytest.raises(ValueError, match="constant"):
        correlation([1, 1, 1], [2, 3, 4])


def test_correlation_requires_two_observations():
    with pytest.raises(ValueError):
        correlation([1], [2])


# Scaling

def test_standardize_default_axis():
    data = np.array([[1, 10], [3, 20], [5, 30]], dtype=np.float64)
    result = standardize(data)
    np.testing.assert_allclose(np.mean(result, axis=0), [0, 0], atol=1e-12)
    np.testing.assert_allclose(np.std(result, axis=0), [1, 1])


def test_standardize_global():
    result = standardize([1, 2, 3], axis=None)
    assert float(np.mean(result)) == pytest.approx(0, abs=1e-12)
    assert float(np.std(result)) == pytest.approx(1)


def test_standardize_constant_data_returns_zero():
    np.testing.assert_array_equal(standardize([4, 4, 4]), [0, 0, 0])


def test_standardize_sample_standard_deviation():
    result = standardize([1, 2, 3], axis=None, ddof=1)
    assert float(np.std(result, ddof=1)) == pytest.approx(1)


def test_minmax_scale_default_range():
    result = minmax_scale([2, 4, 6])
    np.testing.assert_allclose(result, [0, 0.5, 1])


def test_minmax_scale_custom_range():
    result = minmax_scale([0, 5, 10], feature_range=(-1, 1), axis=None)
    np.testing.assert_allclose(result, [-1, 0, 1])


def test_minmax_scale_constant_data_returns_lower_endpoint():
    result = minmax_scale([5, 5, 5], feature_range=(-2, 3))
    np.testing.assert_array_equal(result, [-2, -2, -2])


def test_minmax_scale_per_column():
    data = [[1, 10], [2, 20], [3, 30]]
    result = minmax_scale(data, axis=0)
    np.testing.assert_allclose(result, [[0, 0], [0.5, 0.5], [1, 1]])


def test_minmax_scale_per_row():
    data = [[1, 3], [10, 30]]
    result = minmax_scale(data, axis=1)
    np.testing.assert_allclose(result, [[0, 1], [0, 1]])


@pytest.mark.parametrize("feature_range", [
    (1, 1),
    (2, 1),
    (np.nan, 1),
    (0, np.inf),
])
def test_minmax_scale_rejects_invalid_range(feature_range):
    with pytest.raises(ValueError):
        minmax_scale([1, 2, 3], feature_range=feature_range)


@pytest.mark.parametrize("feature_range", [
    (0,),
    (0, 1, 2),
    "invalid",
])
def test_minmax_scale_rejects_malformed_range(feature_range):
    with pytest.raises(TypeError):
        minmax_scale([1, 2, 3], feature_range=feature_range)


@pytest.mark.parametrize("axis", [2, -3])
def test_scaling_rejects_invalid_axis(axis):
    with pytest.raises(ValueError):
        standardize([[1, 2], [3, 4]], axis=axis)


def test_scaling_rejects_boolean_axis():
    with pytest.raises(TypeError):
        minmax_scale([1, 2], axis=True)


def test_scaling_rejects_invalid_ddof():
    with pytest.raises((TypeError, ValueError)):
        standardize([1, 2, 3], ddof=-1)


# Numerical safety and output properties

def test_statistics_return_finite_values_for_large_finite_data():
    result = mean([1e100, 1e100 + 1e90])
    assert np.isfinite(result)


def test_scalers_return_float64():
    assert standardize([1, 2, 3]).dtype == np.float64
    assert minmax_scale([1, 2, 3]).dtype == np.float64


def test_scalers_do_not_modify_input():
    data = np.array([1.0, 2.0, 3.0])
    original = data.copy()

    standardize(data)
    minmax_scale(data)

    np.testing.assert_array_equal(data, original)


def test_scaling_constant_columns_are_finite():
    result = standardize([[5, 1], [5, 2], [5, 3]])
    assert np.all(np.isfinite(result))
    np.testing.assert_array_equal(result[:, 0], [0, 0, 0])
