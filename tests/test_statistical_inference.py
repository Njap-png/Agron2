import math

import pytest

from core.algorithms.statistical_numerical.inference import (
    ConfidenceInterval,
    HypothesisTestResult,
    mean_confidence_interval,
    one_proportion_z_test,
    one_sample_z_test,
    proportion_confidence_interval,
)


# Confidence intervals

def test_mean_confidence_interval():
    result = mean_confidence_interval(
        [10, 12, 14],
        population_std=2,
    )

    assert isinstance(result, ConfidenceInterval)
    assert result.estimate == pytest.approx(12)
    assert result.standard_error == pytest.approx(2 / math.sqrt(3))
    assert result.lower < result.estimate < result.upper
    assert result.confidence_level == pytest.approx(0.95)


def test_mean_confidence_interval_custom_confidence():
    result = mean_confidence_interval(
        [10, 12, 14],
        population_std=2,
        confidence_level=0.90,
    )

    assert result.confidence_level == pytest.approx(0.90)
    assert result.upper - result.lower > 0


def test_proportion_confidence_interval():
    result = proportion_confidence_interval(50, 100)

    assert isinstance(result, ConfidenceInterval)
    assert result.estimate == pytest.approx(0.5)
    assert result.lower == pytest.approx(0.4038315, abs=1e-6)
    assert result.upper == pytest.approx(0.5961685, abs=1e-6)


def test_proportion_interval_stays_within_probability_bounds():
    result = proportion_confidence_interval(0, 20)

    assert result.lower >= 0
    assert result.upper <= 1
    assert result.estimate == 0


def test_proportion_interval_all_successes():
    result = proportion_confidence_interval(20, 20)

    assert result.estimate == 1
    assert result.lower >= 0
    assert result.upper == 1


# One-sample z-tests

def test_one_sample_z_test():
    result = one_sample_z_test(
        [1, 2, 3],
        population_std=1,
        hypothesized_mean=2,
    )

    assert isinstance(result, HypothesisTestResult)
    assert result.statistic == pytest.approx(0)
    assert result.p_value == pytest.approx(1)
    assert result.reject_null is False


def test_one_sample_z_test_greater():
    result = one_sample_z_test(
        [3, 4, 5],
        population_std=1,
        hypothesized_mean=2,
        alternative="greater",
    )

    assert result.statistic > 0
    assert result.p_value < 0.05
    assert result.reject_null is True


def test_one_sample_z_test_less():
    result = one_sample_z_test(
        [1, 2, 3],
        population_std=1,
        hypothesized_mean=4,
        alternative="less",
    )

    assert result.statistic < 0
    assert result.p_value < 0.05
    assert result.reject_null is True


def test_one_sample_z_test_two_sided():
    result = one_sample_z_test(
        [3, 4, 5],
        population_std=1,
        hypothesized_mean=2,
    )

    assert result.p_value == pytest.approx(0.0005320055, rel=1e-5)
    assert result.reject_null is True


# One-proportion z-tests

def test_one_proportion_z_test():
    result = one_proportion_z_test(
        successes=60,
        trials=100,
        hypothesized_proportion=0.5,
    )

    assert isinstance(result, HypothesisTestResult)
    assert result.statistic == pytest.approx(2)
    assert result.p_value == pytest.approx(0.04550026, rel=1e-6)
    assert result.reject_null is True


def test_one_proportion_z_test_greater():
    result = one_proportion_z_test(
        70, 100, 0.5, alternative="greater"
    )

    assert result.p_value < 0.05
    assert result.reject_null is True


def test_one_proportion_z_test_less():
    result = one_proportion_z_test(
        30, 100, 0.5, alternative="less"
    )

    assert result.p_value < 0.05
    assert result.reject_null is True


# Input validation

@pytest.mark.parametrize("bad_data", [[], [1, float("nan")], [1, float("inf")]])
def test_mean_confidence_interval_rejects_invalid_data(bad_data):
    with pytest.raises(ValueError):
        mean_confidence_interval(bad_data, population_std=1)


@pytest.mark.parametrize("bad_std", [0, -1, float("inf"), float("nan")])
def test_mean_confidence_interval_rejects_invalid_population_std(bad_std):
    with pytest.raises(ValueError):
        mean_confidence_interval([1, 2, 3], bad_std)


@pytest.mark.parametrize("bad_confidence", [0, 1, -0.1, 1.1, float("nan")])
def test_mean_confidence_interval_rejects_invalid_confidence(bad_confidence):
    with pytest.raises(ValueError):
        mean_confidence_interval(
            [1, 2, 3],
            population_std=1,
            confidence_level=bad_confidence,
        )


@pytest.mark.parametrize(
    "successes,trials",
    [(-1, 10), (11, 10), (0, 0), (1, -1)],
)
def test_proportion_confidence_interval_rejects_invalid_counts(
    successes, trials
):
    with pytest.raises(ValueError):
        proportion_confidence_interval(successes, trials)


@pytest.mark.parametrize("bad_value", [0, 1, -0.1, 1.1, float("nan")])
def test_one_proportion_z_test_rejects_invalid_null_proportion(bad_value):
    with pytest.raises(ValueError):
        one_proportion_z_test(5, 10, bad_value)


@pytest.mark.parametrize("bad_alternative", ["both", "up", "", None])
def test_one_sample_z_test_rejects_invalid_alternative(bad_alternative):
    with pytest.raises((TypeError, ValueError)):
        one_sample_z_test(
            [1, 2, 3],
            population_std=1,
            hypothesized_mean=2,
            alternative=bad_alternative,
        )


def test_mean_confidence_interval_handles_extreme_confidence():
    import math

    confidence = math.nextafter(1.0, 0.0)
    result = mean_confidence_interval([1, 2, 3], 1.0, confidence)

    assert math.isfinite(result.lower)
    assert math.isfinite(result.upper)
    assert result.lower < result.estimate < result.upper


def test_proportion_confidence_interval_handles_extreme_confidence():
    import math

    confidence = math.nextafter(1.0, 0.0)
    result = proportion_confidence_interval(50, 100, confidence)

    assert math.isfinite(result.lower)
    assert math.isfinite(result.upper)
    assert 0.0 <= result.lower < result.estimate < result.upper <= 1.0
