import math

import numpy as np
import pytest

from core.algorithms.bayesian_optimization.acquisition import (
    expected_improvement,
    lower_confidence_bound,
    upper_confidence_bound,
)


class TestExpectedImprovement:
    def test_minimization_prefers_lower_predicted_values(self):
        means = np.array([1.0, 3.0, 5.0])
        std = np.array([0.1, 0.1, 0.1])

        scores = expected_improvement(
            means, std, best_value=4.0, maximize=False
        )

        assert scores[0] > scores[1] > scores[2]

    def test_maximization_prefers_higher_predicted_values(self):
        means = np.array([1.0, 3.0, 5.0])
        std = np.array([0.1, 0.1, 0.1])

        scores = expected_improvement(
            means, std, best_value=2.0, maximize=True
        )

        assert scores[2] > scores[1] > scores[0]

    def test_zero_uncertainty_returns_deterministic_improvement(self):
        scores = expected_improvement(
            [1.0, 3.0, 5.0],
            [0.0, 0.0, 0.0],
            best_value=4.0,
            exploration=0.0,
        )

        np.testing.assert_allclose(scores, [3.0, 1.0, 0.0])

    def test_exploration_reduces_expected_improvement(self):
        baseline = expected_improvement(
            [2.0], [0.5], best_value=3.0, exploration=0.0
        )
        exploratory = expected_improvement(
            [2.0], [0.5], best_value=3.0, exploration=0.5
        )

        assert exploratory[0] < baseline[0]

    def test_uncertainty_can_make_a_candidate_promising(self):
        scores = expected_improvement(
            [4.0, 4.0],
            [0.01, 2.0],
            best_value=4.0,
            exploration=0.0,
        )

        assert scores[1] > scores[0]

    def test_matches_known_normal_distribution_result(self):
        scores = expected_improvement(
            [0.0],
            [1.0],
            best_value=0.0,
            exploration=0.0,
            maximize=True,
        )

        expected = 1.0 / math.sqrt(2.0 * math.pi)
        assert scores[0] == pytest.approx(expected)

    def test_accepts_numpy_boolean_direction(self):
        scores = expected_improvement(
            [2.0], [0.5], best_value=1.0, maximize=np.bool_(True)
        )

        assert np.all(np.isfinite(scores))


class TestConfidenceBounds:
    def test_upper_confidence_bound(self):
        scores = upper_confidence_bound(
            [1.0, 2.0], [0.5, 1.0], beta=2.0
        )

        np.testing.assert_allclose(scores, [2.0, 4.0])

    def test_lower_confidence_bound(self):
        scores = lower_confidence_bound(
            [1.0, 2.0], [0.5, 1.0], beta=2.0
        )

        np.testing.assert_allclose(scores, [0.0, 0.0])

    def test_confidence_bounds_reward_uncertainty_differently(self):
        means = [3.0, 3.0]
        std = [0.1, 2.0]

        upper = upper_confidence_bound(means, std)
        lower = lower_confidence_bound(means, std)

        assert upper[1] > upper[0]
        assert lower[1] < lower[0]

    def test_zero_beta_returns_predicted_means(self):
        means = np.array([1.5, 2.5])

        np.testing.assert_allclose(
            upper_confidence_bound(means, [1.0, 2.0], beta=0.0),
            means,
        )
        np.testing.assert_allclose(
            lower_confidence_bound(means, [1.0, 2.0], beta=0.0),
            means,
        )


@pytest.mark.parametrize(
    "function",
    [
        expected_improvement,
        upper_confidence_bound,
        lower_confidence_bound,
    ],
)
class TestAcquisitionValidation:
    def test_rejects_empty_predictions(self, function):
        with pytest.raises(ValueError):
            if function is expected_improvement:
                function([], [], best_value=1.0)
            else:
                function([], [])

    def test_rejects_mismatched_shapes(self, function):
        with pytest.raises(ValueError):
            if function is expected_improvement:
                function([1.0], [0.1, 0.2], best_value=1.0)
            else:
                function([1.0], [0.1, 0.2])

    def test_rejects_non_finite_means(self, function):
        with pytest.raises(ValueError):
            if function is expected_improvement:
                function([np.inf], [0.1], best_value=1.0)
            else:
                function([np.inf], [0.1])

    def test_rejects_negative_standard_deviation(self, function):
        with pytest.raises(ValueError):
            if function is expected_improvement:
                function([1.0], [-0.1], best_value=1.0)
            else:
                function([1.0], [-0.1])

    def test_rejects_non_numeric_predictions(self, function):
        with pytest.raises(TypeError):
            if function is expected_improvement:
                function(["invalid"], [0.1], best_value=1.0)
            else:
                function(["invalid"], [0.1])


def test_expected_improvement_rejects_invalid_best_value():
    with pytest.raises(TypeError):
        expected_improvement([1.0], [0.1], best_value="invalid")


def test_expected_improvement_rejects_invalid_exploration():
    with pytest.raises(ValueError):
        expected_improvement(
            [1.0], [0.1], best_value=2.0, exploration=-1.0
        )


def test_confidence_bounds_reject_invalid_beta():
    with pytest.raises(ValueError):
        upper_confidence_bound([1.0], [0.1], beta=-1.0)

    with pytest.raises(ValueError):
        lower_confidence_bound([1.0], [0.1], beta=float("inf"))


def test_expected_improvement_rejects_non_boolean_direction():
    with pytest.raises(TypeError):
        expected_improvement(
            [1.0], [0.1], best_value=2.0, maximize=1
        )


def test_acquisition_scores_are_finite_for_zero_uncertainty():
    means = [1.0, 2.0, 3.0]
    std = [0.0, 0.0, 0.0]

    assert np.all(
        np.isfinite(expected_improvement(means, std, best_value=2.0))
    )
    assert np.all(np.isfinite(upper_confidence_bound(means, std)))
    assert np.all(np.isfinite(lower_confidence_bound(means, std)))
