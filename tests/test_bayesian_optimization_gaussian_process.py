import math

import numpy as np
import pytest

from core.algorithms.bayesian_optimization.gaussian_process import (
    GaussianProcess,
)


def make_gp(**overrides):
    settings = {
        "length_scale": 1.0,
        "noise": 1e-6,
        "jitter": 1e-10,
    }
    settings.update(overrides)
    return GaussianProcess(**settings)


# Construction tests

def test_gp_creation():
    gp = make_gp()

    assert gp.length_scale == 1.0
    assert gp.noise == 1e-6
    assert gp.is_fitted is False
    assert gp.used_jitter is None


@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("field", ["length_scale", "noise", "jitter"])
def test_gp_rejects_invalid_positive_settings(field, value):
    with pytest.raises(ValueError):
        make_gp(**{field: value})


@pytest.mark.parametrize("value", [True, "invalid", None])
@pytest.mark.parametrize("field", ["length_scale", "noise", "jitter"])
def test_gp_rejects_non_numeric_settings(field, value):
    with pytest.raises(TypeError):
        make_gp(**{field: value})


def test_gp_rejects_invalid_jitter_attempt_count():
    with pytest.raises(ValueError):
        make_gp(max_jitter_attempts=0)


def test_gp_rejects_non_integer_jitter_attempt_count():
    with pytest.raises(TypeError):
        make_gp(max_jitter_attempts=1.5)


# Input validation tests

@pytest.mark.parametrize(
    "X",
    [
        [],
        np.empty((0, 2)),
        np.empty((2, 0)),
        np.array([1.0, 2.0]),
    ],
)
def test_gp_rejects_invalid_training_feature_shapes(X):
    with pytest.raises(ValueError):
        make_gp().fit(X, np.ones(2))


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_gp_rejects_non_finite_training_features(value):
    with pytest.raises(ValueError, match="finite"):
        make_gp().fit([[0.0], [value]], [0.0, 1.0])


def test_gp_rejects_non_numeric_training_features():
    with pytest.raises((TypeError, ValueError)):
        make_gp().fit([["invalid"], ["value"]], [0.0, 1.0])


def test_gp_rejects_non_numeric_targets():
    with pytest.raises((TypeError, ValueError)):
        make_gp().fit([[0.0], [1.0]], ["invalid", "value"])


@pytest.mark.parametrize("y", [[1.0], [[1.0], [2.0]], []])
def test_gp_rejects_invalid_target_shapes(y):
    with pytest.raises(ValueError):
        make_gp().fit([[0.0], [1.0]], y)


def test_gp_rejects_mismatched_sample_counts():
    with pytest.raises(ValueError, match="same number"):
        make_gp().fit([[0.0], [1.0]], [1.0])


def test_gp_rejects_non_finite_targets():
    with pytest.raises(ValueError, match="finite"):
        make_gp().fit([[0.0], [1.0]], [0.0, math.nan])


def test_gp_does_not_mutate_training_inputs():
    X = np.array([[0.0], [1.0]])
    y = np.array([0.0, 1.0])

    original_X = X.copy()
    original_y = y.copy()

    make_gp().fit(X, y)

    np.testing.assert_array_equal(X, original_X)
    np.testing.assert_array_equal(y, original_y)


# Fitting and prediction tests

def test_gp_fit_returns_self():
    gp = make_gp()

    assert gp.fit([[0.0], [1.0]], [0.0, 1.0]) is gp


def test_gp_marks_itself_fitted():
    gp = make_gp().fit([[0.0], [1.0]], [0.0, 1.0])

    assert gp.is_fitted is True
    assert gp.used_jitter is not None


def test_gp_predict_requires_fitting():
    with pytest.raises(RuntimeError, match="fitted"):
        make_gp().predict([[0.5]])


def test_gp_predict_returns_expected_shapes():
    gp = make_gp().fit(
        [[0.0], [1.0], [2.0]],
        [0.0, 1.0, 0.0],
    )

    means, standard_deviations = gp.predict(
        [[0.25], [0.75], [1.5]]
    )

    assert means.shape == (3,)
    assert standard_deviations.shape == (3,)


def test_gp_predict_returns_finite_values():
    gp = make_gp().fit(
        [[0.0], [1.0], [2.0]],
        [0.0, 1.0, 0.0],
    )

    means, standard_deviations = gp.predict([[0.5], [1.5]])

    assert np.all(np.isfinite(means))
    assert np.all(np.isfinite(standard_deviations))


def test_gp_predict_returns_non_negative_uncertainty():
    gp = make_gp().fit(
        [[0.0], [1.0], [2.0]],
        [0.0, 1.0, 0.0],
    )

    _, standard_deviations = gp.predict(
        [[0.0], [0.5], [1.0], [1.5], [2.0]]
    )

    assert np.all(standard_deviations >= 0.0)


def test_gp_uncertainty_is_lower_near_training_points():
    gp = make_gp().fit(
        [[0.0], [1.0], [2.0]],
        [0.0, 1.0, 0.0],
    )

    _, near_uncertainty = gp.predict([[1.0]])
    _, far_uncertainty = gp.predict([[10.0]])

    assert near_uncertainty[0] < far_uncertainty[0]


def test_gp_predicts_training_targets_approximately():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0.0, 1.0, 0.0])

    gp = make_gp().fit(X, y)
    means, _ = gp.predict(X)

    np.testing.assert_allclose(means, y, atol=0.01)


def test_gp_handles_constant_targets():
    gp = make_gp().fit(
        [[0.0], [1.0], [2.0]],
        [5.0, 5.0, 5.0],
    )

    means, _ = gp.predict([[0.5], [1.5]])

    np.testing.assert_allclose(means, [5.0, 5.0], atol=1e-5)


def test_gp_handles_multiple_features():
    gp = make_gp().fit(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        [0.0, 1.0, 1.0],
    )

    means, uncertainty = gp.predict([[0.5, 0.5]])

    assert means.shape == (1,)
    assert uncertainty.shape == (1,)
    assert np.isfinite(means[0])


def test_gp_rejects_prediction_with_wrong_feature_count():
    gp = make_gp().fit([[0.0, 0.0], [1.0, 1.0]], [0.0, 1.0])

    with pytest.raises(ValueError, match="feature count"):
        gp.predict([[0.5]])


def test_gp_rejects_invalid_prediction_shape():
    gp = make_gp().fit([[0.0], [1.0]], [0.0, 1.0])

    with pytest.raises(ValueError):
        gp.predict([0.5])


def test_gp_rejects_non_finite_prediction_features():
    gp = make_gp().fit([[0.0], [1.0]], [0.0, 1.0])

    with pytest.raises(ValueError, match="finite"):
        gp.predict([[math.inf]])


def test_gp_supports_duplicate_training_points():
    gp = make_gp().fit(
        [[0.0], [0.0], [1.0]],
        [1.0, 1.0, 0.0],
    )

    means, uncertainty = gp.predict([[0.0]])

    assert np.isfinite(means[0])
    assert np.isfinite(uncertainty[0])
    assert uncertainty[0] >= 0.0


def test_gp_refits_with_new_training_data():
    gp = make_gp()

    gp.fit([[0.0], [1.0]], [0.0, 1.0])
    first_mean, _ = gp.predict([[0.5]])

    gp.fit([[0.0], [1.0]], [10.0, 11.0])
    second_mean, _ = gp.predict([[0.5]])

    assert second_mean[0] > first_mean[0] + 5.0


def test_gp_prediction_is_reproducible():
    X = [[0.0], [1.0], [2.0]]
    y = [0.0, 1.0, 0.0]

    gp1 = make_gp().fit(X, y)
    gp2 = make_gp().fit(X, y)

    means1, uncertainty1 = gp1.predict([[0.5], [1.5]])
    means2, uncertainty2 = gp2.predict([[0.5], [1.5]])

    np.testing.assert_allclose(means1, means2)
    np.testing.assert_allclose(uncertainty1, uncertainty2)

# Numerical stability regression tests

@pytest.mark.parametrize(
    "field",
    ["length_scale", "noise", "jitter"],
)
def test_gp_rejects_numeric_strings(field):
    with pytest.raises(TypeError):
        make_gp(**{field: "1.0"})


def test_gp_handles_extreme_finite_feature_values():
    gp = make_gp().fit(
        [[-1e308], [1e308]],
        [0.0, 1.0],
    )

    means, uncertainties = gp.predict([[-1e308], [1e308]])

    assert np.all(np.isfinite(means))
    assert np.all(np.isfinite(uncertainties))


def test_gp_handles_extreme_same_sign_targets():
    extreme = 1e308

    gp = make_gp().fit(
        [[0.0], [1.0]],
        [extreme, extreme],
    )

    means, uncertainties = gp.predict([[0.5]])

    assert np.all(np.isfinite(means))
    assert np.all(np.isfinite(uncertainties))
    np.testing.assert_allclose(means, [extreme], rtol=1e-12)


def test_gp_handles_extreme_opposite_sign_targets():
    gp = make_gp().fit(
        [[0.0], [1.0]],
        [1e308, -1e308],
    )

    means, uncertainties = gp.predict([[0.0], [1.0]])

    assert np.all(np.isfinite(means))
    assert np.all(np.isfinite(uncertainties))


def test_failed_refit_preserves_previous_model():
    gp = make_gp().fit(
        [[0.0], [1.0]],
        [2.0, 4.0],
    )

    original_means, original_uncertainties = gp.predict([[0.25], [0.75]])
    original_jitter = gp.used_jitter

    with pytest.raises(ValueError, match="finite"):
        gp.fit([[0.0], [1.0]], [2.0, math.nan])

    assert gp.is_fitted is True
    assert gp.used_jitter == original_jitter

    means, uncertainties = gp.predict([[0.25], [0.75]])

    np.testing.assert_array_equal(means, original_means)
    np.testing.assert_array_equal(uncertainties, original_uncertainties)
