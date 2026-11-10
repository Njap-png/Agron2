import numpy as np
import pytest

import core.algorithms.bayesian_optimization.optimizer as optimizer_module
from core.algorithms.bayesian_optimization.interfaces import (
    BayesianOptimizationConfig,
    Observation,
    Parameter,
    SearchSpace,
)
from core.algorithms.bayesian_optimization.optimizer import BayesianOptimizer


def make_continuous_space():
    return SearchSpace(
        parameters=(
            Parameter(
                name="x",
                kind="continuous",
                lower=0.0,
                upper=1.0,
            ),
        )
    )


def test_constructor_rejects_invalid_search_space():
    with pytest.raises(TypeError):
        BayesianOptimizer(search_space="invalid")


def test_constructor_rejects_invalid_config():
    with pytest.raises(TypeError):
        BayesianOptimizer(
            search_space=make_continuous_space(),
            config="invalid",
        )


def test_mixed_candidate_sampling_and_encoding():
    space = SearchSpace(
        parameters=(
            Parameter("rate", "continuous", 0.0, 1.0),
            Parameter("optimizer", "categorical", choices=("adam", "sgd")),
        )
    )
    optimizer = BayesianOptimizer(space)
    rng = np.random.default_rng(42)

    candidate = optimizer._sample_candidate(rng)
    encoded = optimizer._encode_candidate(
        {"rate": 0.5, "optimizer": "adam"}
    )

    space.validate_candidate(candidate)

    assert 0.0 <= candidate["rate"] <= 1.0
    assert candidate["optimizer"] in ("adam", "sgd")
    np.testing.assert_array_equal(encoded, [0.5, 1.0, 0.0])


def test_constructor_rejects_more_initial_points_than_finite_capacity():
    space = SearchSpace(
        parameters=(
            Parameter("batch_size", "integer", 1, 2),
            Parameter("optimizer", "categorical", choices=("adam", "sgd")),
        )
    )
    config = BayesianOptimizationConfig(n_initial_points=5)

    with pytest.raises(ValueError, match="number of unique candidates"):
        BayesianOptimizer(space, config)


def test_initial_sampling_rejects_incomplete_unique_candidates(monkeypatch):
    optimizer = BayesianOptimizer(
        make_continuous_space(),
        BayesianOptimizationConfig(n_initial_points=2, seed=1),
    )
    objective_calls = []

    monkeypatch.setattr(
        optimizer,
        "_sample_candidate",
        lambda rng: {"x": 0.5},
    )

    def objective(candidate):
        objective_calls.append(candidate)
        return candidate["x"]

    with pytest.raises(RuntimeError, match="requested 2, generated 1"):
        optimizer._generate_initial_observations(
            objective,
            np.random.default_rng(1),
        )

    assert len(objective_calls) == 1


@pytest.mark.parametrize(
    ("acquisition", "maximize", "expected_x"),
    [
        ("ucb", True, 1.0),
        ("ucb", False, 0.0),
        ("lcb", True, 0.0),
        ("lcb", False, 1.0),
    ],
)
def test_confidence_bound_selection_respects_objective_direction(
    monkeypatch,
    acquisition,
    maximize,
    expected_x,
):
    class FakeGaussianProcess:
        def __init__(self, **kwargs):
            pass

        def fit(self, features, values):
            return self

        def predict(self, features):
            return (
                np.array([0.0, 1.0]),
                np.array([0.1, 1.0]),
            )

    monkeypatch.setattr(
        optimizer_module,
        "GaussianProcess",
        FakeGaussianProcess,
    )

    optimizer = BayesianOptimizer(
        make_continuous_space(),
        BayesianOptimizationConfig(
            acquisition=acquisition,
            beta=2.0,
            maximize=maximize,
        ),
    )

    candidates = [{"x": 0.0}, {"x": 1.0}]
    observations = [Observation({"x": 0.5}, 0.5)]

    selected = optimizer._select_candidate(
        candidates,
        observations,
        maximize,
    )

    assert selected["x"] == expected_x


@pytest.mark.parametrize(
    ("maximize", "expected_best"),
    [
        (False, 0),
        (True, 4),
    ],
)
def test_optimize_finds_best_value_in_finite_integer_space(
    maximize,
    expected_best,
):
    space = SearchSpace(
        parameters=(Parameter("x", "integer", 0, 4),)
    )
    config = BayesianOptimizationConfig(
        n_initial_points=2,
        n_iterations=10,
        candidate_pool_size=10,
        maximize=maximize,
        seed=42,
    )
    optimizer = BayesianOptimizer(space, config)
    calls = []

    def objective(candidate):
        calls.append(candidate["x"])
        return float(candidate["x"] ** 2)

    result = optimizer.optimize(objective)

    assert result.best_candidate["x"] == expected_best
    assert result.best_value == float(expected_best ** 2)
    assert len(calls) == 5
    assert len(set(calls)) == 5
    assert result.iterations_completed == 3
    assert result.converged is True


def test_optimize_returns_valid_result_for_continuous_minimization():
    optimizer = BayesianOptimizer(
        make_continuous_space(),
        BayesianOptimizationConfig(
            n_initial_points=4,
            n_iterations=5,
            candidate_pool_size=30,
            seed=42,
        ),
    )

    result = optimizer.optimize(
        lambda candidate: (candidate["x"] - 0.25) ** 2
    )

    assert 0.0 <= result.best_candidate["x"] <= 1.0
    assert result.best_value >= 0.0
    assert len(result.observations) == (
        4 + result.iterations_completed
    )
    assert result.iterations_completed <= 5


def test_optimize_is_reproducible_with_same_seed():
    config = BayesianOptimizationConfig(
        n_initial_points=3,
        n_iterations=4,
        candidate_pool_size=20,
        seed=123,
    )

    first = BayesianOptimizer(
        make_continuous_space(),
        config,
    ).optimize(lambda candidate: candidate["x"] ** 2)

    second = BayesianOptimizer(
        make_continuous_space(),
        config,
    ).optimize(lambda candidate: candidate["x"] ** 2)

    assert first.observations == second.observations
    assert first.best_candidate == second.best_candidate
    assert first.best_value == second.best_value


def test_optimize_stops_after_configured_patience():
    optimizer = BayesianOptimizer(
        make_continuous_space(),
        BayesianOptimizationConfig(
            n_initial_points=3,
            n_iterations=10,
            candidate_pool_size=20,
            patience=2,
            seed=42,
        ),
    )

    result = optimizer.optimize(lambda candidate: 1.0)

    assert result.iterations_completed == 2
    assert result.converged is True
    assert len(result.observations) == 5


def test_optimize_rejects_non_callable_objective():
    optimizer = BayesianOptimizer(make_continuous_space())

    with pytest.raises(TypeError, match="objective must be callable"):
        optimizer.optimize(None)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf")])
def test_optimize_rejects_non_finite_objective_values(invalid_value):
    optimizer = BayesianOptimizer(
        make_continuous_space(),
        BayesianOptimizationConfig(n_initial_points=1, seed=42),
    )

    with pytest.raises(ValueError, match="finite"):
        optimizer.optimize(lambda candidate: invalid_value)
