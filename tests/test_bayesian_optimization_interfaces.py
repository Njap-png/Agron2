import math

import pytest

from core.algorithms.bayesian_optimization.interfaces import (
    BayesianOptimizationConfig,
    Observation,
    OptimizationResult,
    Parameter,
    SearchSpace,
)


def make_space():
    return SearchSpace(
        parameters=(
            Parameter("learning_rate", "continuous", 0.0001, 0.01),
            Parameter("batch_size", "integer", 1, 64),
            Parameter("optimizer", "categorical", choices=("adam", "sgd")),
        )
    )


def make_observation():
    return Observation(
        candidate={
            "learning_rate": 0.001,
            "batch_size": 16,
            "optimizer": "adam",
        },
        value=0.5,
    )


def make_result():
    observation = make_observation()
    return OptimizationResult(
        best_candidate=observation.candidate,
        best_value=observation.value,
        observations=(observation,),
        iterations_completed=0,
        converged=False,
    )


# Parameter tests

def test_continuous_parameter_creation():
    parameter = Parameter("x", "continuous", 0, 1)

    assert parameter.name == "x"
    assert parameter.kind == "continuous"
    assert parameter.lower == 0.0
    assert parameter.upper == 1.0


def test_integer_parameter_normalizes_bounds():
    parameter = Parameter("batch", "integer", 1, 32)

    assert parameter.lower == 1
    assert parameter.upper == 32
    assert isinstance(parameter.lower, int)


def test_categorical_parameter_normalizes_choices():
    parameter = Parameter("optimizer", "categorical", choices=["adam", "sgd"])

    assert parameter.choices == ("adam", "sgd")
    assert isinstance(parameter.choices, tuple)


@pytest.mark.parametrize("name", ["", " ", None, 123])
def test_parameter_rejects_invalid_name(name):
    with pytest.raises((TypeError, ValueError)):
        Parameter(name, "continuous", 0, 1)


@pytest.mark.parametrize("kind", ["unknown", "", None])
def test_parameter_rejects_unknown_kind(kind):
    with pytest.raises((TypeError, ValueError)):
        Parameter("x", kind, 0, 1)


@pytest.mark.parametrize("bounds", [(1, 1), (2, 1)])
def test_numeric_parameter_rejects_invalid_bounds(bounds):
    with pytest.raises(ValueError):
        Parameter("x", "continuous", *bounds)


@pytest.mark.parametrize("value", [True, "1", None])
def test_numeric_parameter_rejects_non_numeric_bounds(value):
    with pytest.raises(TypeError):
        Parameter("x", "continuous", value, 2)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_numeric_parameter_rejects_non_finite_bounds(value):
    with pytest.raises(ValueError, match="finite"):
        Parameter("x", "continuous", value, 2)


def test_integer_parameter_rejects_fractional_bounds():
    with pytest.raises(ValueError, match="integers"):
        Parameter("x", "integer", 0.5, 5)


def test_numeric_parameter_rejects_categorical_choices():
    with pytest.raises(ValueError, match="categorical"):
        Parameter("x", "continuous", 0, 1, choices=(1, 2))


@pytest.mark.parametrize("choices", [(), [], None])
def test_categorical_parameter_rejects_empty_choices(choices):
    with pytest.raises((TypeError, ValueError)):
        Parameter("x", "categorical", choices=choices)


def test_categorical_parameter_rejects_duplicate_choices():
    with pytest.raises(ValueError, match="unique"):
        Parameter("x", "categorical", choices=("adam", "adam"))


def test_categorical_parameter_rejects_unhashable_choices():
    with pytest.raises(TypeError, match="hashable"):
        Parameter("x", "categorical", choices=([1], [2]))


def test_categorical_parameter_rejects_numeric_bounds():
    with pytest.raises(ValueError, match="numeric bounds"):
        Parameter("x", "categorical", 0, 1, choices=("a", "b"))


def test_parameter_is_frozen():
    parameter = Parameter("x", "continuous", 0, 1)

    with pytest.raises(AttributeError):
        parameter.name = "y"


# Search-space tests

def test_search_space_creation():
    space = make_space()

    assert space.names == ("learning_rate", "batch_size", "optimizer")
    assert len(space.parameters) == 3


def test_search_space_normalizes_parameters():
    parameters = [
        Parameter("x", "continuous", 0, 1),
        Parameter("y", "integer", 1, 5),
    ]
    space = SearchSpace(parameters=parameters)

    assert isinstance(space.parameters, tuple)


def test_search_space_rejects_empty_parameters():
    with pytest.raises(ValueError, match="empty"):
        SearchSpace(parameters=[])


@pytest.mark.parametrize("parameters", ["invalid", None, 123])
def test_search_space_rejects_invalid_container(parameters):
    with pytest.raises(TypeError):
        SearchSpace(parameters=parameters)


def test_search_space_rejects_invalid_parameter_entry():
    with pytest.raises(TypeError):
        SearchSpace(parameters=(Parameter("x", "continuous", 0, 1), "invalid"))


def test_search_space_rejects_duplicate_names():
    with pytest.raises(ValueError, match="unique"):
        SearchSpace(
            parameters=(
                Parameter("x", "continuous", 0, 1),
                Parameter("x", "integer", 1, 5),
            )
        )


def test_search_space_is_frozen():
    space = make_space()

    with pytest.raises(AttributeError):
        space.parameters = ()


def test_search_space_accepts_valid_candidate():
    space = make_space()

    space.validate_candidate(
        {
            "learning_rate": 0.001,
            "batch_size": 16,
            "optimizer": "adam",
        }
    )


def test_search_space_rejects_missing_candidate_parameter():
    with pytest.raises(ValueError, match="exactly"):
        make_space().validate_candidate(
            {"learning_rate": 0.001, "batch_size": 16}
        )


def test_search_space_rejects_extra_candidate_parameter():
    with pytest.raises(ValueError, match="exactly"):
        make_space().validate_candidate(
            {
                "learning_rate": 0.001,
                "batch_size": 16,
                "optimizer": "adam",
                "extra": 1,
            }
        )


def test_search_space_rejects_non_mapping_candidate():
    with pytest.raises(TypeError, match="mapping"):
        make_space().validate_candidate("invalid")


@pytest.mark.parametrize("value", [True, "0.001", math.nan, math.inf])
def test_search_space_rejects_invalid_continuous_value(value):
    with pytest.raises((TypeError, ValueError)):
        make_space().validate_candidate(
            {"learning_rate": value, "batch_size": 16, "optimizer": "adam"}
        )


def test_search_space_rejects_continuous_value_outside_bounds():
    with pytest.raises(ValueError, match="bounds"):
        make_space().validate_candidate(
            {"learning_rate": 0.1, "batch_size": 16, "optimizer": "adam"}
        )


@pytest.mark.parametrize("value", [True, 1.5, "16"])
def test_search_space_rejects_non_integer_value(value):
    with pytest.raises(TypeError):
        make_space().validate_candidate(
            {"learning_rate": 0.001, "batch_size": value, "optimizer": "adam"}
        )


def test_search_space_rejects_integer_value_outside_bounds():
    with pytest.raises(ValueError, match="bounds"):
        make_space().validate_candidate(
            {"learning_rate": 0.001, "batch_size": 100, "optimizer": "adam"}
        )


def test_search_space_rejects_unknown_categorical_value():
    with pytest.raises(ValueError, match="categorical"):
        make_space().validate_candidate(
            {"learning_rate": 0.001, "batch_size": 16, "optimizer": "unknown"}
        )


# Observation tests

def test_observation_creation():
    observation = make_observation()

    assert observation.value == 0.5
    assert observation.candidate["optimizer"] == "adam"


def test_observation_normalizes_candidate_mapping():
    observation = Observation({"x": 1}, 2)

    assert observation.value == 2.0
    assert observation.candidate["x"] == 1


def test_observation_candidate_is_immutable():
    observation = make_observation()

    with pytest.raises(TypeError):
        observation.candidate["learning_rate"] = 0.5


def test_observation_is_frozen():
    observation = make_observation()

    with pytest.raises(AttributeError):
        observation.value = 1.0


def test_observation_rejects_empty_candidate():
    with pytest.raises(ValueError, match="empty"):
        Observation({}, 1.0)


@pytest.mark.parametrize("candidate", [None, "invalid", 123])
def test_observation_rejects_invalid_candidate(candidate):
    with pytest.raises(TypeError):
        Observation(candidate, 1.0)


@pytest.mark.parametrize("value", [True, "1", None])
def test_observation_rejects_non_numeric_value(value):
    with pytest.raises(TypeError):
        Observation({"x": 1}, value)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_observation_rejects_non_finite_value(value):
    with pytest.raises(ValueError, match="finite"):
        Observation({"x": 1}, value)


# Configuration tests

def test_config_defaults():
    config = BayesianOptimizationConfig()

    assert config.n_initial_points == 5
    assert config.n_iterations == 25
    assert config.acquisition == "ei"
    assert config.exploration == 0.01
    assert config.beta == 2.0
    assert config.maximize is False
    assert config.seed is None


def test_config_accepts_supported_settings():
    config = BayesianOptimizationConfig(
        n_initial_points=8,
        n_iterations=40,
        acquisition="ucb",
        exploration=0.1,
        beta=3.0,
        noise=1e-5,
        length_scale=2.0,
        candidate_pool_size=500,
        maximize=True,
        seed=42,
        patience=10,
        min_improvement=0.001,
    )

    assert config.maximize is True
    assert config.beta == 3.0
    assert config.seed == 42
    assert config.patience == 10


@pytest.mark.parametrize(
    "field",
    ["n_initial_points", "n_iterations", "candidate_pool_size"],
)
@pytest.mark.parametrize("value", [0, -1])
def test_config_rejects_non_positive_counts(field, value):
    with pytest.raises(ValueError):
        BayesianOptimizationConfig(**{field: value})


@pytest.mark.parametrize(
    "field",
    ["n_initial_points", "n_iterations", "candidate_pool_size"],
)
@pytest.mark.parametrize("value", [True, 1.5, "5"])
def test_config_rejects_non_integer_counts(field, value):
    with pytest.raises(TypeError):
        BayesianOptimizationConfig(**{field: value})


@pytest.mark.parametrize("acquisition", ["invalid", "", None])
def test_config_rejects_unknown_acquisition(acquisition):
    with pytest.raises((TypeError, ValueError)):
        BayesianOptimizationConfig(acquisition=acquisition)


@pytest.mark.parametrize("acquisition", ["ei", "ucb", "lcb"])
def test_config_accepts_supported_acquisition(acquisition):
    assert BayesianOptimizationConfig(acquisition=acquisition).acquisition == acquisition


@pytest.mark.parametrize(
    "field",
    ["exploration", "beta", "noise", "length_scale", "min_improvement"],
)
@pytest.mark.parametrize("value", [-1, math.nan, math.inf, -math.inf])
def test_config_rejects_invalid_numeric_settings(field, value):
    with pytest.raises(ValueError):
        BayesianOptimizationConfig(**{field: value})


@pytest.mark.parametrize("field", ["exploration", "beta", "noise", "length_scale", "min_improvement"])
@pytest.mark.parametrize("value", [True, "0.1", None])
def test_config_rejects_non_numeric_settings(field, value):
    with pytest.raises(TypeError):
        BayesianOptimizationConfig(**{field: value})


@pytest.mark.parametrize("field", ["noise", "length_scale"])
def test_config_rejects_zero_required_positive_settings(field):
    with pytest.raises(ValueError):
        BayesianOptimizationConfig(**{field: 0})


def test_config_rejects_non_boolean_maximize():
    with pytest.raises(TypeError):
        BayesianOptimizationConfig(maximize=1)


def test_config_rejects_boolean_seed():
    with pytest.raises(TypeError):
        BayesianOptimizationConfig(seed=True)


def test_config_accepts_zero_seed():
    assert BayesianOptimizationConfig(seed=0).seed == 0


def test_config_rejects_invalid_patience():
    with pytest.raises(ValueError):
        BayesianOptimizationConfig(patience=0)


def test_config_rejects_non_integer_patience():
    with pytest.raises(TypeError):
        BayesianOptimizationConfig(patience=1.5)


def test_config_is_frozen():
    config = BayesianOptimizationConfig()

    with pytest.raises(AttributeError):
        config.n_iterations = 100


# Optimization-result tests

def test_optimization_result_creation():
    result = make_result()

    assert result.best_value == 0.5
    assert result.iterations_completed == 0
    assert len(result.observations) == 1
    assert result.algorithm == "bayesian_optimization"


def test_result_normalizes_observations():
    observation = make_observation()
    result = OptimizationResult(
        best_candidate=observation.candidate,
        best_value=observation.value,
        observations=[observation],
        iterations_completed=0,
        converged=False,
    )

    assert isinstance(result.observations, tuple)


def test_result_best_candidate_is_immutable():
    result = make_result()

    with pytest.raises(TypeError):
        result.best_candidate["batch_size"] = 32


def test_result_is_frozen():
    result = make_result()

    with pytest.raises(AttributeError):
        result.best_value = 1.0


def test_result_rejects_empty_best_candidate():
    with pytest.raises(ValueError, match="best_candidate"):
        OptimizationResult(
            best_candidate={},
            best_value=1,
            observations=(make_observation(),),
            iterations_completed=0,
            converged=False,
        )


def test_result_rejects_invalid_observations_container():
    with pytest.raises(TypeError):
        OptimizationResult(
            best_candidate={"x": 1},
            best_value=1,
            observations="invalid",
            iterations_completed=0,
            converged=False,
        )


def test_result_rejects_empty_observations():
    with pytest.raises(ValueError, match="Observation"):
        OptimizationResult(
            best_candidate={"x": 1},
            best_value=1,
            observations=(),
            iterations_completed=0,
            converged=False,
        )


def test_result_rejects_invalid_observation_entry():
    with pytest.raises(ValueError, match="Observation"):
        OptimizationResult(
            best_candidate={"x": 1},
            best_value=1,
            observations=("invalid",),
            iterations_completed=0,
            converged=False,
        )


@pytest.mark.parametrize("value", [True, "1", None])
def test_result_rejects_invalid_best_value(value):
    with pytest.raises(TypeError):
        OptimizationResult(
            best_candidate={"x": 1},
            best_value=value,
            observations=(make_observation(),),
            iterations_completed=0,
            converged=False,
        )


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_result_rejects_non_finite_best_value(value):
    with pytest.raises(ValueError, match="finite"):
        OptimizationResult(
            best_candidate={"x": 1},
            best_value=value,
            observations=(make_observation(),),
            iterations_completed=0,
            converged=False,
        )


@pytest.mark.parametrize("value", [-1, 2])
def test_result_rejects_invalid_iteration_count(value):
    with pytest.raises(ValueError):
        OptimizationResult(
            best_candidate={"x": 1},
            best_value=1,
            observations=(make_observation(),),
            iterations_completed=value,
            converged=False,
        )


def test_result_rejects_non_integer_iteration_count():
    with pytest.raises(TypeError):
        OptimizationResult(
            best_candidate={"x": 1},
            best_value=1,
            observations=(make_observation(),),
            iterations_completed=0.5,
            converged=False,
        )


def test_result_rejects_non_boolean_converged():
    with pytest.raises(TypeError):
        OptimizationResult(
            best_candidate={"x": 1},
            best_value=1,
            observations=(make_observation(),),
            iterations_completed=0,
            converged=1,
        )


def test_result_rejects_empty_algorithm_name():
    with pytest.raises(ValueError):
        OptimizationResult(
            best_candidate={"x": 1},
            best_value=1,
            observations=(make_observation(),),
            iterations_completed=0,
            converged=False,
            algorithm=" ",
        )

def test_result_rejects_iterations_equal_to_observation_count():
    observation = make_observation()

    with pytest.raises(ValueError, match="smaller"):
        OptimizationResult(
            best_candidate=observation.candidate,
            best_value=observation.value,
            observations=(observation,),
            iterations_completed=1,
            converged=False,
        )


def test_result_rejects_best_candidate_value_not_in_history():
    observation = make_observation()

    with pytest.raises(ValueError, match="match an observation"):
        OptimizationResult(
            best_candidate={"learning_rate": 0.002},
            best_value=0.75,
            observations=(observation,),
            iterations_completed=0,
            converged=False,
        )
