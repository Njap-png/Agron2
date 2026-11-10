import math

import pytest

from core.algorithms.neural_architecture_search.interfaces import (
    ArchitectureCandidate,
    ArchitectureSearchConfig,
    ArchitectureSearchResult,
    ArchitectureSearchSpace,
    ArchitectureTrial,
    SearchParameter,
)


def make_space():
    return ArchitectureSearchSpace(
        architecture="transformer",
        base_config={
            "vocab_size": 128,
            "d_model": 32,
            "n_heads": 4,
        },
        parameters=(
            SearchParameter("n_layers", "integer", 1, 4),
            SearchParameter("dropout", "continuous", 0.0, 0.5),
            SearchParameter(
                "activation",
                "categorical",
                choices=("gelu", "silu"),
            ),
        ),
    )


def make_candidate():
    return ArchitectureCandidate(
        architecture="transformer",
        config={
            "vocab_size": 128,
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
        },
    )


def make_trial(index=0, score=0.5, candidate=None):
    return ArchitectureTrial(
        candidate=candidate or make_candidate(),
        score=score,
        trial_index=index,
    )


def make_result():
    first = make_trial(0, 0.5)
    second = make_trial(
        1,
        0.25,
        ArchitectureCandidate(
            "rnn",
            {"vocab_size": 128, "d_model": 32, "n_layers": 2},
        ),
    )
    return ArchitectureSearchResult(
        best_trial=second,
        trials=(first, second),
        maximize=False,
    )


# SearchParameter tests

def test_continuous_parameter_creation():
    parameter = SearchParameter("dropout", "continuous", 0, 0.5)

    assert parameter.name == "dropout"
    assert parameter.kind == "continuous"
    assert parameter.lower == 0.0
    assert parameter.upper == 0.5


def test_integer_parameter_normalizes_bounds():
    parameter = SearchParameter("n_layers", "integer", 1, 8)

    assert parameter.lower == 1
    assert parameter.upper == 8
    assert isinstance(parameter.lower, int)


def test_categorical_parameter_normalizes_choices():
    parameter = SearchParameter(
        "activation", "categorical", choices=["gelu", "silu"]
    )

    assert parameter.choices == ("gelu", "silu")


@pytest.mark.parametrize("name", ["", " ", None, 123])
def test_parameter_rejects_invalid_name(name):
    with pytest.raises((TypeError, ValueError)):
        SearchParameter(name, "continuous", 0, 1)


@pytest.mark.parametrize("kind", ["unknown", "", None])
def test_parameter_rejects_unknown_kind(kind):
    with pytest.raises((TypeError, ValueError)):
        SearchParameter("x", kind, 0, 1)


@pytest.mark.parametrize("bounds", [(1, 1), (2, 1)])
def test_parameter_rejects_invalid_bounds(bounds):
    with pytest.raises(ValueError):
        SearchParameter("x", "continuous", *bounds)


@pytest.mark.parametrize("value", [True, "1", None])
def test_parameter_rejects_non_numeric_bounds(value):
    with pytest.raises(TypeError):
        SearchParameter("x", "continuous", value, 2)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_parameter_rejects_non_finite_bounds(value):
    with pytest.raises(ValueError, match="finite"):
        SearchParameter("x", "continuous", value, 2)


def test_integer_parameter_rejects_fractional_bounds():
    with pytest.raises(ValueError, match="integers"):
        SearchParameter("x", "integer", 0.5, 5)


def test_numeric_parameter_rejects_choices():
    with pytest.raises(ValueError, match="categorical"):
        SearchParameter("x", "continuous", 0, 1, choices=(1, 2))


@pytest.mark.parametrize("choices", [(), [], None])
def test_categorical_parameter_rejects_empty_choices(choices):
    with pytest.raises((TypeError, ValueError)):
        SearchParameter("x", "categorical", choices=choices)


def test_categorical_parameter_rejects_duplicate_choices():
    with pytest.raises(ValueError, match="unique"):
        SearchParameter("x", "categorical", choices=("gelu", "gelu"))


def test_categorical_parameter_rejects_unhashable_choices():
    with pytest.raises(TypeError, match="hashable"):
        SearchParameter("x", "categorical", choices=([1], [2]))


def test_categorical_parameter_rejects_numeric_bounds():
    with pytest.raises(ValueError, match="numeric bounds"):
        SearchParameter("x", "categorical", 0, 1, choices=("a", "b"))


def test_parameter_is_frozen():
    parameter = SearchParameter("x", "continuous", 0, 1)

    with pytest.raises(AttributeError):
        parameter.name = "y"


# ArchitectureSearchSpace tests

def test_search_space_creation():
    space = make_space()

    assert space.architecture == "transformer"
    assert len(space.parameters) == 3
    assert space.base_config["d_model"] == 32


def test_search_space_normalizes_architecture_name():
    space = ArchitectureSearchSpace(
        " Transformer ",
        {"vocab_size": 128},
        (),
    )

    assert space.architecture == "transformer"


def test_search_space_normalizes_parameters():
    space = ArchitectureSearchSpace(
        "transformer",
        {"vocab_size": 128},
        [SearchParameter("n_layers", "integer", 1, 4)],
    )

    assert isinstance(space.parameters, tuple)


def test_search_space_accepts_no_tunable_parameters():
    space = ArchitectureSearchSpace(
        "transformer",
        {"vocab_size": 128, "d_model": 32},
        (),
    )

    assert space.parameters == ()


def test_search_space_rejects_invalid_architecture():
    with pytest.raises(ValueError):
        ArchitectureSearchSpace(" ", {"vocab_size": 128}, ())


@pytest.mark.parametrize("config", [None, "invalid", 123])
def test_search_space_rejects_invalid_base_config(config):
    with pytest.raises(TypeError):
        ArchitectureSearchSpace("transformer", config, ())


def test_search_space_rejects_empty_base_config():
    with pytest.raises(ValueError, match="empty"):
        ArchitectureSearchSpace("transformer", {}, ())


def test_search_space_rejects_invalid_base_config_key():
    with pytest.raises(ValueError, match="keys"):
        ArchitectureSearchSpace("transformer", {" ": 1}, ())


@pytest.mark.parametrize("parameters", [None, "invalid", 123])
def test_search_space_rejects_invalid_parameter_container(parameters):
    with pytest.raises(TypeError):
        ArchitectureSearchSpace("transformer", {"vocab_size": 128}, parameters)


def test_search_space_rejects_invalid_parameter_entry():
    with pytest.raises(TypeError):
        ArchitectureSearchSpace(
            "transformer",
            {"vocab_size": 128},
            ("invalid",),
        )


def test_search_space_rejects_duplicate_parameter_names():
    with pytest.raises(ValueError, match="unique"):
        ArchitectureSearchSpace(
            "transformer",
            {"vocab_size": 128},
            (
                SearchParameter("n_layers", "integer", 1, 4),
                SearchParameter("n_layers", "integer", 2, 8),
            ),
        )


def test_search_space_base_config_is_immutable():
    space = make_space()

    with pytest.raises(TypeError):
        space.base_config["d_model"] = 64


def test_search_space_builds_complete_config():
    config = make_space().build_config(
        {
            "n_layers": 2,
            "dropout": 0.1,
            "activation": "gelu",
        }
    )

    assert config["vocab_size"] == 128
    assert config["d_model"] == 32
    assert config["n_layers"] == 2
    assert config["dropout"] == 0.1


def test_search_space_built_config_is_immutable():
    config = make_space().build_config(
        {"n_layers": 2, "dropout": 0.1, "activation": "gelu"}
    )

    with pytest.raises(TypeError):
        config["n_layers"] = 3


def test_search_space_rejects_missing_sampled_parameter():
    with pytest.raises(ValueError, match="exactly"):
        make_space().build_config({"n_layers": 2})


def test_search_space_rejects_extra_sampled_parameter():
    with pytest.raises(ValueError, match="exactly"):
        make_space().build_config(
            {
                "n_layers": 2,
                "dropout": 0.1,
                "activation": "gelu",
                "extra": 1,
            }
        )


def test_search_space_rejects_non_mapping_sampled_values():
    with pytest.raises(TypeError, match="mapping"):
        make_space().build_config("invalid")


@pytest.mark.parametrize("value", [True, "2", 1.5])
def test_search_space_rejects_invalid_integer_sample(value):
    with pytest.raises((TypeError, ValueError)):
        make_space().build_config(
            {"n_layers": value, "dropout": 0.1, "activation": "gelu"}
        )


def test_search_space_rejects_integer_sample_outside_bounds():
    with pytest.raises(ValueError, match="bounds"):
        make_space().build_config(
            {"n_layers": 8, "dropout": 0.1, "activation": "gelu"}
        )


@pytest.mark.parametrize("value", [True, "0.1", math.nan, math.inf])
def test_search_space_rejects_invalid_continuous_sample(value):
    with pytest.raises((TypeError, ValueError)):
        make_space().build_config(
            {"n_layers": 2, "dropout": value, "activation": "gelu"}
        )


def test_search_space_rejects_continuous_sample_outside_bounds():
    with pytest.raises(ValueError, match="bounds"):
        make_space().build_config(
            {"n_layers": 2, "dropout": 0.8, "activation": "gelu"}
        )


def test_search_space_rejects_unknown_categorical_sample():
    with pytest.raises(ValueError, match="categorical"):
        make_space().build_config(
            {"n_layers": 2, "dropout": 0.1, "activation": "unknown"}
        )


# ArchitectureSearchConfig tests

def test_search_config_defaults():
    config = ArchitectureSearchConfig()

    assert config.max_trials == 20
    assert config.maximize is False
    assert config.seed is None


def test_search_config_accepts_custom_values():
    config = ArchitectureSearchConfig(
        max_trials=50,
        maximize=True,
        seed=42,
    )

    assert config.max_trials == 50
    assert config.maximize is True
    assert config.seed == 42


@pytest.mark.parametrize("value", [0, -1])
def test_search_config_rejects_non_positive_trial_count(value):
    with pytest.raises(ValueError):
        ArchitectureSearchConfig(max_trials=value)


@pytest.mark.parametrize("value", [True, 1.5, "10"])
def test_search_config_rejects_non_integer_trial_count(value):
    with pytest.raises(TypeError):
        ArchitectureSearchConfig(max_trials=value)


def test_search_config_rejects_non_boolean_maximize():
    with pytest.raises(TypeError):
        ArchitectureSearchConfig(maximize=1)


def test_search_config_rejects_boolean_seed():
    with pytest.raises(TypeError):
        ArchitectureSearchConfig(seed=True)


def test_search_config_accepts_zero_seed():
    assert ArchitectureSearchConfig(seed=0).seed == 0


def test_search_config_is_frozen():
    config = ArchitectureSearchConfig()

    with pytest.raises(AttributeError):
        config.max_trials = 10


# ArchitectureCandidate tests

def test_candidate_creation():
    candidate = make_candidate()

    assert candidate.architecture == "transformer"
    assert candidate.config["d_model"] == 32


def test_candidate_normalizes_architecture_name():
    candidate = ArchitectureCandidate(" Transformer ", {"vocab_size": 128})

    assert candidate.architecture == "transformer"


def test_candidate_rejects_empty_architecture():
    with pytest.raises(ValueError):
        ArchitectureCandidate(" ", {"vocab_size": 128})


@pytest.mark.parametrize("config", [None, {}, "invalid", 123])
def test_candidate_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        ArchitectureCandidate("transformer", config)


def test_candidate_rejects_invalid_config_key():
    with pytest.raises(ValueError, match="keys"):
        ArchitectureCandidate("transformer", {" ": 1})


def test_candidate_config_is_immutable():
    candidate = make_candidate()

    with pytest.raises(TypeError):
        candidate.config["d_model"] = 64


def test_candidate_is_frozen():
    candidate = make_candidate()

    with pytest.raises(AttributeError):
        candidate.architecture = "rnn"


# ArchitectureTrial tests

def test_trial_creation():
    trial = make_trial()

    assert trial.score == 0.5
    assert trial.trial_index == 0


def test_trial_normalizes_score():
    assert make_trial(score=1).score == 1.0


@pytest.mark.parametrize("value", [True, "1", None])
def test_trial_rejects_non_numeric_score(value):
    with pytest.raises(TypeError):
        make_trial(score=value)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_trial_rejects_non_finite_score(value):
    with pytest.raises(ValueError, match="finite"):
        make_trial(score=value)


@pytest.mark.parametrize("value", [True, 1.5, "0"])
def test_trial_rejects_non_integer_index(value):
    with pytest.raises(TypeError):
        make_trial(index=value)


def test_trial_rejects_negative_index():
    with pytest.raises(ValueError):
        make_trial(index=-1)


def test_trial_rejects_invalid_candidate():
    with pytest.raises(TypeError):
        ArchitectureTrial("invalid", 1.0, 0)


def test_trial_is_frozen():
    trial = make_trial()

    with pytest.raises(AttributeError):
        trial.score = 1.0


# ArchitectureSearchResult tests

def test_result_creation():
    result = make_result()

    assert result.best_trial.score == 0.25
    assert len(result.trials) == 2
    assert result.algorithm == "neural_architecture_search"


def test_result_normalizes_trials():
    result = make_result()

    assert isinstance(result.trials, tuple)


def test_result_accepts_maximization():
    first = make_trial(0, 0.5)
    second = make_trial(
        1,
        0.9,
        ArchitectureCandidate("rnn", {"vocab_size": 128}),
    )

    result = ArchitectureSearchResult(
        best_trial=second,
        trials=(first, second),
        maximize=True,
    )

    assert result.best_trial.score == 0.9


def test_result_rejects_invalid_best_trial():
    with pytest.raises(TypeError):
        ArchitectureSearchResult("invalid", (make_trial(),), False)


@pytest.mark.parametrize("trials", [None, "invalid", 123])
def test_result_rejects_invalid_trial_container(trials):
    with pytest.raises(TypeError):
        ArchitectureSearchResult(make_trial(), trials, False)


def test_result_rejects_empty_trials():
    with pytest.raises(ValueError):
        ArchitectureSearchResult(make_trial(), (), False)


def test_result_rejects_invalid_trial_entry():
    with pytest.raises(ValueError):
        ArchitectureSearchResult(make_trial(), ("invalid",), False)


def test_result_rejects_best_trial_not_in_history():
    with pytest.raises(ValueError, match="included"):
        ArchitectureSearchResult(
            make_trial(5, 0.2),
            (make_trial(0, 0.5),),
            False,
        )


def test_result_rejects_wrong_best_trial_for_minimization():
    with pytest.raises(ValueError, match="best_trial"):
        ArchitectureSearchResult(
            make_trial(0, 0.5),
            (make_trial(0, 0.5), make_trial(1, 0.2)),
            False,
        )


def test_result_rejects_wrong_best_trial_for_maximization():
    with pytest.raises(ValueError, match="best_trial"):
        ArchitectureSearchResult(
            make_trial(0, 0.5),
            (make_trial(0, 0.5), make_trial(1, 0.9)),
            True,
        )


def test_result_rejects_non_boolean_maximize():
    with pytest.raises(TypeError):
        ArchitectureSearchResult(make_trial(), (make_trial(),), 1)


def test_result_rejects_non_boolean_converged():
    with pytest.raises(TypeError):
        ArchitectureSearchResult(
            make_trial(), (make_trial(),), False, converged=1
        )


def test_result_rejects_empty_algorithm_name():
    with pytest.raises(ValueError):
        ArchitectureSearchResult(
            make_trial(),
            (make_trial(),),
            False,
            algorithm=" ",
        )


def test_result_is_frozen():
    result = make_result()

    with pytest.raises(AttributeError):
        result.maximize = True
