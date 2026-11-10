import pytest
import torch
from torch import nn

from core.interfaces import ArchitectureInterface
from core.registry import ArchitectureRegistry
from core.algorithms.neural_architecture_search.interfaces import (
    ArchitectureCandidate,
    ArchitectureSearchConfig,
    ArchitectureSearchSpace,
    SearchParameter,
)
from core.algorithms.neural_architecture_search.search import (
    NeuralArchitectureSearch,
)


class TinyArchitecture(ArchitectureInterface):
    architecture_name = "tiny"

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary.")
        if config.get("input_dim", 0) <= 0:
            raise ValueError("input_dim must be positive.")
        if config.get("output_dim", 0) <= 0:
            raise ValueError("output_dim must be positive.")

    def build_model(self, config):
        return nn.Linear(config["input_dim"], config["output_dim"])


class SecondTinyArchitecture(TinyArchitecture):
    architecture_name = "second_tiny"


class BrokenArchitecture(TinyArchitecture):
    architecture_name = "broken"

    def build_model(self, config):
        raise RuntimeError("Intentional model construction failure.")


def make_registry(*architectures):
    registry = ArchitectureRegistry()
    for architecture in architectures or (TinyArchitecture,):
        registry.register(architecture.architecture_name, architecture)
    return registry


def make_space(
    architecture="tiny",
    parameters=None,
    base_config=None,
):
    return ArchitectureSearchSpace(
        architecture=architecture,
        base_config=base_config or {"input_dim": 2, "output_dim": 1},
        parameters=parameters or (),
    )


def make_search(registry=None):
    return NeuralArchitectureSearch(registry or make_registry())


def test_search_evaluates_candidates_and_returns_best_trial():
    space = make_space(
        parameters=(
            SearchParameter("width", "integer", 2, 5),
        )
    )
    evaluated = []

    def evaluator(model, candidate):
        assert isinstance(model, nn.Module)
        evaluated.append(candidate)
        return float(candidate.config["width"])

    result = make_search().search(
        [space],
        evaluator,
        ArchitectureSearchConfig(max_trials=4, maximize=False, seed=10),
    )

    assert len(result.trials) == 4
    assert len(evaluated) == 4
    assert result.best_trial.score == min(t.score for t in result.trials)
    assert result.maximize is False


def test_search_supports_maximization():
    space = make_space(
        parameters=(SearchParameter("width", "integer", 2, 5),)
    )

    result = make_search().search(
        [space],
        lambda model, candidate: candidate.config["width"],
        ArchitectureSearchConfig(max_trials=4, maximize=True, seed=10),
    )

    assert result.best_trial.score == max(t.score for t in result.trials)
    assert result.maximize is True


def test_search_is_reproducible_with_same_seed():
    space = make_space(
        parameters=(
            SearchParameter("width", "integer", 1, 100),
            SearchParameter("dropout", "continuous", 0.0, 0.5),
        )
    )
    config = ArchitectureSearchConfig(max_trials=8, seed=42)

    first = make_search().search(
        [space],
        lambda model, candidate: candidate.config["width"],
        config,
    )
    second = make_search().search(
        [space],
        lambda model, candidate: candidate.config["width"],
        config,
    )

    assert [t.candidate.config for t in first.trials] == [
        t.candidate.config for t in second.trials
    ]
    assert [t.score for t in first.trials] == [
        t.score for t in second.trials
    ]


def test_search_supports_multiple_architectures():
    registry = make_registry(TinyArchitecture, SecondTinyArchitecture)
    spaces = [
        make_space("tiny"),
        make_space("second_tiny"),
    ]
    result = make_search(registry).search(
        spaces,
        lambda model, candidate: (
            1.0 if candidate.architecture == "tiny" else 2.0
        ),
        ArchitectureSearchConfig(max_trials=2, seed=3),
    )

    assert {t.candidate.architecture for t in result.trials} == {
        "tiny",
        "second_tiny",
    }


def test_search_avoids_duplicate_candidates():
    space = make_space()
    result = make_search().search(
        [space],
        lambda model, candidate: 1.0,
        ArchitectureSearchConfig(max_trials=10, seed=1),
    )

    assert len(result.trials) == 1


def test_search_stops_when_finite_space_is_exhausted():
    space = make_space(
        parameters=(
            SearchParameter("width", "integer", 1, 2),
        )
    )
    result = make_search().search(
        [space],
        lambda model, candidate: float(candidate.config["width"]),
        ArchitectureSearchConfig(max_trials=10, seed=2),
    )

    assert len(result.trials) == 2
    assert {t.candidate.config["width"] for t in result.trials} == {1, 2}


def test_search_uses_fixed_base_configuration():
    space = make_space(
        parameters=(SearchParameter("width", "integer", 3, 3 + 1),),
        base_config={"input_dim": 4, "output_dim": 2, "fixed": "value"},
    )
    captured = []

    result = make_search().search(
        [space],
        lambda model, candidate: (
            captured.append(candidate.config) or 1.0
        ),
        ArchitectureSearchConfig(max_trials=1, seed=5),
    )

    assert captured[0]["input_dim"] == 4
    assert captured[0]["output_dim"] == 2
    assert captured[0]["fixed"] == "value"
    assert "width" in result.trials[0].candidate.config


def test_search_rejects_empty_search_spaces():
    with pytest.raises(ValueError, match="At least one"):
        make_search().search([], lambda model, candidate: 1.0)


@pytest.mark.parametrize("spaces", ["invalid", b"invalid", None, 123])
def test_search_rejects_invalid_search_space_container(spaces):
    with pytest.raises(TypeError):
        make_search().search(spaces, lambda model, candidate: 1.0)


def test_search_rejects_invalid_search_space_entry():
    with pytest.raises(TypeError, match="Every search space"):
        make_search().search(
            ["invalid"],
            lambda model, candidate: 1.0,
        )


def test_search_rejects_non_callable_evaluator():
    with pytest.raises(TypeError, match="evaluator"):
        make_search().search([make_space()], "invalid")


def test_search_rejects_invalid_config():
    with pytest.raises(TypeError, match="ArchitectureSearchConfig"):
        make_search().search(
            [make_space()],
            lambda model, candidate: 1.0,
            "invalid",
        )


def test_search_rejects_unregistered_architecture():
    with pytest.raises(KeyError, match="missing"):
        make_search().search(
            [make_space("missing")],
            lambda model, candidate: 1.0,
        )


@pytest.mark.parametrize("score", [True, "invalid", None, object()])
def test_search_rejects_non_numeric_evaluator_scores(score):
    with pytest.raises(TypeError, match="real numeric score"):
        make_search().search(
            [make_space()],
            lambda model, candidate: score,
            ArchitectureSearchConfig(max_trials=1),
        )


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_search_rejects_non_finite_evaluator_scores(score):
    with pytest.raises(ValueError, match="finite"):
        make_search().search(
            [make_space()],
            lambda model, candidate: score,
            ArchitectureSearchConfig(max_trials=1),
        )


def test_search_propagates_evaluator_exception():
    def evaluator(model, candidate):
        raise RuntimeError("Evaluation failed.")

    with pytest.raises(RuntimeError, match="Evaluation failed"):
        make_search().search(
            [make_space()],
            evaluator,
            ArchitectureSearchConfig(max_trials=1),
        )


def test_search_propagates_model_construction_exception():
    registry = make_registry(BrokenArchitecture)

    with pytest.raises(RuntimeError, match="Intentional model construction"):
        make_search(registry).search(
            [make_space("broken")],
            lambda model, candidate: 1.0,
            ArchitectureSearchConfig(max_trials=1),
        )


def test_search_assigns_sequential_trial_indices():
    space = make_space(
        parameters=(SearchParameter("width", "integer", 1, 100),)
    )
    result = make_search().search(
        [space],
        lambda model, candidate: float(candidate.config["width"]),
        ArchitectureSearchConfig(max_trials=5, seed=8),
    )

    assert [trial.trial_index for trial in result.trials] == list(
        range(len(result.trials))
    )


def test_candidate_configuration_is_immutable():
    candidate = ArchitectureCandidate(
        architecture="tiny",
        config={"input_dim": 2, "output_dim": 1},
    )

    with pytest.raises(TypeError):
        candidate.config["input_dim"] = 10


def test_search_does_not_mutate_base_configuration():
    base_config = {"input_dim": 2, "output_dim": 1}
    space = make_space(base_config=base_config)

    make_search().search(
        [space],
        lambda model, candidate: 1.0,
        ArchitectureSearchConfig(max_trials=1),
    )

    assert base_config == {"input_dim": 2, "output_dim": 1}
