import pytest
import torch
from torch import nn

from core.algorithm_registry import AlgorithmRegistry
from core.algorithm_selector import AlgorithmSelector
from core.algorithm_initialization import initialize_builtin_algorithms


@pytest.fixture
def system():
    registry = AlgorithmRegistry()
    selector = AlgorithmSelector(registry)

    initialize_builtin_algorithms(registry, selector)

    return registry, selector


@pytest.mark.parametrize("name", ["adamw", "sgd", "rmsprop"])
def test_optimizer_registration(system, name):
    registry, _ = system

    assert registry.is_registered(name)


def test_all_optimizers_are_registered(system):
    registry, _ = system

    assert registry.list_algorithms() == [
        "adamw",
        "rmsprop",
        "sgd",
    ]


def test_all_optimizer_metadata_is_registered(system):
    _, selector = system

    assert selector.list_metadata() == [
        "adamw",
        "rmsprop",
        "sgd",
    ]


@pytest.mark.parametrize("name", ["adamw", "sgd", "rmsprop"])
def test_registry_builds_optimizer(system, name):
    registry, _ = system
    model = nn.Linear(4, 2)

    optimizer = registry.build_algorithm(name, model, {})

    assert isinstance(
        optimizer,
        (torch.optim.AdamW, torch.optim.SGD, torch.optim.RMSprop),
    )


def test_selector_selects_highest_priority_optimizer(system):
    _, selector = system

    selection = selector.select(
        task="language_model_training",
        category="optimizer",
        architecture="transformer",
        device="cpu",
    )

    assert selection.selected_name == "adamw"
    assert "priority 10" in selection.reason


def test_selector_builds_selected_optimizer(system):
    _, selector = system

    selection = selector.select(
        task="language_model_training",
        category="optimizer",
        architecture="gru",
        device="cpu",
    )

    model = nn.Linear(4, 2)
    optimizer = selector.build_selected(selection, model, {})

    assert isinstance(optimizer, torch.optim.AdamW)


def test_optimizer_can_update_parameters(system):
    registry, _ = system

    for name in ("adamw", "sgd", "rmsprop"):
        model = nn.Linear(4, 2)
        optimizer = registry.build_algorithm(name, model, {})

        original = [
            parameter.detach().clone()
            for parameter in model.parameters()
        ]

        loss = nn.functional.mse_loss(
            model(torch.randn(8, 4)),
            torch.randn(8, 2),
        )

        loss.backward()
        optimizer.step()

        assert any(
            not torch.equal(before, after)
            for before, after in zip(original, model.parameters())
        ), f"{name} did not update model parameters"


def test_initialization_is_safe_to_repeat():
    registry = AlgorithmRegistry()
    selector = AlgorithmSelector(registry)

    initialize_builtin_algorithms(registry, selector)
    initialize_builtin_algorithms(registry, selector)

    assert registry.list_algorithms() == [
        "adamw",
        "rmsprop",
        "sgd",
    ]


def test_rejects_selector_using_different_registry():
    registry = AlgorithmRegistry()
    different_registry = AlgorithmRegistry()
    selector = AlgorithmSelector(different_registry)

    with pytest.raises(ValueError):
        initialize_builtin_algorithms(registry, selector)
