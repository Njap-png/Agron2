import pytest
import torch
from torch import nn

from core.algorithm_registry import AlgorithmRegistry
from core.algorithm_selector import (
    AlgorithmMetadata,
    AlgorithmSelection,
    AlgorithmSelector,
)
from core.interfaces import AlgorithmInterface


class DummyOptimizer(AlgorithmInterface):
    algorithm_name = "dummy_optimizer"

    def build(self, model, config):
        return torch.optim.SGD(
            model.parameters(),
            lr=config["learning_rate"],
        )


@pytest.fixture
def selector():
    registry = AlgorithmRegistry()
    registry.register("dummy_optimizer", DummyOptimizer)

    instance = AlgorithmSelector(registry)
    instance.register_metadata(
        AlgorithmMetadata(
            name="dummy_optimizer",
            category="optimization",
            tasks=("language_model_training",),
            supported_architectures=("decoder_transformer",),
            required_device="cpu",
            min_memory_gb=1.0,
        )
    )
    return instance


def test_register_metadata(selector):
    assert selector.list_metadata() == ["dummy_optimizer"]


def test_reject_metadata_for_unregistered_algorithm():
    selector = AlgorithmSelector(AlgorithmRegistry())

    with pytest.raises(KeyError):
        selector.register_metadata(
            AlgorithmMetadata(
                name="missing",
                category="optimization",
            )
        )


def test_reject_duplicate_metadata(selector):
    with pytest.raises(ValueError):
        selector.register_metadata(
            AlgorithmMetadata(
                name="dummy_optimizer",
                category="optimization",
            )
        )


def test_select_compatible_algorithm(selector):
    result = selector.select(
        task="language_model_training",
        category="optimization",
        architecture="decoder_transformer",
        device="cpu",
        available_memory_gb=4.0,
    )

    assert result.selected_name == "dummy_optimizer"
    assert "matches" in result.reason


def test_selection_normalizes_inputs(selector):
    result = selector.select(
        task=" LANGUAGE_MODEL_TRAINING ",
        category=" OPTIMIZATION ",
        architecture=" DECODER_TRANSFORMER ",
        device="cpu",
        available_memory_gb=4.0,
    )

    assert result.selected_name == "dummy_optimizer"


def test_reject_incompatible_task(selector):
    result = selector.select(
        task="image_classification",
        category="optimization",
        architecture="decoder_transformer",
        device="cpu",
        available_memory_gb=4.0,
    )

    assert result.selected_name is None


def test_reject_incompatible_architecture(selector):
    result = selector.select(
        task="language_model_training",
        category="optimization",
        architecture="gru",
        device="cpu",
        available_memory_gb=4.0,
    )

    assert result.selected_name is None
    assert any(
        "incompatible architecture" in item
        for item in result.candidates_considered
    )


def test_reject_incompatible_device(selector):
    result = selector.select(
        task="language_model_training",
        category="optimization",
        architecture="decoder_transformer",
        device="cuda",
        available_memory_gb=4.0,
    )

    assert result.selected_name is None


def test_reject_insufficient_memory(selector):
    result = selector.select(
        task="language_model_training",
        category="optimization",
        architecture="decoder_transformer",
        device="cpu",
        available_memory_gb=0.5,
    )

    assert result.selected_name is None
    assert any(
        "insufficient available memory" in item
        for item in result.candidates_considered
    )


def test_reject_invalid_device(selector):
    with pytest.raises(ValueError):
        selector.select(
            task="language_model_training",
            category="optimization",
            device="tpu",
        )


def test_reject_empty_task(selector):
    with pytest.raises(ValueError):
        selector.select(task="", category="optimization")


def test_build_selected_algorithm(selector):
    model = nn.Linear(4, 2)

    selection = selector.select(
        task="language_model_training",
        category="optimization",
        architecture="decoder_transformer",
        device="cpu",
        available_memory_gb=4.0,
    )

    optimizer = selector.build_selected(
        selection,
        model,
        {"learning_rate": 0.01},
    )

    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["lr"] == 0.01


def test_cannot_build_when_no_algorithm_was_selected(selector):
    selection = selector.select(
        task="unknown_task",
        category="optimization",
    )

    with pytest.raises(RuntimeError):
        selector.build_selected(
            selection,
            nn.Linear(4, 2),
            {"learning_rate": 0.01},
        )


def test_reject_invalid_selection_object(selector):
    with pytest.raises(TypeError):
        selector.build_selected(
            "dummy_optimizer",
            nn.Linear(4, 2),
            {"learning_rate": 0.01},
        )


def test_metadata_rejects_invalid_device():
    with pytest.raises(ValueError):
        AlgorithmMetadata(
            name="test",
            category="optimization",
            required_device="tpu",
        )


class AlternativeOptimizer(AlgorithmInterface):
    algorithm_name = "alternative_optimizer"

    def build(self, model, config):
        return torch.optim.Adam(
            model.parameters(),
            lr=config["learning_rate"],
        )


def test_selects_lower_priority_number(selector):
    selector.registry.register("alternative_optimizer", AlternativeOptimizer)

    selector.register_metadata(
        AlgorithmMetadata(
            name="alternative_optimizer",
            category="optimization",
            tasks=("language_model_training",),
            supported_architectures=("decoder_transformer",),
            required_device="cpu",
            priority=10,
        )
    )

    result = selector.select(
        task="language_model_training",
        category="optimization",
        architecture="decoder_transformer",
        device="cpu",
        available_memory_gb=4.0,
    )

    assert result.selected_name == "alternative_optimizer"
    assert "priority 10" in result.reason


def test_equal_priority_uses_alphabetical_order(selector):
    selector.registry.register("alternative_optimizer", AlternativeOptimizer)

    selector.register_metadata(
        AlgorithmMetadata(
            name="alternative_optimizer",
            category="optimization",
            tasks=("language_model_training",),
            supported_architectures=("decoder_transformer",),
            required_device="cpu",
            priority=100,
        )
    )

    result = selector.select(
        task="language_model_training",
        category="optimization",
        architecture="decoder_transformer",
        device="cpu",
        available_memory_gb=4.0,
    )

    assert result.selected_name == "alternative_optimizer"
