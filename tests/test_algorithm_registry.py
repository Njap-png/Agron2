import pytest
import torch
from torch import nn

from core.algorithm_registry import AlgorithmRegistry
from core.interfaces import AlgorithmInterface


class DummyAlgorithm(AlgorithmInterface):
    algorithm_name = "dummy"

    def build(self, model, config):
        return torch.optim.SGD(
            model.parameters(),
            lr=config["learning_rate"]
        )


class InvalidAlgorithm:
    pass


class InvalidBuildAlgorithm(AlgorithmInterface):
    algorithm_name = "invalid_build"

    def build(self, model, config):
        return None


@pytest.fixture
def registry():
    instance = AlgorithmRegistry()
    instance.register("dummy", DummyAlgorithm)
    return instance


@pytest.fixture
def model():
    return nn.Linear(4, 2)


def test_register_algorithm():
    registry = AlgorithmRegistry()
    registry.register("dummy", DummyAlgorithm)

    assert registry.is_registered("dummy")


def test_register_normalizes_name():
    registry = AlgorithmRegistry()
    registry.register("  DUMMY  ", DummyAlgorithm)

    assert registry.is_registered("dummy")


def test_register_rejects_non_string_name():
    registry = AlgorithmRegistry()

    with pytest.raises(TypeError):
        registry.register(None, DummyAlgorithm)


def test_register_rejects_empty_name():
    registry = AlgorithmRegistry()

    with pytest.raises(ValueError):
        registry.register("   ", DummyAlgorithm)


def test_register_rejects_non_class_builder():
    registry = AlgorithmRegistry()

    with pytest.raises(TypeError):
        registry.register("dummy", DummyAlgorithm())


def test_register_rejects_invalid_subclass():
    registry = AlgorithmRegistry()

    with pytest.raises(TypeError):
        registry.register("invalid", InvalidAlgorithm)


def test_register_rejects_duplicate(registry):
    with pytest.raises(ValueError):
        registry.register("dummy", DummyAlgorithm)


def test_get_returns_algorithm_instance(registry):
    algorithm = registry.get("dummy")

    assert isinstance(algorithm, DummyAlgorithm)


def test_get_rejects_unknown_algorithm(registry):
    with pytest.raises(KeyError):
        registry.get("unknown")


def test_list_algorithms_is_sorted():
    registry = AlgorithmRegistry()
    registry.register("z_algorithm", DummyAlgorithm)
    registry.register("a_algorithm", DummyAlgorithm)

    assert registry.list_algorithms() == [
        "a_algorithm",
        "z_algorithm"
    ]


def test_is_registered_normalizes_name(registry):
    assert registry.is_registered(" DUMMY ")


def test_build_algorithm_creates_optimizer(registry, model):
    optimizer = registry.build_algorithm(
        "dummy",
        model,
        {"learning_rate": 0.01}
    )

    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["lr"] == 0.01


def test_build_algorithm_rejects_invalid_model(registry):
    with pytest.raises(TypeError):
        registry.build_algorithm(
            "dummy",
            "not a model",
            {"learning_rate": 0.01}
        )


def test_unregister_algorithm(registry):
    registry.unregister("dummy")

    assert not registry.is_registered("dummy")


def test_unregister_rejects_unknown_algorithm(registry):
    with pytest.raises(KeyError):
        registry.unregister("unknown")
