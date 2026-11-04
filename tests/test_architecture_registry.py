from types import SimpleNamespace

import pytest
from torch import nn

from core.interfaces import ArchitectureInterface
from core.registry import ArchitectureRegistry


class DummyArchitecture(ArchitectureInterface):
    architecture_name = "dummy"

    def validate_config(self, config):
        if not hasattr(config, "d_model"):
            raise ValueError("Missing d_model")

    def build_model(self, config):
        return nn.Linear(config.d_model, config.d_model)


class InvalidArchitecture:
    pass


class InvalidModelArchitecture(ArchitectureInterface):
    def validate_config(self, config):
        pass

    def build_model(self, config):
        return "not a PyTorch model"


@pytest.fixture
def registry():
    return ArchitectureRegistry()


def test_register_architecture(registry):
    registry.register("dummy", DummyArchitecture)
    assert registry.is_registered("dummy")


def test_registration_normalizes_name(registry):
    registry.register("  DUMMY  ", DummyArchitecture)
    assert registry.is_registered("dummy")


def test_empty_name_is_rejected(registry):
    with pytest.raises(ValueError):
        registry.register("   ", DummyArchitecture)


def test_duplicate_registration_is_rejected(registry):
    registry.register("dummy", DummyArchitecture)

    with pytest.raises(ValueError, match="already registered"):
        registry.register("dummy", DummyArchitecture)


def test_non_class_builder_is_rejected(registry):
    with pytest.raises(TypeError, match="architecture class"):
        registry.register("dummy", lambda: DummyArchitecture())


def test_class_without_interface_is_rejected(registry):
    with pytest.raises(TypeError, match="inherit ArchitectureInterface"):
        registry.register("invalid", InvalidArchitecture)


def test_get_returns_architecture_instance(registry):
    registry.register("dummy", DummyArchitecture)

    architecture = registry.get("dummy")

    assert isinstance(architecture, DummyArchitecture)


def test_missing_architecture_raises_key_error(registry):
    with pytest.raises(KeyError, match="not found"):
        registry.get("missing")


def test_list_architectures_is_sorted(registry):
    registry.register("zebra", DummyArchitecture)

    class AlphaArchitecture(DummyArchitecture):
        pass

    registry.register("alpha", AlphaArchitecture)

    assert registry.list_architectures() == ["alpha", "zebra"]


def test_build_model_returns_pytorch_module(registry):
    registry.register("dummy", DummyArchitecture)

    config = SimpleNamespace(d_model=16)
    model = registry.build_model("dummy", config)

    assert isinstance(model, nn.Module)
    assert model.in_features == 16
    assert model.out_features == 16


def test_build_model_validates_configuration(registry):
    registry.register("dummy", DummyArchitecture)

    config = SimpleNamespace()

    with pytest.raises(ValueError, match="Missing d_model"):
        registry.build_model("dummy", config)


def test_non_module_model_is_rejected(registry):
    registry.register("invalid_model", InvalidModelArchitecture)

    with pytest.raises(TypeError, match="PyTorch model"):
        registry.build_model("invalid_model", SimpleNamespace())


def test_unregister_architecture(registry):
    registry.register("dummy", DummyArchitecture)
    registry.unregister("dummy")

    assert not registry.is_registered("dummy")


def test_unregister_missing_architecture_raises(registry):
    with pytest.raises(KeyError, match="not registered"):
        registry.unregister("missing")
