import pytest

from core.unsupervised_registry import UnsupervisedLearningRegistry
from core.learning.clustering import KMeansClustering


class DummyComponent:
    pass


class InvalidComponent:
    pass


@pytest.fixture
def registry():
    instance = UnsupervisedLearningRegistry()
    instance.register("dummy", DummyComponent)
    return instance


def test_register_component(registry):
    assert registry.is_registered("dummy")


def test_register_normalizes_name():
    registry = UnsupervisedLearningRegistry()
    registry.register("  DUMMY  ", DummyComponent)

    assert registry.is_registered("dummy")


def test_register_rejects_non_string_name():
    registry = UnsupervisedLearningRegistry()

    with pytest.raises(TypeError):
        registry.register(None, DummyComponent)


def test_register_rejects_empty_name():
    registry = UnsupervisedLearningRegistry()

    with pytest.raises(ValueError):
        registry.register("   ", DummyComponent)


def test_register_rejects_non_class_builder():
    registry = UnsupervisedLearningRegistry()

    with pytest.raises(TypeError):
        registry.register("dummy", DummyComponent())


def test_register_rejects_duplicate(registry):
    with pytest.raises(ValueError):
        registry.register("dummy", DummyComponent)


def test_get_returns_component_instance(registry):
    component = registry.get("dummy")

    assert isinstance(component, DummyComponent)


def test_get_rejects_unknown_component(registry):
    with pytest.raises(KeyError):
        registry.get("unknown")


def test_list_components_is_sorted():
    registry = UnsupervisedLearningRegistry()
    registry.register("z_component", DummyComponent)
    registry.register("a_component", InvalidComponent)

    assert registry.list_components() == [
        "a_component",
        "z_component",
    ]


def test_is_registered_normalizes_name(registry):
    assert registry.is_registered(" DUMMY ")


def test_unregister_component(registry):
    registry.unregister("dummy")

    assert not registry.is_registered("dummy")


def test_unregister_rejects_unknown_component(registry):
    registry = UnsupervisedLearningRegistry()

    with pytest.raises(KeyError):
        registry.unregister("unknown")


def test_register_kmeans_component():
    registry = UnsupervisedLearningRegistry()
    registry.register("kmeans", KMeansClustering)

    component = registry.get("kmeans")

    assert isinstance(component, KMeansClustering)


def test_invalid_component_class_is_not_instantiated():
    registry = UnsupervisedLearningRegistry()
    registry.register("invalid", InvalidComponent)

    assert isinstance(registry.get("invalid"), InvalidComponent)
