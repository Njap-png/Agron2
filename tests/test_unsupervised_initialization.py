from core.unsupervised_registry import UnsupervisedLearningRegistry
from core.unsupervised_initialization import (
    initialize_builtin_unsupervised_components,
)
from core.learning.clustering import KMeansClustering


def test_default_initialization():
    registry = initialize_builtin_unsupervised_components()

    assert registry.is_registered("kmeans")
    assert isinstance(registry.get("kmeans"), KMeansClustering)


def test_initialization_is_idempotent():
    registry = UnsupervisedLearningRegistry()

    initialize_builtin_unsupervised_components(registry)
    initialize_builtin_unsupervised_components(registry)

    assert registry.list_components() == ["kmeans"]


def test_custom_registry_initialization():
    registry = UnsupervisedLearningRegistry()

    result = initialize_builtin_unsupervised_components(registry)

    assert result is registry
    assert registry.is_registered("kmeans")
