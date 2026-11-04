from core.unsupervised_registry import UnsupervisedLearningRegistry
from core.unsupervised_initialization import (
    initialize_builtin_unsupervised_components,
)
from core.learning.clustering import KMeansClustering
from core.learning.autoencoder import Autoencoder


def test_default_initialization():
    registry = initialize_builtin_unsupervised_components()

    assert registry.is_registered("kmeans")
    assert registry.is_registered("autoencoder")

    assert isinstance(registry.get("kmeans"), KMeansClustering)


def test_initialization_is_idempotent():
    registry = UnsupervisedLearningRegistry()

    initialize_builtin_unsupervised_components(registry)
    initialize_builtin_unsupervised_components(registry)

    assert registry.list_components() == ["autoencoder", "kmeans", "representation"]


def test_custom_registry_initialization():
    registry = UnsupervisedLearningRegistry()

    result = initialize_builtin_unsupervised_components(registry)

    assert result is registry
    assert registry.is_registered("kmeans")
    assert registry.is_registered("autoencoder")


def test_autoencoder_builder_can_be_retrieved():
    registry = UnsupervisedLearningRegistry()
    initialize_builtin_unsupervised_components(registry)

    assert registry.get_builder("autoencoder") is Autoencoder


def test_autoencoder_can_be_constructed_with_configuration():
    registry = UnsupervisedLearningRegistry()
    initialize_builtin_unsupervised_components(registry)

    model = registry.get(
        "autoencoder",
        input_dim=20,
        latent_dim=5,
    )

    assert isinstance(model, Autoencoder)
    assert model.input_dim == 20
    assert model.latent_dim == 5
