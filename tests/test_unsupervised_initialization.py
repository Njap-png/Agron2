import torch
from torch import nn

from core.unsupervised_registry import UnsupervisedLearningRegistry
from core.unsupervised_initialization import (
    initialize_builtin_unsupervised_components,
)
from core.learning.clustering import KMeansClustering
from core.learning.autoencoder import Autoencoder
from core.learning.representation import RepresentationLearner
from core.learning.anomaly_detection import ReconstructionAnomalyDetector
from core.learning.vae import VariationalAutoencoder


class DummyAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 4)

    def forward(self, x):
        return self.layer(x)


def test_default_initialization():
    registry = initialize_builtin_unsupervised_components()

    assert registry.is_registered("kmeans")
    assert registry.is_registered("autoencoder")
    assert registry.is_registered("representation")
    assert registry.is_registered("anomaly_detection")
    assert registry.is_registered("vae")

    assert isinstance(registry.get("kmeans"), KMeansClustering)


def test_initialization_is_idempotent():
    registry = UnsupervisedLearningRegistry()

    initialize_builtin_unsupervised_components(registry)
    initialize_builtin_unsupervised_components(registry)

    assert registry.list_components() == [
        "anomaly_detection",
        "autoencoder",
        "gan",
        "kmeans",
        "representation",
        "vae",
    ]


def test_custom_registry_initialization():
    registry = UnsupervisedLearningRegistry()

    result = initialize_builtin_unsupervised_components(registry)

    assert result is registry
    assert registry.is_registered("kmeans")
    assert registry.is_registered("autoencoder")
    assert registry.is_registered("representation")
    assert registry.is_registered("anomaly_detection")
    assert registry.is_registered("vae")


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


def test_anomaly_detector_builder_can_be_retrieved():
    registry = UnsupervisedLearningRegistry()
    initialize_builtin_unsupervised_components(registry)

    assert (
        registry.get_builder("anomaly_detection")
        is ReconstructionAnomalyDetector
    )


def test_anomaly_detector_can_be_constructed_with_configuration():
    registry = UnsupervisedLearningRegistry()
    initialize_builtin_unsupervised_components(registry)

    autoencoder = DummyAutoencoder()

    detector = registry.get(
        "anomaly_detection",
        autoencoder=autoencoder,
        percentile=95.0,
    )

    assert isinstance(detector, ReconstructionAnomalyDetector)
    assert detector.autoencoder is autoencoder
    assert detector.percentile == 95.0

    normal_data = torch.randn(20, 4)
    detector.fit(normal_data)

    assert detector.threshold is not None


def test_vae_builder_can_be_retrieved():
    registry = UnsupervisedLearningRegistry()
    initialize_builtin_unsupervised_components(registry)

    assert registry.get_builder("vae") is VariationalAutoencoder


def test_vae_can_be_constructed_with_configuration():
    registry = UnsupervisedLearningRegistry()
    initialize_builtin_unsupervised_components(registry)

    model = registry.get(
        "vae",
        input_dim=20,
        latent_dim=5,
        hidden_dim=16,
    )

    assert isinstance(model, VariationalAutoencoder)
    assert model.input_dim == 20
    assert model.latent_dim == 5
    assert model.hidden_dim == 16
