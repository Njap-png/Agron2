import torch

from core.unsupervised_registry import UnsupervisedLearningRegistry
from core.unsupervised_initialization import (
    initialize_builtin_unsupervised_components,
)
from core.learning.gan import GenerativeAdversarialNetwork


def test_gan_is_registered():
    registry = UnsupervisedLearningRegistry()
    initialize_builtin_unsupervised_components(registry)

    assert registry.is_registered("gan")


def test_gan_builder_can_be_retrieved():
    registry = UnsupervisedLearningRegistry()
    initialize_builtin_unsupervised_components(registry)

    assert registry.get_builder("gan") is GenerativeAdversarialNetwork


def test_gan_can_be_constructed_with_configuration():
    registry = UnsupervisedLearningRegistry()
    initialize_builtin_unsupervised_components(registry)

    model = registry.get(
        "gan",
        noise_dim=16,
        data_dim=8,
        hidden_dim=32,
    )

    assert isinstance(model, GenerativeAdversarialNetwork)
    assert model.noise_dim == 16
    assert model.data_dim == 8
    assert model.hidden_dim == 32


def test_registered_gan_can_generate_samples():
    registry = UnsupervisedLearningRegistry()
    initialize_builtin_unsupervised_components(registry)

    model = registry.get(
        "gan",
        noise_dim=16,
        data_dim=8,
        hidden_dim=32,
    )

    samples = model.sample(5)

    assert samples.shape == (5, 8)
    assert torch.isfinite(samples).all()


def test_existing_components_remain_registered():
    registry = UnsupervisedLearningRegistry()
    initialize_builtin_unsupervised_components(registry)

    expected = {
        "kmeans",
        "autoencoder",
        "representation",
        "anomaly_detection",
        "vae",
        "gan",
    }

    assert expected.issubset(set(registry.list_components()))
