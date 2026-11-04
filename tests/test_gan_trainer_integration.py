import torch

from core.algorithm_initialization import initialize_builtin_algorithms
from core.algorithm_registry import algorithm_registry
from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer


def test_gan_trainer_uses_builtin_optimizer_registry():
    initialize_builtin_algorithms()

    model = GenerativeAdversarialNetwork(
        noise_dim=4,
        data_dim=3,
        hidden_dim=8,
    )

    generator_optimizer = algorithm_registry.build_algorithm(
        "adamw",
        model.generator,
        {"learning_rate": 0.001},
    )

    discriminator_optimizer = algorithm_registry.build_algorithm(
        "adamw",
        model.discriminator,
        {"learning_rate": 0.001},
    )

    trainer = GANTrainer(
        model,
        generator_optimizer,
        discriminator_optimizer,
    )

    metrics = trainer.train_step(torch.randn(16, 3))

    assert trainer.steps == 1
    assert metrics["steps"] == 1.0
    assert torch.isfinite(torch.tensor(metrics["generator_loss"]))
    assert torch.isfinite(torch.tensor(metrics["discriminator_loss"]))
