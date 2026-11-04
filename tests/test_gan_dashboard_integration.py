import torch

from rich.console import Console

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer
from core.learning.gan_training import GANTrainingRunner
from core.learning.gan_dashboard import GANLiveDashboard


def test_gan_dashboard_integrates_with_training():
    torch.manual_seed(42)

    model = GenerativeAdversarialNetwork(
        noise_dim=8,
        data_dim=4,
        hidden_dim=16,
    )

    generator_optimizer = torch.optim.AdamW(
        model.generator.parameters(),
        lr=0.001,
    )

    discriminator_optimizer = torch.optim.AdamW(
        model.discriminator.parameters(),
        lr=0.001,
    )

    trainer = GANTrainer(
        model,
        generator_optimizer,
        discriminator_optimizer,
    )

    runner = GANTrainingRunner(trainer)
    data = torch.randn(10, 4)

    with GANLiveDashboard(Console()) as dashboard:
        history = runner.fit(
            data=data,
            epochs=2,
            batch_size=4,
            shuffle=False,
            progress_callback=dashboard,
        )

    assert len(history) == 2
    assert trainer.steps == 6
    assert dashboard.last_progress["epoch"] == 2
    assert dashboard.last_progress["batch"] == 3
    assert dashboard.last_progress["total_batches"] == 3
    assert dashboard.last_progress["samples_processed"] == 10

    print("GAN DASHBOARD INTEGRATION PASSED")


if __name__ == "__main__":
    test_gan_dashboard_integrates_with_training()
