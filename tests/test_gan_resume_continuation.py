import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer
from core.learning.gan_training import GANTrainingRunner
from core.learning.gan_checkpoint import GANCheckpointManager


def create_runner():
    model = GenerativeAdversarialNetwork(
        noise_dim=4,
        data_dim=3,
        hidden_dim=8,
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

    return GANTrainingRunner(trainer)


def test_training_continues_after_loading_latest_checkpoint(tmp_path):
    data = torch.randn(10, 3)
    checkpoint_path = tmp_path / "training.pt"

    original = create_runner()
    original.fit(
        data,
        epochs=1,
        batch_size=4,
        checkpoint_path=checkpoint_path,
    )

    saved_steps = original.trainer.steps

    resumed = create_runner()
    GANCheckpointManager.load_latest(resumed, tmp_path)

    resumed.fit(
        data,
        epochs=1,
        batch_size=4,
        checkpoint_path=checkpoint_path,
    )

    assert resumed.trainer.steps == saved_steps + 3
    assert len(resumed.history) == 2
    assert resumed.history[0]["epoch"] == 1
    assert resumed.history[1]["epoch"] == 2
