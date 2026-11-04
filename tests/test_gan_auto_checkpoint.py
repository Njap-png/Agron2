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


def test_runner_saves_checkpoint_after_every_epoch(tmp_path, monkeypatch):
    runner = create_runner()
    data = torch.randn(10, 3)
    checkpoint_path = tmp_path / "gan.pt"

    saved_steps = []
    original_save = GANCheckpointManager.save

    def tracking_save(runner_to_save, path):
        saved_steps.append(runner_to_save.trainer.steps)
        return original_save(runner_to_save, path)

    monkeypatch.setattr(GANCheckpointManager, "save", tracking_save)

    runner.fit(
        data,
        epochs=3,
        batch_size=4,
        shuffle=False,
        checkpoint_path=checkpoint_path,
    )

    assert len(saved_steps) == 3
    assert saved_steps == [3, 6, 9]
    assert checkpoint_path.is_file()


def test_runner_without_checkpoint_path_does_not_save(
    tmp_path,
    monkeypatch,
):
    runner = create_runner()
    data = torch.randn(10, 3)

    def unexpected_save(*args, **kwargs):
        raise AssertionError("Checkpoint should not be saved")

    monkeypatch.setattr(GANCheckpointManager, "save", unexpected_save)

    history = runner.fit(
        data,
        epochs=2,
        batch_size=5,
        shuffle=False,
    )

    assert len(history) == 2


def test_automatic_checkpoint_contains_completed_epoch_history(tmp_path):
    runner = create_runner()
    data = torch.randn(10, 3)
    checkpoint_path = tmp_path / "gan.pt"

    runner.fit(
        data,
        epochs=2,
        batch_size=5,
        shuffle=False,
        checkpoint_path=checkpoint_path,
    )

    restored = create_runner()
    GANCheckpointManager.load(restored, checkpoint_path)

    assert len(restored.history) == 2
    assert restored.trainer.steps == runner.trainer.steps
    assert restored.history == runner.history
