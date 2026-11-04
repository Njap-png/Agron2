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


def test_load_latest_restores_training_progress(tmp_path):
    original = create_runner()
    data = torch.randn(10, 3)

    checkpoint_path = tmp_path / "training.pt"

    original.fit(
        data,
        epochs=2,
        batch_size=4,
        checkpoint_path=checkpoint_path,
    )

    expected_steps = original.trainer.steps
    expected_history = original.history.copy()

    restored = create_runner()

    result = GANCheckpointManager.load_latest(
        restored,
        tmp_path,
    )

    assert result == checkpoint_path
    assert restored.trainer.steps == expected_steps
    assert restored.history == expected_history


def test_load_latest_returns_none_when_no_checkpoint_exists(tmp_path):
    runner = create_runner()

    result = GANCheckpointManager.load_latest(
        runner,
        tmp_path,
    )

    assert result is None
    assert runner.trainer.steps == 0
    assert runner.history == []


def test_load_latest_restores_model_weights(tmp_path):
    original = create_runner()
    checkpoint_path = tmp_path / "model.pt"

    GANCheckpointManager.save(original, checkpoint_path)

    restored = create_runner()

    result = GANCheckpointManager.load_latest(
        restored,
        tmp_path,
    )

    assert result == checkpoint_path

    for original_parameter, restored_parameter in zip(
        original.trainer.model.parameters(),
        restored.trainer.model.parameters(),
    ):
        assert torch.equal(original_parameter, restored_parameter)
