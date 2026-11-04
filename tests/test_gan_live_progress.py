import pytest
import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer
from core.learning.gan_training import GANTrainingRunner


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


def test_progress_callback_reports_every_batch():
    runner = create_runner()
    progress = []

    runner.fit(
        torch.randn(10, 3),
        epochs=2,
        batch_size=4,
        shuffle=False,
        progress_callback=progress.append,
    )

    assert len(progress) == 6
    assert progress[0]["epoch"] == 1.0
    assert progress[0]["batch"] == 1.0
    assert progress[0]["total_batches"] == 3.0
    assert progress[2]["batch"] == 3.0
    assert progress[3]["epoch"] == 2.0
    assert progress[-1]["samples_processed"] == 10.0


def test_progress_callback_reports_losses_and_steps():
    runner = create_runner()
    progress = []

    runner.fit(
        torch.randn(8, 3),
        epochs=1,
        batch_size=4,
        progress_callback=progress.append,
    )

    for event in progress:
        assert event["generator_loss"] > 0
        assert event["discriminator_loss"] > 0
        assert event["steps"] >= 1


def test_progress_callback_is_optional():
    runner = create_runner()

    history = runner.fit(
        torch.randn(8, 3),
        epochs=1,
        batch_size=4,
    )

    assert len(history) == 1


def test_progress_callback_rejects_non_callable():
    runner = create_runner()

    with pytest.raises(TypeError):
        runner.fit(
            torch.randn(8, 3),
            epochs=1,
            batch_size=4,
            progress_callback="invalid",
        )


def test_progress_callback_receives_total_epoch_count():
    runner = create_runner()
    progress = []

    runner.fit(
        torch.randn(8, 3),
        epochs=3,
        batch_size=4,
        progress_callback=progress.append,
    )

    assert all(event["total_epochs"] == 3.0 for event in progress)


def test_progress_callback_failure_stops_training():
    runner = create_runner()

    def failing_callback(metrics):
        raise RuntimeError("Callback failed")

    with pytest.raises(RuntimeError, match="Callback failed"):
        runner.fit(
            torch.randn(8, 3),
            epochs=2,
            batch_size=4,
            progress_callback=failing_callback,
        )

    assert runner.trainer.steps == 1
    assert runner.history == []
