import pytest
import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer
from core.learning.gan_training import GANTrainingRunner
from core.learning.gan_monitor import GANTrainingMonitor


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


def test_monitor_empty_history():
    runner = create_runner()
    monitor = GANTrainingMonitor(runner)

    assert monitor.latest() is None
    assert monitor.summary()["completed_epochs"] == 0
    assert monitor.loss_history() == []


def test_monitor_reports_training_progress():
    runner = create_runner()
    runner.fit(torch.randn(10, 3), epochs=2, batch_size=4)

    monitor = GANTrainingMonitor(runner)
    summary = monitor.summary()

    assert summary["completed_epochs"] == 2
    assert summary["steps"] == 6
    assert summary["samples"] == 20
    assert summary["generator_loss"] > 0
    assert summary["discriminator_loss"] > 0


def test_monitor_latest_returns_last_epoch():
    runner = create_runner()
    runner.fit(torch.randn(8, 3), epochs=2, batch_size=4)

    monitor = GANTrainingMonitor(runner)

    assert monitor.latest()["epoch"] == 2.0


def test_monitor_returns_loss_history():
    runner = create_runner()
    runner.fit(torch.randn(8, 3), epochs=3, batch_size=4)

    history = GANTrainingMonitor(runner).loss_history()

    assert len(history) == 3
    assert history[-1]["epoch"] == 3.0
    assert "generator_loss" in history[0]
    assert "discriminator_loss" in history[0]


def test_monitor_does_not_modify_original_history():
    runner = create_runner()
    runner.fit(torch.randn(8, 3), epochs=2, batch_size=4)

    original_history = [entry.copy() for entry in runner.history]

    monitor = GANTrainingMonitor(runner)
    monitor.latest()
    monitor.summary()
    monitor.loss_history()

    assert runner.history == original_history


def test_monitor_rejects_invalid_runner():
    with pytest.raises(TypeError):
        GANTrainingMonitor(object())


def test_monitor_rejects_missing_metrics():
    runner = create_runner()
    runner.history = [{"epoch": 1.0}]

    with pytest.raises(ValueError):
        GANTrainingMonitor(runner).summary()


def test_monitor_rejects_non_finite_metrics():
    runner = create_runner()
    runner.history = [{
        "epoch": 1.0,
        "generator_loss": float("inf"),
        "discriminator_loss": 0.5,
        "steps": 1.0,
        "samples": 4.0,
    }]

    with pytest.raises(ValueError):
        GANTrainingMonitor(runner).summary()
