import logging

import pytest
import torch

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer


def create_trainer():
    torch.manual_seed(42)

    model = GenerativeAdversarialNetwork(
        noise_dim=4,
        data_dim=3,
        hidden_dim=8,
    )

    trainer = GANTrainer(
        model,
        torch.optim.AdamW(model.generator.parameters(), lr=0.001),
        torch.optim.AdamW(model.discriminator.parameters(), lr=0.001),
    )

    return trainer


def test_successful_training_step_is_logged(caplog):
    trainer = create_trainer()

    with caplog.at_level(
        logging.INFO,
        logger="agron.learning.gan_trainer",
    ):
        metrics = trainer.train_step(torch.randn(8, 3))

    assert metrics["steps"] == 1.0
    assert any(
        "completed" in record.message
        for record in caplog.records
    )


def test_training_step_start_is_logged(caplog):
    trainer = create_trainer()

    with caplog.at_level(
        logging.DEBUG,
        logger="agron.learning.gan_trainer",
    ):
        trainer.train_step(torch.randn(8, 3))

    assert any(
        "Starting GAN training step" in record.message
        for record in caplog.records
    )


def test_training_failure_is_logged_and_reraised(caplog):
    trainer = create_trainer()

    with caplog.at_level(
        logging.ERROR,
        logger="agron.learning.gan_trainer",
    ):
        with pytest.raises(TypeError, match="real_data"):
            trainer.train_step([1.0, 2.0, 3.0])

    assert any(
        "GAN training step" in record.message
        and "failed" in record.message
        for record in caplog.records
    )

    assert any(
        record.exc_info is not None
        for record in caplog.records
    )

    assert trainer.steps == 0
