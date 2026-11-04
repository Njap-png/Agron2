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

    return model, trainer


def test_trainer_initialization():
    model, trainer = create_trainer()

    assert trainer.model is model
    assert trainer.steps == 0


def test_train_step_returns_metrics():
    _, trainer = create_trainer()

    real_data = torch.randn(8, 3)
    metrics = trainer.train_step(real_data)

    assert "generator_loss" in metrics
    assert "discriminator_loss" in metrics
    assert "steps" in metrics


def test_train_step_losses_are_finite():
    _, trainer = create_trainer()

    metrics = trainer.train_step(torch.randn(8, 3))

    assert torch.isfinite(torch.tensor(metrics["generator_loss"]))
    assert torch.isfinite(torch.tensor(metrics["discriminator_loss"]))


def test_train_step_updates_generator():
    model, trainer = create_trainer()

    before = [
        parameter.detach().clone()
        for parameter in model.generator.parameters()
    ]

    trainer.train_step(torch.randn(8, 3))

    after = list(model.generator.parameters())

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )


def test_train_step_updates_discriminator():
    model, trainer = create_trainer()

    before = [
        parameter.detach().clone()
        for parameter in model.discriminator.parameters()
    ]

    trainer.train_step(torch.randn(8, 3))

    after = list(model.discriminator.parameters())

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )


def test_training_steps_increment():
    _, trainer = create_trainer()

    trainer.train_step(torch.randn(8, 3))
    trainer.train_step(torch.randn(8, 3))

    assert trainer.steps == 2


def test_discriminator_gradients_are_restored():
    model, trainer = create_trainer()

    trainer.train_step(torch.randn(8, 3))

    assert all(
        parameter.requires_grad
        for parameter in model.discriminator.parameters()
    )


def test_optimizer_parameters_are_independent():
    model, trainer = create_trainer()

    generator_ids = {
        id(parameter)
        for group in trainer.generator_optimizer.param_groups
        for parameter in group["params"]
    }

    discriminator_ids = {
        id(parameter)
        for group in trainer.discriminator_optimizer.param_groups
        for parameter in group["params"]
    }

    assert generator_ids.isdisjoint(discriminator_ids)


def test_invalid_model_is_rejected():
    with pytest.raises(TypeError):
        GANTrainer(
            torch.nn.Linear(3, 3),
            torch.optim.AdamW(torch.nn.Linear(3, 3).parameters()),
            torch.optim.AdamW(torch.nn.Linear(3, 3).parameters()),
        )


def test_invalid_real_data_type_is_rejected():
    _, trainer = create_trainer()

    with pytest.raises(TypeError):
        trainer.train_step([1.0, 2.0, 3.0])


def test_invalid_real_data_shape_is_rejected():
    _, trainer = create_trainer()

    with pytest.raises(ValueError):
        trainer.train_step(torch.randn(8, 4))


def test_empty_real_data_is_rejected():
    _, trainer = create_trainer()

    with pytest.raises(ValueError):
        trainer.train_step(torch.empty(0, 3))


def test_integer_real_data_is_rejected():
    _, trainer = create_trainer()

    with pytest.raises(TypeError):
        trainer.train_step(torch.ones(8, 3, dtype=torch.int64))


def test_non_finite_real_data_is_rejected():
    _, trainer = create_trainer()

    data = torch.randn(8, 3)
    data[0, 0] = float("nan")

    with pytest.raises(ValueError):
        trainer.train_step(data)


def test_incomplete_generator_optimizer_is_rejected():
    model = GenerativeAdversarialNetwork(4, 3, 8)

    generator_optimizer = torch.optim.AdamW(
        [next(model.generator.parameters())]
    )
    discriminator_optimizer = torch.optim.AdamW(
        model.discriminator.parameters()
    )

    with pytest.raises(ValueError):
        GANTrainer(model, generator_optimizer, discriminator_optimizer)


def test_incomplete_discriminator_optimizer_is_rejected():
    model = GenerativeAdversarialNetwork(4, 3, 8)

    generator_optimizer = torch.optim.AdamW(
        model.generator.parameters()
    )
    discriminator_optimizer = torch.optim.AdamW(
        [next(model.discriminator.parameters())]
    )

    with pytest.raises(ValueError):
        GANTrainer(model, generator_optimizer, discriminator_optimizer)
