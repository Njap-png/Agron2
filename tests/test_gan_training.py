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


def test_runner_initializes():
    runner = create_runner()

    assert isinstance(runner, GANTrainingRunner)
    assert runner.history == []
    assert runner.trainer.steps == 0


def test_runner_trains_multiple_epochs():
    runner = create_runner()
    data = torch.randn(10, 3)

    history = runner.fit(data, epochs=2, batch_size=4, shuffle=False)

    assert len(history) == 2
    assert runner.trainer.steps == 6


def test_runner_handles_final_smaller_batch():
    runner = create_runner()
    data = torch.randn(10, 3)

    history = runner.fit(data, epochs=1, batch_size=4, shuffle=False)

    assert history[0]["samples"] == 10.0
    assert runner.trainer.steps == 3


def test_runner_records_epoch_numbers():
    runner = create_runner()

    history = runner.fit(
        torch.randn(8, 3),
        epochs=3,
        batch_size=4,
        shuffle=False,
    )

    assert [item["epoch"] for item in history] == [1.0, 2.0, 3.0]


def test_runner_records_finite_losses():
    runner = create_runner()

    history = runner.fit(
        torch.randn(8, 3),
        epochs=2,
        batch_size=4,
    )

    for metrics in history:
        assert torch.isfinite(torch.tensor(metrics["generator_loss"]))
        assert torch.isfinite(torch.tensor(metrics["discriminator_loss"]))


def test_runner_records_total_training_steps():
    runner = create_runner()

    history = runner.fit(
        torch.randn(12, 3),
        epochs=2,
        batch_size=5,
        shuffle=False,
    )

    assert history[0]["steps"] == 3.0
    assert history[1]["steps"] == 6.0
    assert runner.trainer.steps == 6


def test_runner_processes_all_samples():
    runner = create_runner()
    data = torch.randn(11, 3)

    history = runner.fit(data, epochs=1, batch_size=4)

    assert history[0]["samples"] == 11.0


def test_runner_accumulates_history_across_calls():
    runner = create_runner()
    data = torch.randn(8, 3)

    runner.fit(data, epochs=2, batch_size=4)
    history = runner.fit(data, epochs=1, batch_size=4)

    assert len(history) == 3
    assert [item["epoch"] for item in history] == [1.0, 2.0, 3.0]


def test_runner_rejects_invalid_trainer():
    with pytest.raises(TypeError):
        GANTrainingRunner(object())


def test_runner_rejects_non_tensor_data():
    runner = create_runner()

    with pytest.raises(TypeError):
        runner.fit([[1.0, 2.0, 3.0]], epochs=1, batch_size=1)


@pytest.mark.parametrize(
    "data",
    [
        torch.randn(4, 2),
        torch.randn(4, 3, 1),
        torch.empty(0, 3),
    ],
)
def test_runner_rejects_invalid_data_shapes(data):
    runner = create_runner()

    with pytest.raises(ValueError):
        runner.fit(data, epochs=1, batch_size=2)


def test_runner_rejects_integer_data():
    runner = create_runner()

    with pytest.raises(TypeError):
        runner.fit(torch.ones(4, 3, dtype=torch.int64), epochs=1, batch_size=2)


def test_runner_rejects_non_finite_data():
    runner = create_runner()
    data = torch.randn(4, 3)
    data[0, 0] = float("nan")

    with pytest.raises(ValueError):
        runner.fit(data, epochs=1, batch_size=2)


@pytest.mark.parametrize("epochs", [0, -1, 1.5, True])
def test_runner_rejects_invalid_epoch_counts(epochs):
    runner = create_runner()

    with pytest.raises(ValueError):
        runner.fit(torch.randn(4, 3), epochs=epochs, batch_size=2)


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_runner_rejects_invalid_batch_sizes(batch_size):
    runner = create_runner()

    with pytest.raises(ValueError):
        runner.fit(torch.randn(4, 3), epochs=1, batch_size=batch_size)


def test_runner_rejects_invalid_shuffle_type():
    runner = create_runner()

    with pytest.raises(TypeError):
        runner.fit(
            torch.randn(4, 3),
            epochs=1,
            batch_size=2,
            shuffle=1,
        )
