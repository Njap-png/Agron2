import copy

import pytest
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


def train_runner(runner):
    data = torch.randn(10, 3)
    runner.fit(data, epochs=2, batch_size=4, shuffle=False)


def test_checkpoint_saves_to_requested_path(tmp_path):
    runner = create_runner()
    train_runner(runner)

    path = tmp_path / "checkpoints" / "gan.pt"
    result = GANCheckpointManager.save(runner, path)

    assert result == path
    assert path.is_file()


def test_checkpoint_does_not_leave_temporary_file(tmp_path):
    runner = create_runner()
    train_runner(runner)

    path = tmp_path / "gan.pt"
    GANCheckpointManager.save(runner, path)

    assert not path.with_name(path.name + ".tmp").exists()


def test_checkpoint_restores_training_steps(tmp_path):
    original = create_runner()
    train_runner(original)

    path = tmp_path / "gan.pt"
    GANCheckpointManager.save(original, path)

    restored = create_runner()
    GANCheckpointManager.load(restored, path)

    assert restored.trainer.steps == original.trainer.steps


def test_checkpoint_restores_training_history(tmp_path):
    original = create_runner()
    train_runner(original)

    path = tmp_path / "gan.pt"
    GANCheckpointManager.save(original, path)

    restored = create_runner()
    GANCheckpointManager.load(restored, path)

    assert restored.history == original.history


def test_checkpoint_restores_model_parameters(tmp_path):
    original = create_runner()
    train_runner(original)

    expected = {
        name: parameter.detach().clone()
        for name, parameter in original.trainer.model.state_dict().items()
    }

    path = tmp_path / "gan.pt"
    GANCheckpointManager.save(original, path)

    restored = create_runner()
    GANCheckpointManager.load(restored, path)

    for name, parameter in restored.trainer.model.state_dict().items():
        assert torch.equal(parameter, expected[name])


def test_checkpoint_restores_optimizer_states(tmp_path):
    original = create_runner()
    train_runner(original)

    path = tmp_path / "gan.pt"
    GANCheckpointManager.save(original, path)

    restored = create_runner()
    GANCheckpointManager.load(restored, path)

    original_generator_state = (
        original.trainer.generator_optimizer.state_dict()
    )
    restored_generator_state = (
        restored.trainer.generator_optimizer.state_dict()
    )

    original_discriminator_state = (
        original.trainer.discriminator_optimizer.state_dict()
    )
    restored_discriminator_state = (
        restored.trainer.discriminator_optimizer.state_dict()
    )

    assert original_generator_state["state"].keys() == (
        restored_generator_state["state"].keys()
    )
    assert original_discriminator_state["state"].keys() == (
        restored_discriminator_state["state"].keys()
    )

    for optimizer_state, restored_state in (
        (original_generator_state, restored_generator_state),
        (original_discriminator_state, restored_discriminator_state),
    ):
        for parameter_id, state in optimizer_state["state"].items():
            restored_parameter_state = restored_state["state"][parameter_id]

            for key, value in state.items():
                restored_value = restored_parameter_state[key]

                if isinstance(value, torch.Tensor):
                    assert torch.equal(value, restored_value)
                else:
                    assert value == restored_value


def test_checkpoint_can_resume_training(tmp_path):
    original = create_runner()
    train_runner(original)

    path = tmp_path / "gan.pt"
    GANCheckpointManager.save(original, path)

    restored = create_runner()
    GANCheckpointManager.load(restored, path)

    previous_steps = restored.trainer.steps
    previous_epochs = len(restored.history)

    restored.fit(
        torch.randn(6, 3),
        epochs=1,
        batch_size=3,
        shuffle=False,
    )

    assert restored.trainer.steps == previous_steps + 2
    assert len(restored.history) == previous_epochs + 1
    assert restored.history[-1]["epoch"] == float(previous_epochs + 1)


def test_checkpoint_rejects_invalid_runner():
    with pytest.raises(TypeError):
        GANCheckpointManager.save(object(), "unused.pt")


def test_checkpoint_rejects_missing_file(tmp_path):
    runner = create_runner()

    with pytest.raises(FileNotFoundError):
        GANCheckpointManager.load(runner, tmp_path / "missing.pt")


def test_checkpoint_rejects_invalid_runner_on_load(tmp_path):
    with pytest.raises(TypeError):
        GANCheckpointManager.load(object(), tmp_path / "unused.pt")


def test_checkpoint_rejects_unsupported_version(tmp_path):
    runner = create_runner()
    path = tmp_path / "invalid.pt"

    torch.save(
        {
            "format_version": 999,
            "model_state": {},
            "generator_optimizer_state": {},
            "discriminator_optimizer_state": {},
            "trainer_steps": 0,
            "history": [],
        },
        path,
    )

    with pytest.raises(ValueError, match="Unsupported checkpoint"):
        GANCheckpointManager.load(runner, path)


def test_checkpoint_rejects_missing_fields(tmp_path):
    runner = create_runner()
    path = tmp_path / "invalid.pt"

    torch.save({"format_version": 1}, path)

    with pytest.raises(ValueError, match="missing required fields"):
        GANCheckpointManager.load(runner, path)


def test_checkpoint_rejects_invalid_step_count(tmp_path):
    runner = create_runner()
    path = tmp_path / "invalid.pt"

    torch.save(
        {
            "format_version": 1,
            "model_config": {
                "noise_dim": runner.trainer.model.noise_dim,
                "data_dim": runner.trainer.model.data_dim,
                "hidden_dim": runner.trainer.model.hidden_dim,
            },
            "model_state": runner.trainer.model.state_dict(),
            "generator_optimizer_state": (
                runner.trainer.generator_optimizer.state_dict()
            ),
            "discriminator_optimizer_state": (
                runner.trainer.discriminator_optimizer.state_dict()
            ),
            "trainer_steps": -1,
            "history": [],
        },
        path,
    )

    with pytest.raises(ValueError, match="trainer_steps"):
        GANCheckpointManager.load(runner, path)


def test_checkpoint_rejects_invalid_history(tmp_path):
    runner = create_runner()
    path = tmp_path / "invalid.pt"

    torch.save(
        {
            "format_version": 1,
            "model_config": {
                "noise_dim": runner.trainer.model.noise_dim,
                "data_dim": runner.trainer.model.data_dim,
                "hidden_dim": runner.trainer.model.hidden_dim,
            },
            "model_state": runner.trainer.model.state_dict(),
            "generator_optimizer_state": (
                runner.trainer.generator_optimizer.state_dict()
            ),
            "discriminator_optimizer_state": (
                runner.trainer.discriminator_optimizer.state_dict()
            ),
            "trainer_steps": 0,
            "history": "not a list",
        },
        path,
    )

    with pytest.raises(ValueError, match="history must be a list"):
        GANCheckpointManager.load(runner, path)



def test_checkpoint_rejects_incompatible_architecture(tmp_path):
    original = create_runner()
    train_runner(original)

    path = tmp_path / "gan.pt"
    GANCheckpointManager.save(original, path)

    different_model = GenerativeAdversarialNetwork(
        noise_dim=5,
        data_dim=3,
        hidden_dim=8,
    )

    generator_optimizer = torch.optim.AdamW(
        different_model.generator.parameters(),
        lr=0.001,
    )

    discriminator_optimizer = torch.optim.AdamW(
        different_model.discriminator.parameters(),
        lr=0.001,
    )

    different_trainer = GANTrainer(
        different_model,
        generator_optimizer,
        discriminator_optimizer,
    )

    different_runner = GANTrainingRunner(different_trainer)

    with pytest.raises(ValueError, match="architecture"):
        GANCheckpointManager.load(different_runner, path)


def test_checkpoint_saves_advanced_evaluation_history(tmp_path):
    runner = create_runner()
    runner.advanced_evaluation_history = [
        {
            "epoch": 1.0,
            "frechet_feature_distance": 0.75,
        }
    ]

    path = tmp_path / "gan.pt"
    GANCheckpointManager.save(runner, path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["advanced_evaluation_history"] == (
        runner.advanced_evaluation_history
    )


def test_checkpoint_restores_advanced_evaluation_history(tmp_path):
    original = create_runner()
    original.advanced_evaluation_history = [
        {
            "epoch": 1.0,
            "frechet_feature_distance": 0.75,
        },
        {
            "epoch": 2.0,
            "frechet_feature_distance": 0.42,
        },
    ]

    path = tmp_path / "gan.pt"
    GANCheckpointManager.save(original, path)

    restored = create_runner()
    GANCheckpointManager.load(restored, path)

    assert (
        restored.advanced_evaluation_history
        == original.advanced_evaluation_history
    )


@pytest.mark.parametrize(
    "invalid_history",
    [
        [{"epoch": 0, "frechet_feature_distance": 0.5}],
        [{"epoch": 1, "frechet_feature_distance": -0.5}],
        [{"epoch": 1, "frechet_feature_distance": float("nan")}],
        [{"epoch": 1, "frechet_feature_distance": float("inf")}],
        [{"epoch": 1, "frechet_feature_distance": True}],
        [{"epoch": 1}],
        [{"epoch": 1, "frechet_feature_distance": 0.5, "extra": 1}],
    ],
)
def test_checkpoint_rejects_invalid_advanced_evaluation_history(
    tmp_path,
    invalid_history,
):
    runner = create_runner()
    path = tmp_path / "gan.pt"

    GANCheckpointManager.save(runner, path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )
    checkpoint["advanced_evaluation_history"] = invalid_history
    torch.save(checkpoint, path)

    with pytest.raises(ValueError, match="advanced_evaluation_history"):
        GANCheckpointManager.load(create_runner(), path)


def test_checkpoint_restores_advanced_evaluation_history(tmp_path):
    original = create_runner()
    original.advanced_evaluation_history = [
        {
            "epoch": 1.0,
            "frechet_feature_distance": 0.125,
        },
        {
            "epoch": 2.0,
            "frechet_feature_distance": 0.087,
        },
    ]

    path = tmp_path / "gan_advanced.pt"
    GANCheckpointManager.save(original, path)

    restored = create_runner()
    GANCheckpointManager.load(restored, path)

    assert (
        restored.advanced_evaluation_history
        == original.advanced_evaluation_history
    )
