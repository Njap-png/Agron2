import torch
import pytest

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

    generator_optimizer = torch.optim.Adam(
        model.generator.parameters(),
        lr=0.001,
    )
    discriminator_optimizer = torch.optim.Adam(
        model.discriminator.parameters(),
        lr=0.001,
    )

    trainer = GANTrainer(
        model,
        generator_optimizer,
        discriminator_optimizer,
    )

    return GANTrainingRunner(trainer)


def sample_evaluation(epoch=1):
    return {
        "epoch": epoch,
        "real_score_mean": 0.8,
        "fake_score_mean": 0.3,
        "real_accuracy": 0.9,
        "fake_accuracy": 0.85,
        "discriminator_accuracy": 0.875,
        "feature_mean_l2_distance": 0.4,
        "feature_std_l2_distance": 0.2,
        "real_feature_std_mean": 0.7,
        "fake_feature_std_mean": 0.6,
        "feature_diversity_ratio": 0.85,
    }


def test_checkpoint_restores_evaluation_history(tmp_path):
    runner = create_runner()
    runner.evaluation_history = [
        sample_evaluation(1),
        sample_evaluation(2),
    ]

    checkpoint_path = tmp_path / "evaluation.pt"
    GANCheckpointManager.save(runner, checkpoint_path)

    restored_runner = create_runner()
    GANCheckpointManager.load(restored_runner, checkpoint_path)

    assert restored_runner.evaluation_history == [
        sample_evaluation(1),
        sample_evaluation(2),
    ]


def test_legacy_checkpoint_without_evaluation_history_loads(tmp_path):
    runner = create_runner()
    checkpoint_path = tmp_path / "legacy.pt"

    GANCheckpointManager.save(runner, checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    checkpoint.pop("evaluation_history")
    torch.save(checkpoint, checkpoint_path)

    restored_runner = create_runner()
    GANCheckpointManager.load(restored_runner, checkpoint_path)

    assert restored_runner.evaluation_history == []


def test_checkpoint_rejects_invalid_evaluation_history(tmp_path):
    runner = create_runner()
    checkpoint_path = tmp_path / "invalid.pt"

    GANCheckpointManager.save(runner, checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    checkpoint["evaluation_history"] = [{"epoch": 1}]
    torch.save(checkpoint, checkpoint_path)

    restored_runner = create_runner()

    with pytest.raises(ValueError, match="evaluation_history"):
        GANCheckpointManager.load(restored_runner, checkpoint_path)


def test_checkpoint_discovery_skips_invalid_evaluation_history(tmp_path):
    runner = create_runner()

    valid_path = tmp_path / "valid.pt"
    GANCheckpointManager.save(runner, valid_path)

    invalid_path = tmp_path / "invalid.pt"
    checkpoint = torch.load(
        valid_path,
        map_location="cpu",
        weights_only=True,
    )
    checkpoint["evaluation_history"] = [{"epoch": 1}]
    torch.save(checkpoint, invalid_path)

    assert GANCheckpointManager.find_latest(tmp_path) == valid_path
