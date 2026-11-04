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


def test_find_latest_returns_newest_valid_checkpoint(tmp_path):
    first = create_runner()
    second = create_runner()

    first_path = tmp_path / "first.pt"
    second_path = tmp_path / "second.pt"

    GANCheckpointManager.save(first, first_path)
    GANCheckpointManager.save(second, second_path)

    import os
    os.utime(first_path, (100, 100))
    os.utime(second_path, (200, 200))

    assert GANCheckpointManager.find_latest(tmp_path) == second_path


def test_find_latest_ignores_invalid_checkpoint(tmp_path):
    valid_runner = create_runner()
    valid_path = tmp_path / "valid.pt"

    GANCheckpointManager.save(valid_runner, valid_path)

    invalid_path = tmp_path / "invalid.pt"
    torch.save({"wrong": "format"}, invalid_path)

    import os
    os.utime(valid_path, (100, 100))
    os.utime(invalid_path, (200, 200))

    assert GANCheckpointManager.find_latest(tmp_path) == valid_path


def test_find_latest_ignores_temporary_files(tmp_path):
    runner = create_runner()
    valid_path = tmp_path / "valid.pt"

    GANCheckpointManager.save(runner, valid_path)

    temporary_path = tmp_path / "interrupted.pt.tmp"
    torch.save({"format_version": 1}, temporary_path)

    assert GANCheckpointManager.find_latest(tmp_path) == valid_path


def test_find_latest_returns_none_when_no_valid_checkpoint(tmp_path):
    torch.save({"invalid": True}, tmp_path / "invalid.pt")

    assert GANCheckpointManager.find_latest(tmp_path) is None


def test_find_latest_returns_none_for_missing_directory(tmp_path):
    missing = tmp_path / "missing"

    assert GANCheckpointManager.find_latest(missing) is None


def test_find_latest_rejects_file_instead_of_directory(tmp_path):
    file_path = tmp_path / "not_a_directory.txt"
    file_path.write_text("test", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        GANCheckpointManager.find_latest(file_path)
