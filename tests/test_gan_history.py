import csv

import pytest

from core.learning.gan import GenerativeAdversarialNetwork
from core.learning.gan_trainer import GANTrainer
from core.learning.gan_training import GANTrainingRunner
from core.learning.gan_history import GANTrainingHistoryExporter


@pytest.fixture
def runner():
    import torch

    model = GenerativeAdversarialNetwork(8, 4, 16)

    trainer = GANTrainer(
        model,
        torch.optim.AdamW(model.generator.parameters(), lr=0.001),
        torch.optim.AdamW(model.discriminator.parameters(), lr=0.001),
    )

    result = GANTrainingRunner(trainer)
    result.history = [
        {
            "epoch": 1.0,
            "generator_loss": 0.72,
            "discriminator_loss": 0.69,
            "steps": 3.0,
            "samples": 10.0,
        }
    ]
    return result


def test_exports_csv_history(runner, tmp_path):
    output = tmp_path / "history.csv"

    GANTrainingHistoryExporter.export(runner, output)

    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["epoch"] == "1.0"
    assert rows[0]["generator_loss"] == "0.72"


def test_exports_empty_history(runner, tmp_path):
    runner.history = []
    output = tmp_path / "empty.csv"

    GANTrainingHistoryExporter.export(runner, output)

    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert rows == []


def test_creates_missing_directories(runner, tmp_path):
    output = tmp_path / "nested" / "folder" / "history.csv"

    GANTrainingHistoryExporter.export(runner, output)

    assert output.exists()


def test_rejects_invalid_runner():
    with pytest.raises(TypeError):
        GANTrainingHistoryExporter.export("invalid", "history.csv")


def test_rejects_invalid_path(runner):
    with pytest.raises(TypeError):
        GANTrainingHistoryExporter.export(runner, 123)


def test_rejects_invalid_history_entry(runner, tmp_path):
    runner.history = ["invalid"]

    with pytest.raises(TypeError):
        GANTrainingHistoryExporter.export(runner, tmp_path / "history.csv")


def test_rejects_missing_history_fields(runner, tmp_path):
    runner.history = [{"epoch": 1.0}]

    with pytest.raises(ValueError):
        GANTrainingHistoryExporter.export(runner, tmp_path / "history.csv")


def test_rejects_non_numeric_values(runner, tmp_path):
    runner.history[0]["generator_loss"] = "invalid"

    with pytest.raises(TypeError):
        GANTrainingHistoryExporter.export(runner, tmp_path / "history.csv")


def test_rejects_non_finite_values(runner, tmp_path):
    runner.history[0]["generator_loss"] = float("nan")

    with pytest.raises(ValueError):
        GANTrainingHistoryExporter.export(runner, tmp_path / "history.csv")


def test_does_not_create_file_for_invalid_history(runner, tmp_path):
    output = tmp_path / "history.csv"
    runner.history = [{"epoch": 1.0}]

    with pytest.raises(ValueError):
        GANTrainingHistoryExporter.export(runner, output)

    assert not output.exists()
