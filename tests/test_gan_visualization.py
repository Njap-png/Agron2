import csv

import pytest
from PIL import Image

from core.learning.gan_visualization import GANTrainingVisualizer


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "history.csv"

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "generator_loss",
                "discriminator_loss",
                "steps",
                "samples",
            ],
        )
        writer.writeheader()
        writer.writerows([
            {
                "epoch": 1,
                "generator_loss": 0.9,
                "discriminator_loss": 0.7,
                "steps": 3,
                "samples": 10,
            },
            {
                "epoch": 2,
                "generator_loss": 0.8,
                "discriminator_loss": 0.65,
                "steps": 6,
                "samples": 10,
            },
        ])

    return path


def test_generates_valid_png(csv_file, tmp_path):
    output = tmp_path / "chart.png"

    result = GANTrainingVisualizer.plot_losses(csv_file, output)

    assert result.exists()
    assert result.stat().st_size > 0

    with Image.open(result) as image:
        assert image.format == "PNG"
        image.verify()


def test_creates_missing_output_directories(csv_file, tmp_path):
    output = tmp_path / "nested" / "charts" / "loss.png"

    GANTrainingVisualizer.plot_losses(csv_file, output)

    assert output.exists()


def test_rejects_missing_csv(tmp_path):
    with pytest.raises(FileNotFoundError):
        GANTrainingVisualizer.plot_losses(
            tmp_path / "missing.csv",
            tmp_path / "chart.png",
        )


def test_rejects_invalid_csv_path_type(tmp_path):
    with pytest.raises(TypeError):
        GANTrainingVisualizer.plot_losses(
            123,
            tmp_path / "chart.png",
        )


def test_rejects_missing_csv_columns(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text("epoch,generator_loss\n1,0.5\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing fields"):
        GANTrainingVisualizer.plot_losses(path, tmp_path / "chart.png")


def test_rejects_empty_history(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text(
        "epoch,generator_loss,discriminator_loss\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no training history"):
        GANTrainingVisualizer.plot_losses(path, tmp_path / "chart.png")


def test_rejects_invalid_numeric_values(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text(
        "epoch,generator_loss,discriminator_loss\n1,invalid,0.5\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid numeric"):
        GANTrainingVisualizer.plot_losses(path, tmp_path / "chart.png")


def test_rejects_non_finite_values(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text(
        "epoch,generator_loss,discriminator_loss\n1,nan,0.5\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Non-finite"):
        GANTrainingVisualizer.plot_losses(path, tmp_path / "chart.png")


def test_rejects_non_positive_epoch(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text(
        "epoch,generator_loss,discriminator_loss\n0,0.5,0.6\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Epoch must be positive"):
        GANTrainingVisualizer.plot_losses(path, tmp_path / "chart.png")


def test_rejects_non_png_output(csv_file, tmp_path):
    with pytest.raises(ValueError, match="png extension"):
        GANTrainingVisualizer.plot_losses(
            csv_file,
            tmp_path / "chart.jpg",
        )


def test_rejects_invalid_output_path_type(csv_file):
    with pytest.raises(TypeError):
        GANTrainingVisualizer.plot_losses(csv_file, 123)
