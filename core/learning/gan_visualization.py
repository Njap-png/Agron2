import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


class GANTrainingVisualizer:
    """Creates training-loss charts from exported GAN history."""

    REQUIRED_FIELDS = (
        "epoch",
        "generator_loss",
        "discriminator_loss",
    )

    @classmethod
    def _read_history(cls, csv_path):
        if not isinstance(csv_path, (str, Path)):
            raise TypeError("csv_path must be a string or Path")

        path = Path(csv_path)

        if not path.is_file():
            raise FileNotFoundError(path)

        rows = []

        with path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError("CSV file must contain headers")

            missing = [
                field for field in cls.REQUIRED_FIELDS
                if field not in reader.fieldnames
            ]

            if missing:
                raise ValueError(f"CSV is missing fields: {missing}")

            for line_number, row in enumerate(reader, start=2):
                try:
                    epoch = float(row["epoch"])
                    generator_loss = float(row["generator_loss"])
                    discriminator_loss = float(row["discriminator_loss"])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid numeric value on CSV line {line_number}"
                    ) from error

                values = (epoch, generator_loss, discriminator_loss)

                if not all(math.isfinite(value) for value in values):
                    raise ValueError(
                        f"Non-finite value on CSV line {line_number}"
                    )

                if epoch <= 0:
                    raise ValueError(
                        f"Epoch must be positive on CSV line {line_number}"
                    )

                rows.append(values)

        if not rows:
            raise ValueError("CSV contains no training history")

        return rows

    @classmethod
    def plot_losses(cls, csv_path, output_path):
        rows = cls._read_history(csv_path)

        if not isinstance(output_path, (str, Path)):
            raise TypeError("output_path must be a string or Path")

        destination = Path(output_path)

        if destination.suffix.lower() != ".png":
            raise ValueError("output_path must have a .png extension")

        destination.parent.mkdir(parents=True, exist_ok=True)

        epochs = [row[0] for row in rows]
        generator_losses = [row[1] for row in rows]
        discriminator_losses = [row[2] for row in rows]

        figure, axis = plt.subplots(figsize=(10, 6))

        try:
            axis.plot(
                epochs,
                generator_losses,
                marker="o",
                label="Generator loss",
            )

            axis.plot(
                epochs,
                discriminator_losses,
                marker="s",
                label="Discriminator loss",
            )

            axis.set_title("Agron 2.0 — GAN Training Loss")
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Loss")
            axis.legend()
            axis.grid(True, alpha=0.3)

            figure.tight_layout()
            figure.savefig(destination, dpi=150)
        finally:
            plt.close(figure)

        return destination
