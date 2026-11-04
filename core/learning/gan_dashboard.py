from collections.abc import Mapping
from math import isfinite

from rich.console import Console
from rich.live import Live
from rich.table import Table


class GANLiveDashboard:
    """Displays live GAN training progress in the terminal."""

    REQUIRED_FIELDS = (
        "epoch",
        "total_epochs",
        "batch",
        "total_batches",
        "generator_loss",
        "discriminator_loss",
        "steps",
        "samples_processed",
        "total_samples",
    )

    def __init__(self, console: Console | None = None):
        self.console = console or Console()
        self.live = None
        self.last_progress = None

    def __enter__(self):
        if self.live is not None:
            raise RuntimeError("Dashboard is already running")

        self.live = Live(
            self._build_table(None),
            console=self.console,
            refresh_per_second=10,
            auto_refresh=False,
        )
        self.live.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.live is not None:
            self.live.stop()
            self.live = None

        return False

    def __call__(self, progress: Mapping):
        if self.live is None:
            raise RuntimeError(
                "Use GANLiveDashboard inside a with statement"
            )

        self._validate_progress(progress)
        self.last_progress = dict(progress)

        self.live.update(self._build_table(self.last_progress), refresh=True)

    @classmethod
    def _validate_progress(cls, progress):
        if not isinstance(progress, Mapping):
            raise TypeError("progress must be a mapping")

        missing = [
            field for field in cls.REQUIRED_FIELDS
            if field not in progress
        ]

        if missing:
            raise ValueError(
                f"progress is missing required fields: {missing}"
            )

        for field in cls.REQUIRED_FIELDS:
            value = progress[field]

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"progress field '{field}' must be numeric")

            if not isfinite(value):
                raise ValueError(
                    f"progress field '{field}' must be finite"
                )

        if progress["total_epochs"] <= 0:
            raise ValueError("total_epochs must be positive")

        if progress["total_batches"] <= 0:
            raise ValueError("total_batches must be positive")

        if progress["total_samples"] <= 0:
            raise ValueError("total_samples must be positive")

        if not 0 <= progress["epoch"] <= progress["total_epochs"]:
            raise ValueError("epoch is outside the valid range")

        if not 0 <= progress["batch"] <= progress["total_batches"]:
            raise ValueError("batch is outside the valid range")

        if not 0 <= progress["samples_processed"] <= progress["total_samples"]:
            raise ValueError("samples_processed is outside the valid range")

    @staticmethod
    def _build_table(progress):
        table = Table(
            title="Agron 2.0 — GAN Training",
            show_header=True,
            header_style="bold cyan",
        )

        table.add_column("Metric", style="bold")
        table.add_column("Current value", justify="right")

        if progress is None:
            table.add_row("Status", "Waiting for training progress...")
            return table

        epoch = int(progress["epoch"])
        total_epochs = int(progress["total_epochs"])
        batch = int(progress["batch"])
        total_batches = int(progress["total_batches"])

        samples = int(progress["samples_processed"])
        total_samples = int(progress["total_samples"])

        percentage = 100 * samples / total_samples

        table.add_row("Epoch", f"{epoch} / {total_epochs}")
        table.add_row("Batch", f"{batch} / {total_batches}")
        table.add_row(
            "Generator loss",
            f"{progress['generator_loss']:.6f}",
        )
        table.add_row(
            "Discriminator loss",
            f"{progress['discriminator_loss']:.6f}",
        )
        table.add_row("Training steps", str(int(progress["steps"])))
        table.add_row(
            "Samples processed",
            f"{samples} / {total_samples}",
        )
        table.add_row("Progress", f"{percentage:.1f}%")

        return table
