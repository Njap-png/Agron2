from collections.abc import Mapping


class GANTrainingMonitor:
    """Provides summaries and progress information from GAN training history."""

    REQUIRED_METRICS = {
        "epoch",
        "generator_loss",
        "discriminator_loss",
        "steps",
        "samples",
    }

    def __init__(self, runner):
        from core.learning.gan_training import GANTrainingRunner

        if not isinstance(runner, GANTrainingRunner):
            raise TypeError("runner must be a GANTrainingRunner")

        self.runner = runner

    def _validated_history(self):
        history = self.runner.history

        if not isinstance(history, list):
            raise ValueError("Training history must be a list")

        validated = []

        for entry in history:
            if not isinstance(entry, Mapping):
                raise ValueError("Training history contains an invalid entry")

            if not self.REQUIRED_METRICS.issubset(entry):
                raise ValueError("Training history is missing required metrics")

            metrics = {}

            for key in self.REQUIRED_METRICS:
                value = entry[key]

                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"Metric {key} must be numeric")

                if value != value or value in (float("inf"), float("-inf")):
                    raise ValueError(f"Metric {key} must be finite")

                metrics[key] = float(value)

            validated.append(metrics)

        return validated

    def latest(self):
        """Return the most recently completed epoch, or None."""
        history = self._validated_history()

        if not history:
            return None

        return history[-1].copy()

    def summary(self):
        """Return a summary of the training progress."""
        history = self._validated_history()

        if not history:
            return {
                "completed_epochs": 0,
                "generator_loss": None,
                "discriminator_loss": None,
                "steps": self.runner.trainer.steps,
                "samples": 0,
            }

        latest = history[-1]

        return {
            "completed_epochs": len(history),
            "generator_loss": latest["generator_loss"],
            "discriminator_loss": latest["discriminator_loss"],
            "steps": latest["steps"],
            "samples": sum(entry["samples"] for entry in history),
        }

    def loss_history(self):
        """Return generator and discriminator losses for every epoch."""
        history = self._validated_history()

        return [
            {
                "epoch": entry["epoch"],
                "generator_loss": entry["generator_loss"],
                "discriminator_loss": entry["discriminator_loss"],
            }
            for entry in history
        ]
