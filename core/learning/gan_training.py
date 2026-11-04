import torch

from core.learning.gan_trainer import GANTrainer


class GANTrainingRunner:
    """Runs a GANTrainer over multiple epochs and batches."""

    def __init__(self, trainer: GANTrainer):
        if not isinstance(trainer, GANTrainer):
            raise TypeError("trainer must be a GANTrainer")

        self.trainer = trainer
        self.history: list[dict[str, float]] = []

    def fit(
        self,
        data: torch.Tensor,
        epochs: int,
        batch_size: int,
        shuffle: bool = True,
    ) -> list[dict[str, float]]:
        if not isinstance(data, torch.Tensor):
            raise TypeError("data must be a torch.Tensor")

        if data.ndim != 2 or data.shape[1] != self.trainer.model.data_dim:
            raise ValueError(
                f"data must have shape [samples, {self.trainer.model.data_dim}]"
            )

        if data.shape[0] == 0:
            raise ValueError("data must not be empty")

        if not data.is_floating_point():
            raise TypeError("data must have a floating-point dtype")

        if not torch.isfinite(data).all():
            raise ValueError("data must contain only finite values")

        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")

        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a boolean")

        parameter = next(self.trainer.model.generator.parameters())

        if data.device != parameter.device:
            raise ValueError("data and GAN model must be on the same device")

        if data.dtype != parameter.dtype:
            raise ValueError("data and GAN model must have the same dtype")

        sample_count = data.shape[0]

        for _ in range(epochs):
            if shuffle:
                indices = torch.randperm(sample_count, device=data.device)
            else:
                indices = torch.arange(sample_count, device=data.device)

            total_generator_loss = 0.0
            total_discriminator_loss = 0.0
            processed_samples = 0

            for start in range(0, sample_count, batch_size):
                batch_indices = indices[start:start + batch_size]
                batch = data[batch_indices]

                metrics = self.trainer.train_step(batch)

                current_batch_size = batch.shape[0]

                total_generator_loss += (
                    metrics["generator_loss"] * current_batch_size
                )
                total_discriminator_loss += (
                    metrics["discriminator_loss"] * current_batch_size
                )
                processed_samples += current_batch_size

            epoch_number = len(self.history) + 1

            epoch_metrics = {
                "epoch": float(epoch_number),
                "generator_loss": total_generator_loss / processed_samples,
                "discriminator_loss": total_discriminator_loss / processed_samples,
                "steps": float(self.trainer.steps),
                "samples": float(processed_samples),
            }

            self.history.append(epoch_metrics)

        return self.history
