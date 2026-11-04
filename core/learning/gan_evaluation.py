import torch

from core.learning.gan import GenerativeAdversarialNetwork


class GANEvaluator:
    """Evaluates GAN output quality, diversity, and discriminator behavior."""

    def __init__(self, model: GenerativeAdversarialNetwork):
        if not isinstance(model, GenerativeAdversarialNetwork):
            raise TypeError(
                "model must be a GenerativeAdversarialNetwork"
            )

        self.model = model

    def _validate_data(self, data, name):
        if not isinstance(data, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")

        if data.ndim != 2 or data.shape[1] != self.model.data_dim:
            raise ValueError(
                f"{name} must have shape [samples, {self.model.data_dim}]"
            )

        if data.shape[0] == 0:
            raise ValueError(f"{name} must not be empty")

        if not data.is_floating_point():
            raise TypeError(f"{name} must have a floating-point dtype")

        if not torch.isfinite(data).all():
            raise ValueError(f"{name} must contain only finite values")

        parameter = next(self.model.generator.parameters())

        if data.device != parameter.device:
            raise ValueError(f"{name} and GAN model must be on the same device")

        if data.dtype != parameter.dtype:
            raise ValueError(f"{name} and GAN model must have the same dtype")

    def evaluate(self, real_data, fake_data=None):
        """Evaluate generated samples against real samples.

        If fake_data is omitted, the generator creates an equal number
        of samples using fresh random noise.

        This method does not update model weights or training history.
        """
        self._validate_data(real_data, "real_data")

        if fake_data is None:
            parameter = next(self.model.generator.parameters())
            noise = torch.randn(
                real_data.shape[0],
                self.model.noise_dim,
                device=parameter.device,
                dtype=parameter.dtype,
            )

            generator = self.model.generator
            was_training = generator.training

            try:
                generator.eval()
                with torch.no_grad():
                    fake_data = self.model.generate(noise)
            finally:
                generator.train(was_training)

        self._validate_data(fake_data, "fake_data")

        generator_was_training = self.model.generator.training
        discriminator_was_training = self.model.discriminator.training

        try:
            self.model.generator.eval()
            self.model.discriminator.eval()

            with torch.no_grad():
                real_logits = self.model.discriminate(real_data)
                fake_logits = self.model.discriminate(fake_data)

                real_scores = torch.sigmoid(real_logits)
                fake_scores = torch.sigmoid(fake_logits)

                real_accuracy = (real_scores >= 0.5).float().mean()
                fake_accuracy = (fake_scores < 0.5).float().mean()

                real_mean = real_data.mean(dim=0)
                fake_mean = fake_data.mean(dim=0)

                real_std = real_data.std(dim=0, unbiased=False)
                fake_std = fake_data.std(dim=0, unbiased=False)

                epsilon = torch.finfo(real_data.dtype).eps

                real_diversity = real_std.mean()
                fake_diversity = fake_std.mean()

                diversity_ratio = (
                    fake_diversity / real_diversity.clamp_min(epsilon)
                )

                discriminator_accuracy = (
                    real_accuracy + fake_accuracy
                ) / 2

                metrics = {
                    "real_score_mean": real_scores.mean(),
                    "fake_score_mean": fake_scores.mean(),
                    "real_accuracy": real_accuracy,
                    "fake_accuracy": fake_accuracy,
                    "discriminator_accuracy": discriminator_accuracy,
                    "feature_mean_l2_distance": torch.linalg.vector_norm(
                        real_mean - fake_mean
                    ),
                    "feature_std_l2_distance": torch.linalg.vector_norm(
                        real_std - fake_std
                    ),
                    "real_feature_std_mean": real_diversity,
                    "fake_feature_std_mean": fake_diversity,
                    "feature_diversity_ratio": diversity_ratio,
                }

                return {
                    name: float(value.item())
                    for name, value in metrics.items()
                }

        finally:
            self.model.generator.train(generator_was_training)
            self.model.discriminator.train(discriminator_was_training)
