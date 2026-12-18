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

    @staticmethod
    def _covariance(features):
        """Calculate an unbiased covariance matrix."""
        if not isinstance(features, torch.Tensor):
            raise TypeError("features must be a torch.Tensor")

        if features.ndim != 2:
            raise ValueError("features must have shape [samples, dimensions]")

        if features.shape[0] < 2:
            raise ValueError("at least two samples are required")

        centered = features - features.mean(dim=0, keepdim=True)

        covariance = centered.T @ centered
        covariance = covariance / (features.shape[0] - 1)

        return (covariance + covariance.T) / 2

    @staticmethod
    def _matrix_sqrt_psd(matrix):
        """Calculate a numerically stable square root of a PSD matrix."""
        if not isinstance(matrix, torch.Tensor):
            raise TypeError("matrix must be a torch.Tensor")

        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("matrix must be square")

        if not torch.isfinite(matrix).all():
            raise ValueError("matrix must contain only finite values")

        symmetric = (matrix + matrix.T) / 2

        eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)

        eigenvalues = eigenvalues.clamp_min(0)

        sqrt_matrix = (
            eigenvectors
            @ torch.diag(eigenvalues.sqrt())
            @ eigenvectors.T
        )

        return (sqrt_matrix + sqrt_matrix.T) / 2

    @classmethod
    def frechet_feature_distance(cls, real_features, fake_features):
        """Calculate Fréchet-style distance between two feature distributions."""
        if not isinstance(real_features, torch.Tensor):
            raise TypeError("real_features must be a torch.Tensor")

        if not isinstance(fake_features, torch.Tensor):
            raise TypeError("fake_features must be a torch.Tensor")

        if real_features.ndim != 2 or fake_features.ndim != 2:
            raise ValueError("feature tensors must be two-dimensional")

        if real_features.shape[0] < 2 or fake_features.shape[0] < 2:
            raise ValueError("at least two samples are required in each dataset")

        if real_features.shape[1] == 0:
            raise ValueError("feature dimensions must not be empty")

        if real_features.shape[1] != fake_features.shape[1]:
            raise ValueError("feature dimensions must match")

        if real_features.device != fake_features.device:
            raise ValueError("feature tensors must be on the same device")

        if real_features.dtype != fake_features.dtype:
            raise ValueError("feature tensors must have the same dtype")

        if not real_features.is_floating_point():
            raise TypeError("features must have a floating-point dtype")

        if not torch.isfinite(real_features).all():
            raise ValueError("real_features must contain only finite values")

        if not torch.isfinite(fake_features).all():
            raise ValueError("fake_features must contain only finite values")

        # Use stable dtypes for covariance and eigenvalue calculations.
        # CPU eigendecomposition does not support float16 or bfloat16.
        compute_dtype = (
            torch.float64
            if real_features.dtype == torch.float64
            else torch.float32
        )

        real_features = real_features.to(dtype=compute_dtype)
        fake_features = fake_features.to(dtype=compute_dtype)

        # Identical feature sets have an exact zero Fréchet distance. Avoid
        # eigendecomposition round-off producing a small positive residual.
        if torch.equal(real_features, fake_features):
            return 0.0

        with torch.no_grad():
            real_mean = real_features.mean(dim=0)
            fake_mean = fake_features.mean(dim=0)

            real_covariance = cls._covariance(real_features)
            fake_covariance = cls._covariance(fake_features)

            real_sqrt = cls._matrix_sqrt_psd(real_covariance)

            middle = real_sqrt @ fake_covariance @ real_sqrt
            middle_sqrt = cls._matrix_sqrt_psd(middle)

            mean_distance = torch.sum((real_mean - fake_mean) ** 2)

            covariance_distance = (
                torch.trace(real_covariance)
                + torch.trace(fake_covariance)
                - 2 * torch.trace(middle_sqrt)
            )

            distance = mean_distance + covariance_distance

            return float(distance.clamp_min(0).item())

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

    def evaluate_with_frechet(self, real_data, fake_data=None):
        """Evaluate GAN samples using existing and Fréchet-style metrics.

        The Fréchet-style distance is calculated from learned discriminator
        features. The original evaluate() method remains unchanged.
        """
        self._validate_data(real_data, "real_data")

        if real_data.shape[0] < 2:
            raise ValueError("at least two real samples are required")

        if fake_data is None:
            parameter = next(self.model.generator.parameters())
            noise = torch.randn(
                real_data.shape[0],
                self.model.noise_dim,
                device=parameter.device,
                dtype=parameter.dtype,
            )

            was_training = self.model.generator.training
            try:
                self.model.generator.eval()
                with torch.no_grad():
                    fake_data = self.model.generate(noise)
            finally:
                self.model.generator.train(was_training)

        self._validate_data(fake_data, "fake_data")

        if fake_data.shape[0] < 2:
            raise ValueError("at least two fake samples are required")

        metrics = self.evaluate(real_data, fake_data)

        generator_was_training = self.model.generator.training
        discriminator_was_training = self.model.discriminator.training

        try:
            self.model.generator.eval()
            self.model.discriminator.eval()

            with torch.no_grad():
                real_features = self.model.discriminator.forward_features(
                    real_data
                )
                fake_features = self.model.discriminator.forward_features(
                    fake_data
                )

                distance = self.frechet_feature_distance(
                    real_features,
                    fake_features,
                )

            metrics["frechet_feature_distance"] = distance
            return metrics

        finally:
            self.model.generator.train(generator_was_training)
            self.model.discriminator.train(discriminator_was_training)
