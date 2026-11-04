import torch
from torch import Tensor, nn


class ReconstructionAnomalyDetector:
    """Detect anomalies using an autoencoder's reconstruction error."""

    def __init__(
        self,
        autoencoder: nn.Module,
        percentile: float = 95.0,
    ) -> None:
        if not isinstance(autoencoder, nn.Module):
            raise TypeError("autoencoder must be a PyTorch nn.Module.")

        if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
            raise TypeError("percentile must be a number.")

        if not 0.0 < percentile < 100.0:
            raise ValueError("percentile must be between 0 and 100.")

        self.autoencoder = autoencoder
        self.percentile = float(percentile)
        self.threshold: float | None = None

    def _validate_input(self, data: Tensor) -> None:
        if not isinstance(data, Tensor):
            raise TypeError("data must be a PyTorch tensor.")

        if data.ndim != 2:
            raise ValueError("data must have shape [batch, features].")

        if data.shape[0] == 0 or data.shape[1] == 0:
            raise ValueError("data must not be empty.")

        if not data.is_floating_point():
            raise TypeError("data must use a floating-point dtype.")

        if not torch.isfinite(data).all():
            raise ValueError("data must contain only finite values.")

    def score_samples(self, data: Tensor) -> Tensor:
        """Return mean squared reconstruction error for each sample."""
        self._validate_input(data)

        try:
            parameter = next(self.autoencoder.parameters())
            model_device = parameter.device
            model_dtype = parameter.dtype
        except StopIteration:
            model_device = data.device
            model_dtype = data.dtype

        model_input = data.to(device=model_device, dtype=model_dtype)

        was_training = self.autoencoder.training
        self.autoencoder.eval()

        try:
            with torch.no_grad():
                reconstructed = self.autoencoder(model_input)

                if isinstance(reconstructed, (tuple, list)):
                    reconstructed = reconstructed[0]

                if isinstance(reconstructed, dict):
                    reconstructed = reconstructed.get("reconstruction")

                if not isinstance(reconstructed, Tensor):
                    raise TypeError(
                        "autoencoder must return a reconstruction tensor."
                    )

                if reconstructed.shape != model_input.shape:
                    raise ValueError(
                        "autoencoder output must match the input shape."
                    )

                errors = torch.mean(
                    (reconstructed - model_input) ** 2,
                    dim=1,
                )

                return errors

        finally:
            self.autoencoder.train(was_training)

    def fit(self, normal_data: Tensor) -> "ReconstructionAnomalyDetector":
        """Learn the anomaly threshold from normal reference samples."""
        scores = self.score_samples(normal_data)

        if scores.numel() < 2:
            raise ValueError(
                "At least two normal reference samples are required."
            )

        self.threshold = torch.quantile(
            scores,
            self.percentile / 100.0,
        ).item()

        return self

    def predict(self, data: Tensor) -> Tensor:
        """Return True for anomalies and False for normal samples."""
        if self.threshold is None:
            raise RuntimeError(
                "Detector has not been fitted. Call fit() first."
            )

        scores = self.score_samples(data)
        return scores > self.threshold

    def fit_predict(self, normal_data: Tensor, data: Tensor) -> Tensor:
        """Fit the threshold, then classify the supplied samples."""
        self.fit(normal_data)
        return self.predict(data)
