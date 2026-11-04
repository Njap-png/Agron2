import torch
from torch import Tensor, nn


class VariationalAutoencoder(nn.Module):
    """A modular Variational Autoencoder for continuous input data."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()

        dimensions = {
            "input_dim": input_dim,
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
        }

        for name, value in dimensions.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if latent_dim >= input_dim:
            raise ValueError("latent_dim must be smaller than input_dim.")

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )

        self.mean_layer = nn.Linear(hidden_dim, latent_dim)
        self.log_variance_layer = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def _validate_input(self, data: Tensor) -> None:
        if not isinstance(data, Tensor):
            raise TypeError("data must be a PyTorch tensor.")

        if data.ndim != 2:
            raise ValueError("data must have shape [batch, features].")

        if data.shape[0] == 0 or data.shape[1] != self.input_dim:
            raise ValueError(
                f"data must have shape [batch, {self.input_dim}] "
                "with a non-empty batch."
            )

        if not data.is_floating_point():
            raise TypeError("data must use a floating-point dtype.")

        if not torch.isfinite(data).all():
            raise ValueError("data must contain only finite values.")

    def encode(self, data: Tensor) -> tuple[Tensor, Tensor]:
        """Return the latent mean and log variance."""
        self._validate_input(data)

        hidden = self.encoder(data)
        mean = self.mean_layer(hidden)
        log_variance = self.log_variance_layer(hidden)

        return mean, log_variance

    def reparameterize(
        self,
        mean: Tensor,
        log_variance: Tensor,
    ) -> Tensor:
        """Sample latent vectors while preserving gradient flow."""
        if not isinstance(mean, Tensor) or not isinstance(log_variance, Tensor):
            raise TypeError("mean and log_variance must be tensors.")

        if mean.shape != log_variance.shape:
            raise ValueError("mean and log_variance must have matching shapes.")

        if mean.ndim != 2 or mean.shape[1] != self.latent_dim:
            raise ValueError(
                f"latent tensors must have shape [batch, {self.latent_dim}]."
            )

        if not torch.isfinite(mean).all() or not torch.isfinite(log_variance).all():
            raise ValueError("Latent parameters must contain finite values.")

        standard_deviation = torch.exp(0.5 * log_variance)
        noise = torch.randn_like(standard_deviation)

        return mean + noise * standard_deviation

    def decode(self, latent: Tensor) -> Tensor:
        """Reconstruct input data from latent vectors."""
        if not isinstance(latent, Tensor):
            raise TypeError("latent must be a PyTorch tensor.")

        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(
                f"latent must have shape [batch, {self.latent_dim}]."
            )

        if not latent.is_floating_point():
            raise TypeError("latent must use a floating-point dtype.")

        if not torch.isfinite(latent).all():
            raise ValueError("latent must contain only finite values.")

        return self.decoder(latent)

    def forward(
        self,
        data: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return reconstruction, latent mean, and log variance."""
        mean, log_variance = self.encode(data)
        latent = self.reparameterize(mean, log_variance)
        reconstruction = self.decode(latent)

        return reconstruction, mean, log_variance

    def loss_function(
        self,
        reconstruction: Tensor,
        target: Tensor,
        mean: Tensor,
        log_variance: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Calculate reconstruction, KL divergence, and total loss."""
        if not all(
            isinstance(value, Tensor)
            for value in (reconstruction, target, mean, log_variance)
        ):
            raise TypeError("All loss inputs must be tensors.")

        if reconstruction.shape != target.shape:
            raise ValueError("reconstruction and target shapes must match.")

        if mean.shape != log_variance.shape:
            raise ValueError("mean and log_variance shapes must match.")

        if reconstruction.ndim != 2 or reconstruction.shape[1] != self.input_dim:
            raise ValueError("reconstruction must match the model input dimensions.")

        if mean.ndim != 2 or mean.shape[1] != self.latent_dim:
            raise ValueError("Latent parameters have incorrect dimensions.")

        for value in (reconstruction, target, mean, log_variance):
            if not value.is_floating_point():
                raise TypeError("Loss inputs must use floating-point dtypes.")
            if not torch.isfinite(value).all():
                raise ValueError("Loss inputs must contain only finite values.")

        reconstruction_loss = nn.functional.mse_loss(
            reconstruction,
            target,
            reduction="mean",
        )

        kl_divergence = -0.5 * torch.mean(
            1 + log_variance - mean.pow(2) - log_variance.exp()
        )

        total_loss = reconstruction_loss + kl_divergence

        return total_loss, reconstruction_loss, kl_divergence

    def sample(
        self,
        num_samples: int,
        device: torch.device | str | None = None,
    ) -> Tensor:
        """Generate new samples from the standard normal latent distribution."""
        if isinstance(num_samples, bool) or not isinstance(num_samples, int):
            raise TypeError("num_samples must be an integer.")

        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")

        parameter = next(self.parameters())

        if device is None:
            device = parameter.device

        latent = torch.randn(
            num_samples,
            self.latent_dim,
            device=device,
            dtype=parameter.dtype,
        )

        return self.decode(latent)
