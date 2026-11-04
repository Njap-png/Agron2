"""Basic modular PyTorch autoencoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Autoencoder(nn.Module):
    """Compresses input data and learns to reconstruct it."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()

        for name, value in {
            "input_dim": input_dim,
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        if latent_dim >= input_dim:
            raise ValueError("latent_dim must be smaller than input_dim.")

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        # Encoder: compresses the input.
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # Decoder: reconstructs the original input.
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Convert input data into a latent representation."""
        self._validate_input(x)
        return self.encoder(x)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Reconstruct input data from its latent representation."""
        if not isinstance(latent, torch.Tensor):
            raise TypeError("latent must be a PyTorch tensor.")

        if latent.ndim != 2 or latent.shape[-1] != self.latent_dim:
            raise ValueError(
                f"latent must have shape [batch, {self.latent_dim}]."
            )

        return self.decoder(latent)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode and then reconstruct the input."""
        latent = self.encode(x)
        return self.decode(latent)

    def reconstruction_loss(
        self,
        original: torch.Tensor,
        reconstructed: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate mean squared reconstruction error."""
        self._validate_input(original)
        self._validate_input(reconstructed)

        if original.shape != reconstructed.shape:
            raise ValueError(
                "Original and reconstructed tensors must have the same shape."
            )

        return F.mse_loss(reconstructed, original)

    def _validate_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a PyTorch tensor.")

        if x.ndim != 2 or x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Input must have shape [batch, {self.input_dim}]."
            )
