import math

import torch
from torch import nn

from core.learning.sequence_autoencoder import SequenceAutoencoder


class SequenceVAE(SequenceAutoencoder):
    """
    Transformer-based variational sequence autoencoder.

    Input:
        x: [batch, sequence_length, input_dim]

    Output:
        reconstruction: [batch, sequence_length, input_dim]
        mu:             [batch, latent_dim]
        logvar:         [batch, latent_dim]

    Padding mask:
        True = valid position
        False = padding
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 512,
        max_sequence_length: int = 512,
        dropout: float = 0.1,
        activation: str = "gelu",
        normalization: str = "layernorm",
    ):
        super().__init__(
            input_dim=input_dim,
            latent_dim=latent_dim,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            max_sequence_length=max_sequence_length,
            dropout=dropout,
            activation=activation,
            normalization=normalization,
        )

        # The ordinary autoencoder latent projection is not needed.
        self.to_latent = nn.Identity()

        self.to_mu = nn.Linear(d_model, latent_dim)
        self.to_logvar = nn.Linear(d_model, latent_dim)

    def encode(self, x, padding_mask=None):
        """Return the global latent mean and log variance."""

        _, sequence_length = self._validate_input(x, padding_mask)

        positions = torch.arange(
            sequence_length,
            device=x.device,
        )

        hidden = (
            self.input_projection(x)
            + self.encoder_position(positions).unsqueeze(0)
        )

        key_padding_mask = (
            ~padding_mask if padding_mask is not None else None
        )

        hidden = self.encoder(
            hidden,
            src_key_padding_mask=key_padding_mask,
        )

        if padding_mask is None:
            pooled = hidden.mean(dim=1)
        else:
            weights = padding_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1)

        mu = self.to_mu(pooled)
        logvar = self.to_logvar(pooled)

        # Prevent extreme exponential values during sampling and KL calculation.
        logvar = logvar.clamp(min=-20.0, max=20.0)

        return mu, logvar

    @staticmethod
    def reparameterize(mu, logvar, sample=True):
        """
        Reparameterization trick.

        sample=True:
            Draw a stochastic latent vector.

        sample=False:
            Return the deterministic latent mean.
        """

        if not isinstance(mu, torch.Tensor):
            raise TypeError("mu must be a PyTorch tensor.")

        if not isinstance(logvar, torch.Tensor):
            raise TypeError("logvar must be a PyTorch tensor.")

        if mu.shape != logvar.shape:
            raise ValueError("mu and logvar must have identical shapes.")

        if mu.ndim != 2:
            raise ValueError("mu and logvar must have shape [batch, latent_dim].")

        if mu.device != logvar.device:
            raise ValueError("mu and logvar must be on the same device.")

        if mu.dtype != logvar.dtype:
            raise TypeError("mu and logvar must have the same dtype.")

        if not mu.is_floating_point():
            raise TypeError("mu and logvar must contain floating-point values.")

        if not torch.isfinite(mu).all() or not torch.isfinite(logvar).all():
            raise ValueError("mu and logvar must contain finite values.")

        if not isinstance(sample, bool):
            raise TypeError("sample must be a boolean.")

        if not sample:
            return mu

        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)

        return mu + epsilon * std

    def forward(self, x, padding_mask=None):
        """
        Reconstruct a sequence.

        Training mode samples from the latent distribution.
        Evaluation mode uses the mean for deterministic output.
        """

        mu, logvar = self.encode(x, padding_mask)

        latent = self.reparameterize(
            mu,
            logvar,
            sample=self.training,
        )

        reconstruction = self.decode(
            latent,
            sequence_length=x.shape[1],
            padding_mask=padding_mask,
        )

        return reconstruction, mu, logvar

    def sample(
        self,
        num_samples: int,
        sequence_length: int,
        padding_mask=None,
    ):
        """Generate sequences by sampling from the standard normal prior."""

        if (
            isinstance(num_samples, bool)
            or not isinstance(num_samples, int)
            or num_samples <= 0
        ):
            raise ValueError("num_samples must be a positive integer.")

        if (
            isinstance(sequence_length, bool)
            or not isinstance(sequence_length, int)
            or not 1 <= sequence_length <= self.max_sequence_length
        ):
            raise ValueError("sequence_length is outside the supported range.")

        device = self.from_latent.weight.device
        dtype = self.from_latent.weight.dtype

        if padding_mask is not None:
            if not isinstance(padding_mask, torch.Tensor):
                raise TypeError("padding_mask must be a PyTorch tensor.")

            if padding_mask.dtype != torch.bool:
                raise TypeError("padding_mask must have boolean dtype.")

            if padding_mask.shape != (num_samples, sequence_length):
                raise ValueError(
                    "padding_mask must have shape "
                    "[num_samples, sequence_length]."
                )

            if padding_mask.device != device:
                raise ValueError("padding_mask and model must be on the same device.")

            if not padding_mask.any(dim=1).all():
                raise ValueError(
                    "Every generated sequence must contain a valid position."
                )

        latent = torch.randn(
            num_samples,
            self.latent_dim,
            device=device,
            dtype=dtype,
        )

        return self.decode(
            latent,
            sequence_length=sequence_length,
            padding_mask=padding_mask,
        )

    def loss_function(
        self,
        target,
        reconstruction,
        mu,
        logvar,
        padding_mask=None,
        beta=1.0,
    ):
        """
        Calculate VAE loss.

        total = reconstruction_loss + beta * KL_divergence

        Reconstruction loss:
            Mean squared error over valid sequence positions.

        KL divergence:
            Mean batch KL divergence against a standard normal prior.
        """

        if not isinstance(target, torch.Tensor):
            raise TypeError("target must be a PyTorch tensor.")

        if not isinstance(reconstruction, torch.Tensor):
            raise TypeError("reconstruction must be a PyTorch tensor.")

        if target.ndim != 3:
            raise ValueError("target must have shape [batch, sequence, features].")

        if target.shape != reconstruction.shape:
            raise ValueError(
                "target and reconstruction must have identical shapes."
            )

        if target.shape[0] == 0 or target.shape[1] == 0:
            raise ValueError("Batch and sequence dimensions cannot be empty.")

        if target.shape[-1] != self.input_dim:
            raise ValueError("target feature dimension does not match input_dim.")

        if target.shape[1] > self.max_sequence_length:
            raise ValueError("target sequence exceeds max_sequence_length.")

        if target.device != reconstruction.device:
            raise ValueError("target and reconstruction must be on the same device.")

        if target.dtype != reconstruction.dtype:
            raise TypeError("target and reconstruction must have the same dtype.")

        if not target.is_floating_point():
            raise TypeError("target and reconstruction must be floating-point tensors.")

        if not torch.isfinite(target).all():
            raise ValueError("target must contain only finite values.")

        if not torch.isfinite(reconstruction).all():
            raise ValueError("reconstruction must contain only finite values.")

        if not isinstance(mu, torch.Tensor) or not isinstance(logvar, torch.Tensor):
            raise TypeError("mu and logvar must be PyTorch tensors.")

        expected_latent_shape = (target.shape[0], self.latent_dim)

        if mu.shape != expected_latent_shape or logvar.shape != expected_latent_shape:
            raise ValueError(
                f"mu and logvar must have shape {expected_latent_shape}."
            )

        if mu.device != target.device or logvar.device != target.device:
            raise ValueError("Latent statistics and target must share a device.")

        if mu.dtype != target.dtype or logvar.dtype != target.dtype:
            raise TypeError("Latent statistics and target must share a dtype.")

        if not torch.isfinite(mu).all() or not torch.isfinite(logvar).all():
            raise ValueError("Latent statistics must contain finite values.")

        if (
            isinstance(beta, bool)
            or not isinstance(beta, (int, float))
            or not math.isfinite(float(beta))
            or beta < 0
        ):
            raise ValueError("beta must be a finite non-negative number.")

        squared_error = (target - reconstruction).pow(2)

        if padding_mask is None:
            reconstruction_loss = squared_error.mean()
        else:
            if not isinstance(padding_mask, torch.Tensor):
                raise TypeError("padding_mask must be a PyTorch tensor.")

            if padding_mask.dtype != torch.bool:
                raise TypeError("padding_mask must have boolean dtype.")

            if padding_mask.shape != target.shape[:2]:
                raise ValueError(
                    "padding_mask must match the batch and sequence dimensions."
                )

            if padding_mask.device != target.device:
                raise ValueError("padding_mask and target must share a device.")

            if not padding_mask.any(dim=1).all():
                raise ValueError(
                    "Every sequence must contain at least one valid position."
                )

            weights = padding_mask.unsqueeze(-1).to(squared_error.dtype)

            reconstruction_loss = (squared_error * weights).sum() / (
                weights.sum() * target.shape[-1]
            )

        kl_divergence = -0.5 * (
            1 + logvar - mu.pow(2) - logvar.exp()
        ).sum(dim=1).mean()

        total_loss = reconstruction_loss + beta * kl_divergence

        return {
            "loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "kl_divergence": kl_divergence,
        }
