import torch
from torch import nn

from core.architectures.transformer.normalization import RMSNorm


class SequenceAutoencoder(nn.Module):
    """
    Transformer-based sequence autoencoder.

    Input:
        x: [batch, sequence_length, input_dim]

    Optional padding mask:
        True = valid position
        False = padding

    Output:
        reconstruction: [batch, sequence_length, input_dim]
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
        super().__init__()

        dimensions = {
            "input_dim": input_dim,
            "latent_dim": latent_dim,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "max_sequence_length": max_sequence_length,
        }

        for name, value in dimensions.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise ValueError("dropout must be a number.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        activations = {
            "relu": "relu",
            "gelu": "gelu",
        }
        activation = activation.lower()

        if activation not in activations:
            raise ValueError("activation must be 'relu' or 'gelu'.")

        if not isinstance(normalization, str):
            raise ValueError("normalization must be a string.")

        normalization = normalization.lower()

        if normalization not in {"layernorm", "rmsnorm"}:
            raise ValueError(
                "normalization must be 'layernorm' or 'rmsnorm'."
            )

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.max_sequence_length = max_sequence_length
        self.n_layers = n_layers
        self.n_heads = n_heads

        self.input_projection = nn.Linear(input_dim, d_model)

        self.encoder_position = nn.Embedding(
            max_sequence_length, d_model
        )

        self.encoder = self._build_transformer(
            d_model,
            n_heads,
            d_ff,
            n_layers,
            dropout,
            activations[activation],
            normalization,
        )

        self.to_latent = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, latent_dim),
        )

        self.from_latent = nn.Linear(latent_dim, d_model)

        self.decoder_position = nn.Embedding(
            max_sequence_length, d_model
        )

        self.decoder = self._build_transformer(
            d_model,
            n_heads,
            d_ff,
            n_layers,
            dropout,
            activations[activation],
            normalization,
        )

        self.output_projection = nn.Linear(d_model, input_dim)

    @staticmethod
    def _build_transformer(
        d_model,
        n_heads,
        d_ff,
        n_layers,
        dropout,
        activation,
        normalization,
    ):
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True,
        )

        stack = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
        )

        if normalization == "rmsnorm":
            for transformer_layer in stack.layers:
                transformer_layer.norm1 = RMSNorm(d_model)
                transformer_layer.norm2 = RMSNorm(d_model)

                # Force PyTorch to use its standard path, which supports RMSNorm.
                transformer_layer.register_forward_pre_hook(
                    lambda module, inputs: None
                )

            if stack.norm is not None:
                stack.norm = RMSNorm(d_model)

        return stack

    def _validate_input(self, x, padding_mask):
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a PyTorch tensor.")

        if x.ndim != 3:
            raise ValueError(
                "x must have shape [batch, sequence_length, input_dim]."
            )

        batch_size, sequence_length, features = x.shape

        if batch_size == 0 or sequence_length == 0:
            raise ValueError("Batch and sequence dimensions cannot be empty.")

        if features != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} features, received {features}."
            )

        if sequence_length > self.max_sequence_length:
            raise ValueError(
                "Input exceeds maximum sequence length "
                f"{self.max_sequence_length}."
            )

        if not x.is_floating_point():
            raise TypeError("x must contain floating-point values.")

        if x.dtype != self.input_projection.weight.dtype:
            raise TypeError(
                "Input dtype must match the model parameter dtype."
            )

        if not torch.isfinite(x).all():
            raise ValueError("x must contain only finite values.")

        if padding_mask is not None:
            if not isinstance(padding_mask, torch.Tensor):
                raise TypeError("padding_mask must be a PyTorch tensor.")

            if padding_mask.dtype != torch.bool:
                raise TypeError("padding_mask must have boolean dtype.")

            if padding_mask.shape != (batch_size, sequence_length):
                raise ValueError(
                    "padding_mask must have shape [batch, sequence_length]."
                )

            if padding_mask.device != x.device:
                raise ValueError("padding_mask and x must be on the same device.")

            if not padding_mask.any(dim=1).all():
                raise ValueError(
                    "Every sequence must contain at least one valid position."
                )

        return batch_size, sequence_length

    def encode(self, x, padding_mask=None):
        """Compress a sequence into one global latent vector."""

        _, sequence_length = self._validate_input(x, padding_mask)

        positions = torch.arange(
            sequence_length, device=x.device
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

        return self.to_latent(pooled)

    def decode(self, latent, sequence_length, padding_mask=None):
        """Reconstruct a sequence from its global latent vector."""

        if not isinstance(latent, torch.Tensor):
            raise TypeError("latent must be a PyTorch tensor.")

        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(
                f"latent must have shape [batch, {self.latent_dim}]."
            )

        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int):
            raise ValueError("sequence_length must be an integer.")

        if not 1 <= sequence_length <= self.max_sequence_length:
            raise ValueError("sequence_length is outside the supported range.")

        batch_size = latent.shape[0]

        if batch_size == 0:
            raise ValueError("Batch cannot be empty.")

        if latent.dtype != self.from_latent.weight.dtype:
            raise TypeError("latent dtype must match the model parameter dtype.")

        if latent.device != self.from_latent.weight.device:
            raise ValueError("latent and model must be on the same device.")

        if not torch.isfinite(latent).all():
            raise ValueError("latent must contain only finite values.")

        if padding_mask is not None:
            if not isinstance(padding_mask, torch.Tensor):
                raise TypeError("padding_mask must be a PyTorch tensor.")

            if padding_mask.dtype != torch.bool:
                raise TypeError("padding_mask must have boolean dtype.")

            if padding_mask.shape != (batch_size, sequence_length):
                raise ValueError(
                    "padding_mask must have shape [batch, sequence_length]."
                )

            if padding_mask.device != latent.device:
                raise ValueError(
                    "padding_mask and latent must be on the same device."
                )

            if not padding_mask.any(dim=1).all():
                raise ValueError(
                    "Every sequence must contain at least one valid position."
                )

        positions = torch.arange(
            sequence_length, device=latent.device
        )

        hidden = self.from_latent(latent).unsqueeze(1)
        hidden = hidden.expand(-1, sequence_length, -1)

        hidden = hidden + self.decoder_position(positions).unsqueeze(0)

        key_padding_mask = (
            ~padding_mask if padding_mask is not None else None
        )

        hidden = self.decoder(
            hidden,
            src_key_padding_mask=key_padding_mask,
        )

        reconstruction = self.output_projection(hidden)

        if padding_mask is not None:
            reconstruction = reconstruction.masked_fill(
                ~padding_mask.unsqueeze(-1), 0.0
            )

        return reconstruction

    def forward(self, x, padding_mask=None):
        latent = self.encode(x, padding_mask)

        return self.decode(
            latent,
            sequence_length=x.shape[1],
            padding_mask=padding_mask,
        )

    def reconstruction_loss(
        self,
        target,
        reconstruction,
        padding_mask=None,
    ):
        """Calculate mean squared reconstruction error over valid positions."""

        if target.shape != reconstruction.shape:
            raise ValueError(
                "target and reconstruction must have identical shapes."
            )

        squared_error = (target - reconstruction).pow(2)

        if padding_mask is None:
            return squared_error.mean()

        if padding_mask.shape != target.shape[:2]:
            raise ValueError(
                "padding_mask must match the batch and sequence dimensions."
            )

        if padding_mask.dtype != torch.bool:
            raise TypeError("padding_mask must have boolean dtype.")

        if not padding_mask.any():
            raise ValueError("At least one valid position is required.")

        weights = padding_mask.unsqueeze(-1).to(squared_error.dtype)

        return (squared_error * weights).sum() / (
            weights.sum() * target.shape[-1]
        )
