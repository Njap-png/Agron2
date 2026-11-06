import torch
from torch import nn

from core.architectures.retnet.retention import MultiScaleRetention
from core.architectures.transformer.feedforward import FeedForwardNetwork
from core.architectures.transformer.normalization import NormalizationFactory


class RetNetBlock(nn.Module):
    """
    One pre-normalized RetNet-inspired block.

    The block combines:
    - Multi-scale causal retention.
    - Residual connections.
    - Configurable normalization.
    - A position-wise feed-forward network.

    Input:  [batch, sequence, d_model]
    Output: [batch, sequence, d_model]
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "silu",
        normalization: str = "rmsnorm",
        eps: float = 1e-5,
        use_bias: bool = True,
    ):
        super().__init__()

        if min(d_model, n_heads, d_ff) <= 0:
            raise ValueError(
                "d_model, n_heads, and d_ff must be positive."
            )

        if d_model % n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

        self.retention_norm = NormalizationFactory.create(
            normalization,
            d_model,
            eps,
        )

        self.retention = MultiScaleRetention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            use_bias=use_bias,
        )

        self.feedforward_norm = NormalizationFactory.create(
            normalization,
            d_model,
            eps,
        )

        self.feedforward = FeedForwardNetwork(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            use_bias=use_bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a PyTorch tensor.")

        if x.ndim != 3:
            raise ValueError(
                "Input must have shape [batch, sequence, d_model]."
            )

        if x.shape[1] == 0:
            raise ValueError("Input sequence cannot be empty.")

        # Retention sublayer with residual connection.
        x = x + self.retention(
            self.retention_norm(x)
        )

        # Feed-forward sublayer with residual connection.
        x = x + self.feedforward(
            self.feedforward_norm(x)
        )

        return x
