import torch
from torch import nn

from core.architectures.transformer.normalization import RMSNorm
from core.architectures.rwkv.time_mixing import RWKVTimeMixing
from core.architectures.rwkv.channel_mixing import RWKVChannelMixing


class RWKVBlock(nn.Module):
    """RWKV block with time mixing and channel mixing."""

    def __init__(
        self,
        d_model: int,
        expansion_factor: int = 4,
        dropout: float = 0.0,
        initial_decay: float = 0.9,
        norm_eps: float = 1e-6,
    ):
        super().__init__()

        if isinstance(d_model, bool) or not isinstance(d_model, int):
            raise TypeError("d_model must be an integer.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if isinstance(norm_eps, bool) or not isinstance(norm_eps, (int, float)):
            raise TypeError("norm_eps must be a number.")

        if not 0.0 < norm_eps < 1.0:
            raise ValueError("norm_eps must be in (0, 1).")

        self.d_model = d_model

        self.time_norm = RMSNorm(d_model, eps=norm_eps)

        self.time_mixing = RWKVTimeMixing(
            d_model=d_model,
            dropout=dropout,
            initial_decay=initial_decay,
        )

        self.channel_norm = RMSNorm(d_model, eps=norm_eps)

        self.channel_mixing = RWKVChannelMixing(
            d_model=d_model,
            expansion_factor=expansion_factor,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a PyTorch tensor.")

        if x.ndim != 3:
            raise ValueError(
                "Input must have shape [batch, sequence, d_model]."
            )

        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError(
                "Batch and sequence dimensions cannot be empty."
            )

        if x.shape[2] != self.d_model:
            raise ValueError(
                f"Expected {self.d_model} features, got {x.shape[2]}."
            )

        if not x.is_floating_point():
            raise TypeError("Input must be floating point.")

        if not torch.isfinite(x).all():
            raise ValueError("Input contains non-finite values.")

        x = x + self.time_mixing(self.time_norm(x))
        x = x + self.channel_mixing(self.channel_norm(x))

        return x
