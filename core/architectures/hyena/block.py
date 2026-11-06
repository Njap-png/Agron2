import torch
from torch import nn

from core.architectures.hyena.operator import HyenaOperator
from core.architectures.transformer.normalization import RMSNorm


class HyenaBlock(nn.Module):
    """Residual Hyena sequence-processing block."""

    def __init__(
        self,
        d_model: int,
        max_length: int,
        d_ff: int | None = None,
        filter_hidden_dimension: int = 64,
        filter_layers: int = 3,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ):
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        if d_ff is None:
            d_ff = 4 * d_model

        if d_ff <= 0:
            raise ValueError("d_ff must be positive.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        if norm_eps <= 0:
            raise ValueError("norm_eps must be positive.")

        self.norm1 = RMSNorm(d_model, eps=norm_eps)

        self.operator = HyenaOperator(
            d_model=d_model,
            max_length=max_length,
            filter_hidden_dimension=filter_hidden_dimension,
            filter_layers=filter_layers,
            dropout=dropout,
        )

        self.norm2 = RMSNorm(d_model, eps=norm_eps)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [batch, sequence, channels]."
            )

        if hidden_states.shape[-1] != self.norm1.weight.shape[0]:
            raise ValueError(
                f"Expected {self.norm1.weight.shape[0]} input channels, "
                f"received {hidden_states.shape[-1]}."
            )

        hidden_states = hidden_states + self.operator(
            self.norm1(hidden_states)
        )

        hidden_states = hidden_states + self.feed_forward(
            self.norm2(hidden_states)
        )

        return hidden_states
