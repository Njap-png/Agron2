
import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention for decoder Transformers."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        use_bias: bool = True,
    ):
        super().__init__()

        if d_model <= 0 or n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive.")

        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(
            d_model,
            3 * d_model,
            bias=use_bias,
        )

        self.output_projection = nn.Linear(
            d_model,
            d_model,
            bias=use_bias,
        )

        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input shape:  [batch, sequence, d_model]
        Output shape: [batch, sequence, d_model]
        """

        batch_size, sequence_length, channels = x.shape

        if channels != self.d_model:
            raise ValueError(
                f"Expected {self.d_model} features, got {channels}."
            )

        # Generate Query, Key and Value.
        qkv = self.qkv(x)

        qkv = qkv.view(
            batch_size,
            sequence_length,
            3,
            self.n_heads,
            self.head_dim,
        )

        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # Calculate causal attention.
        # Flash/memory-efficient attention may be selected automatically
        # by PyTorch when supported by the device.
        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=(
                self.attention_dropout.p if self.training else 0.0
            ),
            is_causal=True,
        )

        # Combine attention heads.
        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            sequence_length,
            self.d_model,
        )

        output = self.output_projection(output)
        output = self.residual_dropout(output)

        return output
