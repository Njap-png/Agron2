
import torch
from torch import nn


class RMSNorm(nn.Module):
    """Root Mean Square normalization."""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-6,
    ):
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_dtype = x.dtype

        x_float = x.float()

        variance = x_float.pow(2).mean(
            dim=-1,
            keepdim=True,
        )

        x_normalized = x_float * torch.rsqrt(
            variance + self.eps
        )

        return (
            self.weight * x_normalized
        ).to(original_dtype)


class NormalizationFactory:
    """Creates supported normalization layers."""

    @staticmethod
    def create(
        normalization: str,
        d_model: int,
        eps: float = 1e-5,
    ) -> nn.Module:

        normalization = normalization.lower()

        if normalization == "layernorm":
            return nn.LayerNorm(
                d_model,
                eps=eps,
            )

        if normalization == "rmsnorm":
            return RMSNorm(
                d_model,
                eps=eps,
            )

        raise ValueError(
            f"Unsupported normalization: {normalization}"
        )
