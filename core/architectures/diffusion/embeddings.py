import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """
    Convert diffusion timesteps into sinusoidal embeddings.

    Input:
        timesteps: Tensor with shape [batch].

    Output:
        embeddings: Tensor with shape [batch, embedding_dim].
    """

    def __init__(
        self,
        embedding_dim: int,
        max_period: float = 10000.0,
    ):
        super().__init__()

        if (
            isinstance(embedding_dim, bool)
            or not isinstance(embedding_dim, int)
            or embedding_dim <= 0
        ):
            raise ValueError("embedding_dim must be a positive integer.")

        if (
            isinstance(max_period, bool)
            or not isinstance(max_period, (int, float))
            or not math.isfinite(max_period)
            or max_period <= 0
        ):
            raise ValueError("max_period must be a positive finite number.")

        self.embedding_dim = embedding_dim
        self.max_period = float(max_period)

        half_dim = embedding_dim // 2

        if half_dim > 0:
            frequencies = torch.exp(
                -math.log(self.max_period)
                * torch.arange(half_dim, dtype=torch.float32)
                / max(half_dim, 1)
            )
        else:
            frequencies = torch.empty(0, dtype=torch.float32)

        self.register_buffer("frequencies", frequencies)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        if not isinstance(timesteps, torch.Tensor):
            raise TypeError("timesteps must be a PyTorch tensor.")

        if timesteps.ndim != 1:
            raise ValueError("timesteps must have shape [batch].")

        if timesteps.numel() == 0:
            raise ValueError("timesteps cannot be empty.")

        if not timesteps.is_floating_point() and timesteps.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise TypeError(
                "timesteps must use a floating-point or integer dtype."
            )

        if not torch.isfinite(timesteps).all():
            raise ValueError("timesteps must contain only finite values.")

        timesteps = timesteps.to(dtype=torch.float32)

        if self.embedding_dim == 1:
            return torch.zeros(
                (timesteps.shape[0], 1),
                device=timesteps.device,
                dtype=timesteps.dtype,
            )

        frequencies = self.frequencies.to(
            device=timesteps.device,
            dtype=timesteps.dtype,
        )

        angles = timesteps[:, None] * frequencies[None, :]

        embeddings = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=-1,
        )

        if embeddings.shape[-1] < self.embedding_dim:
            embeddings = torch.nn.functional.pad(
                embeddings,
                (0, self.embedding_dim - embeddings.shape[-1]),
            )

        return embeddings
