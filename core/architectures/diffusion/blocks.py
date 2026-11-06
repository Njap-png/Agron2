import torch
from torch import nn


def _normalization_groups(channels: int, maximum_groups: int = 8) -> int:
    """Choose a GroupNorm group count with at least two channels per group."""
    for groups in range(min(maximum_groups, channels // 2), 0, -1):
        if channels % groups == 0:
            return groups

    return 1


class TimeConditionedResidualBlock(nn.Module):
    """
    Residual 1D convolution block conditioned on a diffusion timestep.

    Input:
        features: [batch, in_channels, sequence_length]
        time_embedding: [batch, time_embedding_dim]

    Output:
        [batch, out_channels, sequence_length]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embedding_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()

        for name, value in (
            ("in_channels", in_channels),
            ("out_channels", out_channels),
            ("time_embedding_dim", time_embedding_dim),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 2
            ):
                raise ValueError(f"{name} must be an integer of at least 2.")

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be in the range [0, 1).")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_embedding_dim = time_embedding_dim

        self.norm1 = nn.GroupNorm(
            _normalization_groups(in_channels),
            in_channels,
        )
        self.activation1 = nn.SiLU()
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embedding_dim, out_channels),
        )

        self.norm2 = nn.GroupNorm(
            _normalization_groups(out_channels),
            out_channels,
        )
        self.activation2 = nn.SiLU()
        self.dropout = nn.Dropout(float(dropout))
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

        if in_channels == out_channels:
            self.residual_projection = nn.Identity()
        else:
            self.residual_projection = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1,
            )

        self.output_activation = nn.SiLU()

    def forward(
        self,
        features: torch.Tensor,
        time_embedding: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(features, torch.Tensor):
            raise TypeError("features must be a PyTorch tensor.")

        if not isinstance(time_embedding, torch.Tensor):
            raise TypeError("time_embedding must be a PyTorch tensor.")

        if features.ndim != 3:
            raise ValueError(
                "features must have shape [batch, channels, sequence_length]."
            )

        if time_embedding.ndim != 2:
            raise ValueError(
                "time_embedding must have shape [batch, time_embedding_dim]."
            )

        batch_size, channels, sequence_length = features.shape

        if batch_size == 0 or sequence_length == 0:
            raise ValueError("features cannot have an empty batch or sequence.")

        if channels != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {channels}."
            )

        if time_embedding.shape[0] != batch_size:
            raise ValueError(
                "features and time_embedding must have the same batch size."
            )

        if time_embedding.shape[1] != self.time_embedding_dim:
            raise ValueError(
                f"Expected time embedding dimension "
                f"{self.time_embedding_dim}, got {time_embedding.shape[1]}."
            )

        if features.device != time_embedding.device:
            raise ValueError("features and time_embedding must share a device.")

        if not features.is_floating_point():
            raise TypeError("features must use a floating-point dtype.")

        if not time_embedding.is_floating_point():
            raise TypeError("time_embedding must use a floating-point dtype.")

        if features.dtype != time_embedding.dtype:
            raise ValueError("features and time_embedding must share a dtype.")

        if not torch.isfinite(features).all():
            raise ValueError("features must contain only finite values.")

        if not torch.isfinite(time_embedding).all():
            raise ValueError("time_embedding must contain only finite values.")

        residual = self.residual_projection(features)

        hidden = self.conv1(self.activation1(self.norm1(features)))

        time_features = self.time_projection(time_embedding)
        hidden = hidden + time_features.unsqueeze(-1)

        hidden = self.norm2(hidden)
        hidden = self.activation2(hidden)
        hidden = self.dropout(hidden)
        hidden = self.conv2(hidden)

        return self.output_activation(hidden + residual)
