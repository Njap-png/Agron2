import torch
from torch import nn

from .blocks import TimeConditionedResidualBlock
from .embeddings import SinusoidalTimeEmbedding


class DiffusionDenoiser(nn.Module):
    """
    Time-conditioned 1D convolutional network that predicts diffusion noise.

    Input:
        noisy_samples: [batch, channels, sequence_length]
        timesteps: [batch]

    Output:
        predicted_noise: [batch, channels, sequence_length]
    """

    def __init__(
        self,
        input_channels: int = 1,
        hidden_channels: int = 64,
        time_embedding_dim: int = 128,
        num_residual_blocks: int = 4,
        dropout: float = 0.0,
        max_period: float = 10000.0,
    ):
        super().__init__()

        integer_parameters = {
            "input_channels": input_channels,
            "hidden_channels": hidden_channels,
            "time_embedding_dim": time_embedding_dim,
            "num_residual_blocks": num_residual_blocks,
        }

        for name, value in integer_parameters.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")

        if hidden_channels < 2:
            raise ValueError("hidden_channels must be at least 2.")

        if time_embedding_dim < 2:
            raise ValueError("time_embedding_dim must be at least 2.")

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be in the range [0, 1).")

        if (
            isinstance(max_period, bool)
            or not isinstance(max_period, (int, float))
            or not torch.isfinite(torch.tensor(float(max_period)))
            or max_period <= 0
        ):
            raise ValueError("max_period must be a positive finite number.")

        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.time_embedding_dim = time_embedding_dim
        self.num_residual_blocks = num_residual_blocks

        self.time_embedding = SinusoidalTimeEmbedding(
            embedding_dim=time_embedding_dim,
            max_period=max_period,
        )

        self.time_mlp = nn.Sequential(
            nn.Linear(time_embedding_dim, time_embedding_dim * 4),
            nn.SiLU(),
            nn.Linear(time_embedding_dim * 4, time_embedding_dim),
        )

        self.input_projection = nn.Conv1d(
            input_channels,
            hidden_channels,
            kernel_size=3,
            padding=1,
        )

        self.residual_blocks = nn.ModuleList(
            [
                TimeConditionedResidualBlock(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    time_embedding_dim=time_embedding_dim,
                    dropout=dropout,
                )
                for _ in range(num_residual_blocks)
            ]
        )

        groups = min(8, hidden_channels // 2)
        while hidden_channels % groups != 0:
            groups -= 1

        self.output_norm = nn.GroupNorm(groups, hidden_channels)
        self.output_activation = nn.SiLU()
        self.output_projection = nn.Conv1d(
            hidden_channels,
            input_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(
        self,
        noisy_samples: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(noisy_samples, torch.Tensor):
            raise TypeError("noisy_samples must be a PyTorch tensor.")

        if not isinstance(timesteps, torch.Tensor):
            raise TypeError("timesteps must be a PyTorch tensor.")

        if noisy_samples.ndim != 3:
            raise ValueError(
                "noisy_samples must have shape "
                "[batch, channels, sequence_length]."
            )

        if timesteps.ndim != 1:
            raise ValueError("timesteps must have shape [batch].")

        batch_size, channels, sequence_length = noisy_samples.shape

        if batch_size == 0 or sequence_length == 0:
            raise ValueError("noisy_samples cannot have an empty batch or sequence.")

        if channels != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, got {channels}."
            )

        if timesteps.shape[0] != batch_size:
            raise ValueError(
                "noisy_samples and timesteps must have the same batch size."
            )

        if not noisy_samples.is_floating_point():
            raise TypeError("noisy_samples must use a floating-point dtype.")

        if not (timesteps.is_floating_point() or timesteps.dtype in (
            torch.int32,
            torch.int64,
        )):
            raise TypeError(
                "timesteps must use a floating-point or integer dtype."
            )

        if noisy_samples.device != timesteps.device:
            raise ValueError(
                "noisy_samples and timesteps must share a device."
            )

        if not torch.isfinite(noisy_samples).all():
            raise ValueError("noisy_samples must contain only finite values.")

        if not torch.isfinite(timesteps).all():
            raise ValueError("timesteps must contain only finite values.")

        time_features = self.time_embedding(timesteps)
        time_features = time_features.to(dtype=noisy_samples.dtype)
        time_features = self.time_mlp(time_features)

        hidden = self.input_projection(noisy_samples)

        for block in self.residual_blocks:
            hidden = block(hidden, time_features)

        hidden = self.output_norm(hidden)
        hidden = self.output_activation(hidden)

        return self.output_projection(hidden)
