import math

import torch
from torch import nn


class ImplicitFilter(nn.Module):
    """Generate learnable long convolution filters from positions."""

    def __init__(
        self,
        d_model: int,
        max_length: int,
        filter_hidden_dimension: int = 64,
        filter_layers: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        if filter_hidden_dimension <= 0:
            raise ValueError(
                "filter_hidden_dimension must be positive."
            )

        if filter_layers < 2:
            raise ValueError(
                "filter_layers must be at least 2."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.d_model = d_model
        self.max_length = max_length
        self.filter_hidden_dimension = filter_hidden_dimension

        self.network = nn.Sequential(
            nn.Linear(filter_hidden_dimension, filter_hidden_dimension),
            nn.SiLU(),
            *[
                layer
                for _ in range(filter_layers - 2)
                for layer in (
                    nn.Linear(
                        filter_hidden_dimension,
                        filter_hidden_dimension,
                    ),
                    nn.SiLU(),
                )
            ],
            nn.Dropout(dropout),
            nn.Linear(filter_hidden_dimension, d_model),
        )

        self.register_buffer(
            "position_frequencies",
            self._build_frequencies(filter_hidden_dimension),
            persistent=False,
        )

    @staticmethod
    def _build_frequencies(dimension: int) -> torch.Tensor:
        """Create exponentially spaced sinusoidal frequencies."""

        half_dimension = (dimension + 1) // 2

        return torch.exp(
            -math.log(10000.0)
            * torch.arange(half_dimension, dtype=torch.float32)
            / max(half_dimension - 1, 1)
        )

    def positional_features(
        self,
        length: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Return sinusoidal features with shape [length, features]."""

        if not isinstance(length, int) or isinstance(length, bool):
            raise TypeError("length must be an integer.")

        if length <= 0 or length > self.max_length:
            raise ValueError(
                "length must be between 1 and max_length."
            )

        if device is None:
            device = self.position_frequencies.device

        positions = torch.arange(
            length,
            device=device,
            dtype=torch.float32,
        ).unsqueeze(-1)

        frequencies = self.position_frequencies.to(device=device)

        angles = positions * frequencies.unsqueeze(0)

        features = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=-1,
        )

        features = features[:, :self.filter_hidden_dimension]

        if dtype is not None:
            features = features.to(dtype=dtype)

        return features

    def forward(
        self,
        length: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """
        Generate a filter with shape [length, d_model].
        """

        features = self.positional_features(
            length=length,
            device=device,
            dtype=dtype,
        )

        return self.network(features)
