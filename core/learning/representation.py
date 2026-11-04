from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RepresentationLearner(nn.Module):
    """Learn feature representations using contrastive learning."""

    def __init__(
        self,
        input_dim: int,
        representation_dim: int = 64,
        hidden_dim: int = 128,
        temperature: float = 0.1,
        normalize: bool = True,
    ) -> None:
        super().__init__()

        dimensions = {
            "input_dim": input_dim,
            "representation_dim": representation_dim,
            "hidden_dim": hidden_dim,
        }

        for name, value in dimensions.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if representation_dim > hidden_dim:
            raise ValueError(
                "representation_dim cannot exceed hidden_dim."
            )

        if not isinstance(temperature, (int, float)) or isinstance(
            temperature, bool
        ):
            raise TypeError("temperature must be a number.")

        if temperature <= 0:
            raise ValueError("temperature must be positive.")

        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a boolean.")

        self.input_dim = input_dim
        self.representation_dim = representation_dim
        self.temperature = float(temperature)
        self.normalize = normalize

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, representation_dim),
        )

    def _validate_input(self, inputs: torch.Tensor) -> None:
        if not isinstance(inputs, torch.Tensor):
            raise TypeError("inputs must be a torch.Tensor.")

        if inputs.ndim != 2:
            raise ValueError(
                "inputs must have shape [batch, input_dim]."
            )

        if inputs.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} input features, "
                f"received {inputs.shape[1]}."
            )

        if inputs.shape[0] == 0:
            raise ValueError("inputs cannot have an empty batch.")

        if not torch.is_floating_point(inputs):
            raise TypeError("inputs must have a floating-point dtype.")

        if not torch.isfinite(inputs).all():
            raise ValueError("inputs must contain only finite values.")

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """Convert input features into learned representations."""
        self._validate_input(inputs)

        representations = self.encoder(inputs)

        if self.normalize:
            representations = F.normalize(
                representations, p=2, dim=-1
            )

        return representations

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.encode(inputs)

    def contrastive_loss(
        self,
        first_view: torch.Tensor,
        second_view: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate an NT-Xent contrastive loss for paired views."""
        first = self.encode(first_view)
        second = self.encode(second_view)

        if first.shape != second.shape:
            raise ValueError(
                "Both views must have the same batch and feature shape."
            )

        batch_size = first.shape[0]

        if batch_size < 2:
            raise ValueError(
                "Contrastive learning requires at least two pairs."
            )

        representations = torch.cat([first, second], dim=0)

        similarity = torch.matmul(
            representations, representations.T
        ) / self.temperature

        # Exclude each representation's similarity with itself.
        diagonal = torch.eye(
            2 * batch_size,
            device=similarity.device,
            dtype=torch.bool,
        )
        similarity = similarity.masked_fill(diagonal, float("-inf"))

        # Each first-view example is paired with its second-view example.
        targets = torch.cat(
            [
                torch.arange(
                    batch_size, 2 * batch_size,
                    device=similarity.device,
                ),
                torch.arange(
                    0, batch_size,
                    device=similarity.device,
                ),
            ]
        )

        return F.cross_entropy(similarity, targets)
