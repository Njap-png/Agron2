"""Neural Q-value network for DQN and Dueling DQN reinforcement learning."""

from numbers import Integral

import torch
from torch import nn


class DQNNetwork(nn.Module):
    """
    Fully connected neural network that predicts Q-values for discrete actions.

    Supports standard DQN and optional Dueling DQN architecture.

    Input:
        [observation_dimension] or [batch, observation_dimension]

    Output:
        [batch, action_dimension]
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        dueling: bool = False,
    ) -> None:
        super().__init__()

        if isinstance(observation_dim, bool) or not isinstance(
            observation_dim, Integral
        ):
            raise TypeError("observation_dim must be a positive integer.")

        if observation_dim <= 0:
            raise ValueError("observation_dim must be greater than zero.")

        if isinstance(action_dim, bool) or not isinstance(
            action_dim, Integral
        ):
            raise TypeError("action_dim must be a positive integer.")

        if action_dim <= 0:
            raise ValueError("action_dim must be greater than zero.")

        if not isinstance(hidden_dims, (tuple, list)):
            raise TypeError("hidden_dims must be a tuple or list of integers.")

        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one layer.")

        if not isinstance(dueling, bool):
            raise TypeError("dueling must be a boolean.")

        validated_hidden_dims = []

        for dimension in hidden_dims:
            if isinstance(dimension, bool) or not isinstance(
                dimension, Integral
            ):
                raise TypeError(
                    "Every hidden dimension must be a positive integer."
                )

            if dimension <= 0:
                raise ValueError(
                    "Every hidden dimension must be greater than zero."
                )

            validated_hidden_dims.append(int(dimension))

        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(validated_hidden_dims)
        self.dueling = dueling

        layers: list[nn.Module] = []
        input_dim = self.observation_dim

        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        if self.dueling:
            # Shared feature extractor used by both output streams.
            self.network = nn.Sequential(*layers)

            # Estimates the value of the current state.
            self.value_stream = nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Linear(input_dim, 1),
            )

            # Estimates the relative advantage of each action.
            self.advantage_stream = nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Linear(input_dim, self.action_dim),
            )
        else:
            # Preserve the original standard DQN architecture.
            layers.append(nn.Linear(input_dim, self.action_dim))
            self.network = nn.Sequential(*layers)

            self.value_stream = None
            self.advantage_stream = None

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Predict Q-values for one observation or a batch."""

        if not isinstance(observations, torch.Tensor):
            raise TypeError("observations must be a PyTorch tensor.")

        if observations.ndim not in (1, 2):
            raise ValueError(
                "observations must have shape [observation_dim] "
                "or [batch, observation_dim]."
            )

        if observations.shape[-1] != self.observation_dim:
            raise ValueError(
                f"Expected observation dimension {self.observation_dim}, "
                f"received {observations.shape[-1]}."
            )

        if observations.ndim == 2 and observations.shape[0] == 0:
            raise ValueError("Observation batch cannot be empty.")

        if not torch.is_floating_point(observations):
            raise TypeError("observations must have a floating-point dtype.")

        if not torch.isfinite(observations).all().item():
            raise ValueError("observations must contain only finite values.")

        if observations.ndim == 1:
            observations = observations.unsqueeze(0)

        features = self.network(observations)

        if not self.dueling:
            return features

        assert self.value_stream is not None
        assert self.advantage_stream is not None

        state_values = self.value_stream(features)
        advantages = self.advantage_stream(features)

        # Center advantages so the state value is identifiable.
        return state_values + (
            advantages - advantages.mean(dim=1, keepdim=True)
        )
