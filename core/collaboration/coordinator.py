from typing import Optional

import torch
from torch import nn

from core.interfaces import ModelOutput
from core.registry import architecture_registry
from core.initialization import initialize_architecture_registry
from core.collaboration.fusion import NeuralFusion


class NeuralNetworkCoordinator(nn.Module):
    """
    Coordinates registered neural sequence encoders.

    Modes:
        specialist: execute one selected architecture.
        collaborative: execute all supported encoders and fuse them.

    Fusion:
        learned, attention or both.
    """

    SUPPORTED_MODES = {"specialist", "collaborative"}

    # Registry names mapped to coordinator-facing names.
    ENCODER_NAMES = {
        "transformer": "decoder_transformer",
        "rnn": "rnn",
        "lstm": "lstm",
        "gru": "gru",
        "mamba": "mamba",
        "moe": "moe",
        "cnn": "cnn",
        "gnn": "gnn",
        "rwkv": "rwkv",
        "retnet": "retnet",
        "hyena": "hyena",
        "s4": "s4",
    }

    def __init__(
        self,
        config,
        mode: str = "collaborative",
        fusion_method: str = "learned",
    ):
        super().__init__()

        if mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported operation mode: {mode}")

        initialize_architecture_registry()

        self.vocab_size = config.get("vocab_size")
        self.d_model = config.get("d_model")
        self.context_length = config.get("context_length")

        if not all(
            isinstance(value, int) and value > 0
            for value in (
                self.vocab_size,
                self.d_model,
                self.context_length,
            )
        ):
            raise ValueError(
                "Invalid vocabulary, model or context dimensions."
            )

        self.mode = mode

        # Build every supported encoder through the central registry.
        self.encoders = nn.ModuleDict({
            coordinator_name: architecture_registry.build_model(
                registry_name,
                config,
            )
            for coordinator_name, registry_name in self.ENCODER_NAMES.items()
        })

        self.fusion_method = fusion_method

        self.fusion = NeuralFusion(
            d_model=self.d_model,
            n_heads=config.get("n_heads", 6),
            dropout=config.get("dropout", 0.1),
            method=fusion_method,
        )

        # Independent vocabulary prediction heads for non-Transformer specialists.
        self.specialist_output_heads = nn.ModuleDict({
            name: nn.Linear(
                self.d_model,
                self.vocab_size,
                bias=False,
            )
            for name in (
                "rnn", "lstm", "gru", "mamba", "moe", "cnn", "gnn", "rwkv", "retnet", "hyena", "s4"
            )
        })

        # Shared vocabulary prediction head for collaborative representations.
        self.output_head = nn.Linear(
            self.d_model,
            self.vocab_size,
            bias=False,
        )

        self.default_specialist = "transformer"

    def set_mode(self, mode: str) -> None:
        if mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported operation mode: {mode}")
        self.mode = mode

    def set_fusion_method(self, method: str) -> None:
        if method not in NeuralFusion.SUPPORTED_METHODS:
            raise ValueError(f"Unsupported fusion method: {method}")

        self.fusion.method = method
        self.fusion_method = method

    def available_architectures(self) -> list[str]:
        return list(self.encoders.keys())

    def _validate_input(self, token_ids: torch.Tensor) -> None:
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a PyTorch tensor.")

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence]."
            )

        if token_ids.shape[1] == 0:
            raise ValueError("Input sequence cannot be empty.")

        if token_ids.shape[1] > self.context_length:
            raise ValueError(
                f"Input exceeds context length {self.context_length}."
            )

    def _encode_with_auxiliary(
        self,
        token_ids: torch.Tensor,
        mode: str,
        specialist: Optional[str] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Encode tokens and preserve any architecture-specific auxiliary loss.
        """

        self._validate_input(token_ids)

        if mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported operation mode: {mode}")

        auxiliary_loss = None

        if mode == "specialist":
            name = specialist or self.default_specialist

            if name not in self.encoders:
                raise ValueError(
                    f"Unknown specialist architecture: {name}"
                )

            encoder = self.encoders[name]

            if name == "moe":
                result = encoder.forward_with_auxiliary(token_ids)
                hidden_states = result["hidden_states"]
                auxiliary_loss = result["auxiliary_loss"]
            else:
                hidden_states = encoder.encode(token_ids)

            return hidden_states, auxiliary_loss

        representations = {}

        for name, encoder in self.encoders.items():
            if name == "moe":
                result = encoder.forward_with_auxiliary(token_ids)
                representations[name] = result["hidden_states"]
                auxiliary_loss = result["auxiliary_loss"]
            else:
                representations[name] = encoder.encode(token_ids)

        hidden_states = self.fusion(representations)

        return hidden_states, auxiliary_loss

    def encode(
        self,
        token_ids: torch.Tensor,
        mode: Optional[str] = None,
        specialist: Optional[str] = None,
    ) -> torch.Tensor:
        selected_mode = mode or self.mode

        hidden_states, _ = self._encode_with_auxiliary(
            token_ids,
            mode=selected_mode,
            specialist=specialist,
        )

        return hidden_states

    def forward(
        self,
        token_ids: torch.Tensor,
        mode: Optional[str] = None,
        specialist: Optional[str] = None,
    ) -> ModelOutput:
        selected_mode = mode or self.mode

        hidden_states, auxiliary_loss = self._encode_with_auxiliary(
            token_ids,
            mode=selected_mode,
            specialist=specialist,
        )

        if selected_mode == "collaborative":
            logits = self.output_head(hidden_states)
        else:
            name = specialist or self.default_specialist

            if name == "transformer":
                logits = self.encoders["transformer"].output_projection(
                    hidden_states
                )
            else:
                logits = self.specialist_output_heads[name](
                    hidden_states
                )

        return ModelOutput(
            logits=logits,
            hidden_states=hidden_states,
            auxiliary_loss=auxiliary_loss,
        )

    def count_parameters(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
