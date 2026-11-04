from typing import Optional

import torch
from torch import nn

from core.interfaces import ModelOutput
from core.architectures.transformer import TransformerArchitecture
from core.architectures.rnn import RNNArchitecture
from core.architectures.lstm import LSTMArchitecture
from core.architectures.gru import GRUArchitecture
from core.collaboration.fusion import NeuralFusion


class NeuralNetworkCoordinator(nn.Module):
    """
    Coordinates Agron's Transformer, RNN, LSTM and GRU encoders.

    Modes:
        specialist: execute one selected architecture.
        collaborative: execute all registered encoders and fuse them.

    Fusion:
        learned, attention or both.
    """

    SUPPORTED_MODES = {"specialist", "collaborative"}
    SUPPORTED_ARCHITECTURES = {"transformer", "rnn", "lstm", "gru"}

    def __init__(
        self,
        config,
        mode: str = "collaborative",
        fusion_method: str = "learned",
    ):
        super().__init__()

        if mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported operation mode: {mode}")

        self.vocab_size = config.get("vocab_size")
        self.d_model = config.get("d_model")
        self.context_length = config.get("context_length")

        if not all(
            isinstance(value, int) and value > 0
            for value in (self.vocab_size, self.d_model, self.context_length)
        ):
            raise ValueError("Invalid vocabulary, model or context dimensions.")

        self.mode = mode

        # Each architecture owns its own parameters.
        self.encoders = nn.ModuleDict({
            "transformer": TransformerArchitecture().build_model(config),
            "rnn": RNNArchitecture().build_model(config),
            "lstm": LSTMArchitecture().build_model(config),
            "gru": GRUArchitecture().build_model(config),
        })

        # Combines the hidden representations in collaborative mode.
        self.fusion_method = fusion_method

        self.fusion = NeuralFusion(
            d_model=self.d_model,
            n_heads=config.get("n_heads", 6),
            dropout=config.get("dropout", 0.1),
            method=fusion_method,
        )

        # Independent vocabulary prediction heads for recurrent specialists.
        self.specialist_output_heads = nn.ModuleDict({
            name: nn.Linear(
                self.d_model,
                self.vocab_size,
                bias=False,
            )
            for name in ("rnn", "lstm", "gru")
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

    def encode(
        self,
        token_ids: torch.Tensor,
        mode: Optional[str] = None,
        specialist: Optional[str] = None,
    ) -> torch.Tensor:
        selected_mode = mode or self.mode

        if selected_mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported operation mode: {selected_mode}")

        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence].")

        if token_ids.shape[1] == 0:
            raise ValueError("Input sequence cannot be empty.")

        if token_ids.shape[1] > self.context_length:
            raise ValueError(
                f"Input exceeds context length {self.context_length}."
            )

        if selected_mode == "specialist":
            name = specialist or self.default_specialist

            if name not in self.encoders:
                raise ValueError(f"Unknown specialist architecture: {name}")

            return self.encoders[name].encode(token_ids)

        # Collaborative mode: every architecture contributes.
        representations = {
            name: encoder.encode(token_ids)
            for name, encoder in self.encoders.items()
        }

        return self.fusion(representations)

    def forward(
        self,
        token_ids: torch.Tensor,
        mode: Optional[str] = None,
        specialist: Optional[str] = None,
    ) -> ModelOutput:
        selected_mode = mode or self.mode

        hidden_states = self.encode(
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
                logits = self.specialist_output_heads[name](hidden_states)

        return ModelOutput(
            logits=logits,
            hidden_states=hidden_states,
        )

    def count_parameters(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
