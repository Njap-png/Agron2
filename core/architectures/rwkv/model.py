import math

import torch
from torch import nn

from core.architectures.rwkv.block import RWKVBlock
from core.architectures.transformer.normalization import RMSNorm
from core.interfaces import SequenceEncoderInterface


class AgronRWKV(nn.Module, SequenceEncoderInterface):
    """RWKV-4-inspired decoder-only language model."""

    def __init__(
        self,
        vocab_size: int = 8192,
        context_length: int = 512,
        d_model: int = 384,
        n_layers: int = 4,
        expansion_factor: int = 4,
        dropout: float = 0.0,
        initial_decay: float = 0.9,
        norm_eps: float = 1e-6,
        tie_embeddings: bool = True,
        padding_idx: int | None = None,
    ):
        super().__init__()

        dimensions = {
            "vocab_size": vocab_size,
            "context_length": context_length,
            "d_model": d_model,
            "n_layers": n_layers,
            "expansion_factor": expansion_factor,
        }

        for name, value in dimensions.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not math.isfinite(dropout)
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be in [0, 1).")

        if (
            isinstance(initial_decay, bool)
            or not isinstance(initial_decay, (int, float))
            or not math.isfinite(initial_decay)
            or not 0.0 < initial_decay < 1.0
        ):
            raise ValueError("initial_decay must be in (0, 1).")

        if (
            isinstance(norm_eps, bool)
            or not isinstance(norm_eps, (int, float))
            or not math.isfinite(norm_eps)
            or not 0.0 < norm_eps < 1.0
        ):
            raise ValueError("norm_eps must be in (0, 1).")

        if not isinstance(tie_embeddings, bool):
            raise TypeError("tie_embeddings must be a boolean.")

        if padding_idx is not None:
            if isinstance(padding_idx, bool) or not isinstance(padding_idx, int):
                raise TypeError("padding_idx must be an integer or None.")
            if not 0 <= padding_idx < vocab_size:
                raise ValueError("padding_idx must be within the vocabulary.")

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.n_layers = n_layers
        self.tie_embeddings = tie_embeddings

        self.token_embeddings = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx,
        )

        self.embedding_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            RWKVBlock(
                d_model=d_model,
                expansion_factor=expansion_factor,
                dropout=dropout,
                initial_decay=initial_decay,
                norm_eps=norm_eps,
            )
            for _ in range(n_layers)
        ])

        self.final_norm = RMSNorm(
            d_model=d_model,
            eps=norm_eps,
        )

        self.output_projection = nn.Linear(
            d_model,
            vocab_size,
            bias=False,
        )

        if tie_embeddings:
            self.output_projection.weight = (
                self.token_embeddings.weight
            )

        self.apply(self._initialize_weights)

        if padding_idx is not None:
            with torch.no_grad():
                self.token_embeddings.weight[padding_idx].zero_()

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @property
    def output_dimension(self) -> int:
        """Return the hidden representation dimension."""
        return self.d_model

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return hidden representations: [batch, sequence, d_model]."""

        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a PyTorch tensor.")

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence_length]."
            )

        if token_ids.shape[0] == 0 or token_ids.shape[1] == 0:
            raise ValueError("Batch and sequence dimensions cannot be empty.")

        if token_ids.shape[1] > self.context_length:
            raise ValueError(
                f"Input exceeds context length {self.context_length}."
            )

        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_ids must use int32 or int64 dtype.")

        if torch.any(token_ids < 0) or torch.any(
            token_ids >= self.vocab_size
        ):
            raise ValueError("token_ids contain IDs outside the vocabulary.")

        x = self.token_embeddings(token_ids)
        x = self.embedding_dropout(x)

        for block in self.blocks:
            x = block(x)

        return self.final_norm(x)

    def forward(
        self,
        token_ids: torch.Tensor,
        return_hidden_states: bool = False,
    ):
        """
        Input: [batch, sequence_length]

        Default output: [batch, sequence_length, vocab_size].
        """

        if not isinstance(return_hidden_states, bool):
            raise TypeError("return_hidden_states must be a boolean.")

        hidden_states = self.encode(token_ids)
        logits = self.output_projection(hidden_states)

        if return_hidden_states:
            return logits, hidden_states

        return logits

    def count_parameters(self) -> int:
        """Count unique trainable parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
