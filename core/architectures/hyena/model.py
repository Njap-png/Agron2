import torch
from torch import nn

from core.architectures.hyena.block import HyenaBlock
from core.architectures.transformer.normalization import RMSNorm
from core.interfaces import SequenceEncoderInterface


class AgronHyena(nn.Module, SequenceEncoderInterface):
    """Hyena-inspired sequence encoder for Agron 2.0."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_length: int,
        n_layers: int = 4,
        d_ff: int | None = None,
        filter_hidden_dimension: int = 64,
        filter_layers: int = 3,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        padding_idx: int | None = None,
    ):
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        if n_layers <= 0:
            raise ValueError("n_layers must be positive.")

        if d_ff is None:
            d_ff = 4 * d_model

        if d_ff <= 0:
            raise ValueError("d_ff must be positive.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        if norm_eps <= 0:
            raise ValueError("norm_eps must be positive.")

        if padding_idx is not None:
            if not 0 <= padding_idx < vocab_size:
                raise ValueError(
                    "padding_idx must be within the vocabulary."
                )

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_length = max_length
        self.n_layers = n_layers

        self.token_embeddings = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=padding_idx,
        )

        self.embedding_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            HyenaBlock(
                d_model=d_model,
                max_length=max_length,
                d_ff=d_ff,
                filter_hidden_dimension=filter_hidden_dimension,
                filter_layers=filter_layers,
                dropout=dropout,
                norm_eps=norm_eps,
            )
            for _ in range(n_layers)
        ])

        self.final_norm = RMSNorm(
            d_model,
            eps=norm_eps,
        )

    @property
    def output_dimension(self) -> int:
        return self.d_model

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Encode token IDs into [batch, sequence, hidden] states."""

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence]."
            )

        if token_ids.shape[0] <= 0:
            raise ValueError("Batch size must be positive.")

        length = token_ids.shape[1]

        if length <= 0 or length > self.max_length:
            raise ValueError(
                "Sequence length must be between 1 and max_length."
            )

        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError(
                "token_ids must have dtype torch.int32 or torch.int64."
            )

        if torch.any(token_ids < 0) or torch.any(
            token_ids >= self.vocab_size
        ):
            raise ValueError(
                "token_ids contain values outside the vocabulary."
            )

        hidden_states = self.token_embeddings(token_ids)

        hidden_states = self.embedding_dropout(hidden_states)

        for layer in self.layers:
            hidden_states = layer(hidden_states)

        return self.final_norm(hidden_states)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.encode(token_ids)
