import torch
from torch import nn

from core.interfaces import SequenceEncoderInterface
from core.architectures.transformer.normalization import RMSNorm
from core.architectures.mamba.embeddings import MambaTokenEmbedding
from core.architectures.mamba.block import MambaBlock


class AgronMamba(nn.Module, SequenceEncoderInterface):
    """Modular Mamba sequence encoder for Agron 2.0."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int = 4,
        state_dimension: int = 16,
        expansion_factor: int = 2,
        convolution_kernel: int = 4,
        dt_rank: int | None = None,
        dropout: float = 0.0,
        padding_idx: int | None = None,
    ):
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if n_layers <= 0:
            raise ValueError("n_layers must be positive.")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers

        self.token_embedding = MambaTokenEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            padding_idx=padding_idx,
        )

        self.layers = nn.ModuleList([
            MambaBlock(
                d_model=d_model,
                state_dimension=state_dimension,
                expansion_factor=expansion_factor,
                convolution_kernel=convolution_kernel,
                dt_rank=dt_rank,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])

        self.final_norm = RMSNorm(d_model)

    @property
    def output_dimension(self) -> int:
        return self.d_model

    def encode(
        self,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence]."
            )

        if token_ids.shape[1] == 0:
            raise ValueError("Input sequence cannot be empty.")

        if token_ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise TypeError(
                "token_ids must use int32 or int64."
            )

        if torch.any(token_ids < 0) or torch.any(
            token_ids >= self.vocab_size
        ):
            raise ValueError(
                "Token ID is outside the vocabulary."
            )

        hidden_states = self.token_embedding(token_ids)

        for layer in self.layers:
            hidden_states = layer(hidden_states)

        return self.final_norm(hidden_states)

    def forward(
        self,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.encode(token_ids)
