import torch
from torch import nn

from core.architectures.retnet.block import RetNetBlock
from core.architectures.transformer.embeddings import TokenPositionalEmbedding
from core.architectures.transformer.normalization import NormalizationFactory
from core.interfaces import SequenceEncoderInterface


class AgronRetNet(nn.Module, SequenceEncoderInterface):
    """
    RetNet-inspired decoder language model.

    Uses parallel multi-scale causal retention instead of
    standard Transformer self-attention.

    encode() returns [batch, sequence, d_model].
    forward() returns [batch, sequence, vocab_size].
    """

    architecture_name = "retnet"

    def __init__(
        self,
        vocab_size: int = 8192,
        context_length: int = 512,
        d_model: int = 384,
        n_layers: int = 4,
        n_heads: int = 6,
        d_ff: int = 1536,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        tie_embeddings: bool = True,
        activation: str = "silu",
        normalization: str = "rmsnorm",
        use_bias: bool = True,
    ):
        super().__init__()

        if min(
            vocab_size,
            context_length,
            d_model,
            n_layers,
            n_heads,
            d_ff,
        ) <= 0:
            raise ValueError("Model dimensions must be positive.")

        if d_model % n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.tie_embeddings = tie_embeddings

        self.embeddings = TokenPositionalEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_sequence_length=context_length,
            dropout=dropout,
        )

        self.blocks = nn.ModuleList([
            RetNetBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                activation=activation,
                normalization=normalization,
                eps=layer_norm_eps,
                use_bias=use_bias,
            )
            for _ in range(n_layers)
        ])

        self.final_norm = NormalizationFactory.create(
            normalization,
            d_model,
            layer_norm_eps,
        )

        self.output_projection = nn.Linear(
            d_model,
            vocab_size,
            bias=False,
        )

        if tie_embeddings:
            self.output_projection.weight = (
                self.embeddings.token_embeddings.weight
            )

        self.apply(self._initialize_weights)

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
        return self.d_model

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a PyTorch tensor.")

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence_length]."
            )

        if token_ids.shape[1] == 0:
            raise ValueError("Input sequence cannot be empty.")

        if token_ids.shape[1] > self.context_length:
            raise ValueError(
                f"Input exceeds context length {self.context_length}."
            )

        x = self.embeddings(token_ids)

        for block in self.blocks:
            x = block(x)

        return self.final_norm(x)

    def forward(
        self,
        token_ids: torch.Tensor,
        return_hidden_states: bool = False,
    ):
        hidden_states = self.encode(token_ids)
        logits = self.output_projection(hidden_states)

        if return_hidden_states:
            return logits, hidden_states

        return logits

    def count_parameters(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
