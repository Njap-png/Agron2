import torch
from torch import nn

from core.interfaces import SequenceEncoderInterface
from core.architectures.transformer.normalization import RMSNorm
from core.architectures.gnn.embeddings import GNNNodeEmbedding
from core.architectures.gnn.convolution import GraphConvolution
from core.architectures.gnn.attention import GraphAttention


class AgronGNN(nn.Module, SequenceEncoderInterface):
    """Graph Neural Network supporting graph and language inputs."""

    SUPPORTED_LAYER_TYPES = ("attention", "convolution")

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int = 4,
        layer_type: str = "attention",
        num_heads: int = 4,
        dropout: float = 0.1,
        padding_idx: int | None = None,
    ):
        super().__init__()

        for name, value in (
            ("vocab_size", vocab_size),
            ("d_model", d_model),
            ("n_layers", n_layers),
            ("num_heads", num_heads),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if not isinstance(layer_type, str):
            raise TypeError("layer_type must be a string.")

        if layer_type not in self.SUPPORTED_LAYER_TYPES:
            raise ValueError(
                f"layer_type must be one of {self.SUPPORTED_LAYER_TYPES}."
            )

        if isinstance(dropout, bool) or not isinstance(
            dropout, (int, float)
        ):
            raise TypeError("dropout must be a number.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        if padding_idx is not None:
            if isinstance(padding_idx, bool) or not isinstance(
                padding_idx, int
            ):
                raise TypeError("padding_idx must be an integer or None.")

            if not 0 <= padding_idx < vocab_size:
                raise ValueError(
                    "padding_idx must be within the vocabulary."
                )

        if layer_type == "attention" and d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads for attention."
            )

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.layer_type = layer_type
        self.num_heads = num_heads
        self.dropout_rate = float(dropout)

        self.token_embedding = GNNNodeEmbedding(
            num_embeddings=vocab_size,
            embedding_dimension=d_model,
            padding_idx=padding_idx,
        )

        layers = []

        for _ in range(n_layers):
            if layer_type == "attention":
                layer = GraphAttention(
                    input_dimension=d_model,
                    output_dimension=d_model // num_heads,
                    num_heads=num_heads,
                    dropout=dropout,
                    concat=True,
                )
            else:
                layer = GraphConvolution(
                    input_dimension=d_model,
                    output_dimension=d_model,
                )

            layers.append(layer)

        self.layers = nn.ModuleList(layers)

        self.norms = nn.ModuleList([
            RMSNorm(d_model)
            for _ in range(n_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.final_norm = RMSNorm(d_model)

    @property
    def output_dimension(self) -> int:
        return self.d_model

    def _validate_token_ids(self, token_ids: torch.Tensor) -> None:
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a PyTorch tensor.")

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence]."
            )

        if token_ids.shape[0] == 0 or token_ids.shape[1] == 0:
            raise ValueError("Input batch and sequence cannot be empty.")

        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_ids must use int32 or int64.")

        if token_ids.device != self.token_embedding.embedding.weight.device:
            raise ValueError(
                "token_ids and model parameters must be on the same device."
            )

        if torch.any(token_ids < 0) or torch.any(
            token_ids >= self.vocab_size
        ):
            raise ValueError("Token ID is outside the vocabulary.")

    def _validate_graph(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> None:
        if not isinstance(node_features, torch.Tensor):
            raise TypeError("node_features must be a PyTorch tensor.")

        if not isinstance(edge_index, torch.Tensor):
            raise TypeError("edge_index must be a PyTorch tensor.")

        if node_features.ndim != 2:
            raise ValueError(
                "node_features must have shape [num_nodes, d_model]."
            )

        if node_features.shape[0] == 0:
            raise ValueError("A graph must contain at least one node.")

        if node_features.shape[1] != self.d_model:
            raise ValueError(
                "node_features dimension must equal d_model."
            )

        if not node_features.is_floating_point():
            raise TypeError("node_features must be floating-point.")

        if node_features.device != self.token_embedding.embedding.weight.device:
            raise ValueError(
                "node_features and model parameters must be on the same device."
            )

        if node_features.dtype != self.token_embedding.embedding.weight.dtype:
            raise TypeError(
                "node_features dtype must match the model parameter dtype."
            )

        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(
                "edge_index must have shape [2, num_edges]."
            )

        if edge_index.dtype not in (torch.int32, torch.int64):
            raise TypeError("edge_index must contain integer indices.")

        if edge_index.device != node_features.device:
            raise ValueError(
                "edge_index and node_features must be on the same device."
            )

        if edge_index.numel() > 0:
            if torch.any(edge_index < 0) or torch.any(
                edge_index >= node_features.shape[0]
            ):
                raise ValueError(
                    "edge_index contains node indices outside the graph."
                )

    def _build_sequence_edges(
        self,
        batch_size: int,
        sequence_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Create bidirectional chain edges without connecting batches."""

        if sequence_length <= 1:
            return torch.empty(
                (2, 0),
                dtype=torch.long,
                device=device,
            )

        positions = torch.arange(
            sequence_length - 1,
            device=device,
            dtype=torch.long,
        )

        offsets = (
            torch.arange(
                batch_size,
                device=device,
                dtype=torch.long,
            )
            * sequence_length
        )

        positions = positions.unsqueeze(0) + offsets.unsqueeze(1)

        source = positions.reshape(-1)
        target = source + 1

        forward_edges = torch.stack((source, target))
        backward_edges = torch.stack((target, source))

        return torch.cat(
            (forward_edges, backward_edges),
            dim=1,
        )

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Encode token sequences using bidirectional chain graphs."""

        self._validate_token_ids(token_ids)

        batch_size, sequence_length = token_ids.shape

        hidden_states = self.token_embedding(token_ids)

        graph_features = hidden_states.reshape(
            batch_size * sequence_length,
            self.d_model,
        )

        edge_index = self._build_sequence_edges(
            batch_size,
            sequence_length,
            token_ids.device,
        )

        graph_features = self._encode_nodes(
            graph_features,
            edge_index,
        )

        return graph_features.reshape(
            batch_size,
            sequence_length,
            self.d_model,
        )

    def _encode_nodes(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Apply graph layers with residual connections and normalization."""

        hidden_states = node_features

        for layer, norm in zip(self.layers, self.norms):
            updated = layer(hidden_states, edge_index)

            hidden_states = norm(
                hidden_states + self.dropout(updated)
            )

        return self.final_norm(hidden_states)

    def encode_graph(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Encode an explicitly supplied graph."""

        self._validate_graph(node_features, edge_index)

        return self._encode_nodes(node_features, edge_index)

    def forward(
        self,
        inputs: torch.Tensor,
        edge_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Without edge_index, inputs are token IDs.

        With edge_index, inputs are explicit graph node features.
        """

        if edge_index is None:
            return self.encode(inputs)

        return self.encode_graph(inputs, edge_index)
