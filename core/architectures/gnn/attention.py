import torch
import torch.nn.functional as F
from torch import nn


class GraphAttention(nn.Module):
    """Multi-head Graph Attention Network layer."""

    def __init__(
        self,
        input_dimension: int,
        output_dimension: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
        concat: bool = True,
        bias: bool = True,
    ):
        super().__init__()

        for name, value in (
            ("input_dimension", input_dimension),
            ("output_dimension", output_dimension),
            ("num_heads", num_heads),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise TypeError("dropout must be a number.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        if not isinstance(negative_slope, (int, float)) or isinstance(
            negative_slope, bool
        ):
            raise TypeError("negative_slope must be a number.")

        if negative_slope < 0:
            raise ValueError("negative_slope cannot be negative.")

        if not isinstance(concat, bool):
            raise TypeError("concat must be a boolean.")

        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        self.input_dimension = input_dimension
        self.output_dimension = output_dimension
        self.num_heads = num_heads
        self.dropout = float(dropout)
        self.negative_slope = float(negative_slope)
        self.concat = concat

        self.projection = nn.Linear(
            input_dimension,
            num_heads * output_dimension,
            bias=False,
        )

        self.attention_source = nn.Parameter(
            torch.empty(num_heads, output_dimension)
        )

        self.attention_target = nn.Parameter(
            torch.empty(num_heads, output_dimension)
        )

        final_dimension = (
            num_heads * output_dimension if concat else output_dimension
        )

        self.bias = (
            nn.Parameter(torch.zeros(final_dimension))
            if bias
            else None
        )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.attention_source)
        nn.init.xavier_uniform_(self.attention_target)

        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(node_features, torch.Tensor):
            raise TypeError("node_features must be a PyTorch tensor.")

        if not isinstance(edge_index, torch.Tensor):
            raise TypeError("edge_index must be a PyTorch tensor.")

        if node_features.ndim != 2:
            raise ValueError(
                "node_features must have shape [num_nodes, features]."
            )

        if node_features.shape[0] == 0:
            raise ValueError("node_features cannot contain zero nodes.")

        if node_features.shape[1] != self.input_dimension:
            raise ValueError(
                "node_features dimension does not match input_dimension."
            )

        if not node_features.is_floating_point():
            raise TypeError("node_features must have a floating-point dtype.")

        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(
                "edge_index must have shape [2, num_edges]."
            )

        if edge_index.dtype not in (torch.int32, torch.int64):
            raise TypeError("edge_index must contain integer indices.")

        if edge_index.device != node_features.device:
            raise ValueError(
                "node_features and edge_index must be on the same device."
            )

        if node_features.device != self.projection.weight.device:
            raise ValueError(
                "node_features and model parameters must be on the same device."
            )

        if node_features.dtype != self.projection.weight.dtype:
            raise TypeError(
                "node_features dtype must match the model parameter dtype."
            )

        num_nodes = node_features.shape[0]

        if edge_index.numel() > 0:
            if torch.any(edge_index < 0) or torch.any(
                edge_index >= num_nodes
            ):
                raise ValueError(
                    "edge_index contains node indices outside the graph."
                )

        # Add one self-loop per node.
        nodes = torch.arange(
            num_nodes,
            device=edge_index.device,
            dtype=edge_index.dtype,
        )

        self_loops = torch.stack((nodes, nodes))
        all_edges = torch.cat((edge_index, self_loops), dim=1)

        source_nodes = all_edges[0].long()
        target_nodes = all_edges[1].long()

        # Project each node into multiple attention heads.
        projected = self.projection(node_features)

        projected = projected.view(
            num_nodes,
            self.num_heads,
            self.output_dimension,
        )

        source_score = (
            projected * self.attention_source.unsqueeze(0)
        ).sum(dim=-1)

        target_score = (
            projected * self.attention_target.unsqueeze(0)
        ).sum(dim=-1)

        # Calculate attention scores for every directed edge.
        scores = (
            source_score[source_nodes]
            + target_score[target_nodes]
        )

        scores = F.leaky_relu(
            scores,
            negative_slope=self.negative_slope,
        )

        # Normalize incoming edge scores independently per destination.
        edge_count = source_nodes.shape[0]

        indices = target_nodes.unsqueeze(-1).expand(
            edge_count,
            self.num_heads,
        )

        maximum = torch.full(
            (num_nodes, self.num_heads),
            float("-inf"),
            device=node_features.device,
            dtype=scores.dtype,
        )

        maximum.scatter_reduce_(
            0,
            indices,
            scores,
            reduce="amax",
            include_self=True,
        )

        exponentials = torch.exp(scores - maximum[target_nodes])

        denominator = torch.zeros(
            num_nodes,
            self.num_heads,
            device=node_features.device,
            dtype=scores.dtype,
        )

        denominator.index_add_(0, target_nodes, exponentials)

        attention = exponentials / denominator[target_nodes].clamp_min(
            torch.finfo(scores.dtype).tiny
        )

        attention = F.dropout(
            attention,
            p=self.dropout,
            training=self.training,
        )

        # Aggregate weighted messages from source nodes.
        messages = projected[source_nodes] * attention.unsqueeze(-1)

        aggregated = torch.zeros(
            num_nodes,
            self.num_heads,
            self.output_dimension,
            device=node_features.device,
            dtype=projected.dtype,
        )

        aggregated.index_add_(
            0,
            target_nodes,
            messages,
        )

        if self.concat:
            output = aggregated.reshape(
                num_nodes,
                self.num_heads * self.output_dimension,
            )
        else:
            output = aggregated.mean(dim=1)

        if self.bias is not None:
            output = output + self.bias

        return output
