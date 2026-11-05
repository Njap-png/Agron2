import torch
from torch import nn


class GraphConvolution(nn.Module):
    """
    Graph convolution using neighbor message aggregation.

    edge_index[0] contains source nodes.
    edge_index[1] contains destination nodes.

    Every destination node receives messages from its neighbors
    and its own representation through an automatic self-loop.
    """

    def __init__(
        self,
        input_dimension: int,
        output_dimension: int,
        bias: bool = True,
    ):
        super().__init__()

        for name, value in (
            ("input_dimension", input_dimension),
            ("output_dimension", output_dimension),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        self.input_dimension = input_dimension
        self.output_dimension = output_dimension

        self.linear = nn.Linear(
            input_dimension,
            output_dimension,
            bias=bias,
        )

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

        num_nodes = node_features.shape[0]

        if edge_index.numel() > 0:
            if torch.any(edge_index < 0) or torch.any(
                edge_index >= num_nodes
            ):
                raise ValueError(
                    "edge_index contains node indices outside the graph."
                )

        # Transform node features before message aggregation.
        transformed = self.linear(node_features)

        # Add one self-loop for every node.
        self_loops = torch.arange(
            num_nodes,
            device=edge_index.device,
            dtype=edge_index.dtype,
        )

        self_loops = torch.stack((self_loops, self_loops))

        all_edges = torch.cat((edge_index, self_loops), dim=1)

        source_nodes = all_edges[0].long()
        target_nodes = all_edges[1].long()

        # Send each source node's message to its destination.
        aggregated = torch.zeros_like(transformed)

        aggregated.index_add_(
            0,
            target_nodes,
            transformed[source_nodes],
        )

        # Calculate the number of incoming messages per node.
        degree = torch.zeros(
            num_nodes,
            device=node_features.device,
            dtype=transformed.dtype,
        )

        degree.index_add_(
            0,
            target_nodes,
            torch.ones(
                target_nodes.shape[0],
                device=node_features.device,
                dtype=transformed.dtype,
            ),
        )

        # Mean aggregation keeps the scale manageable.
        aggregated = aggregated / degree.clamp_min(1).unsqueeze(-1)

        return aggregated
