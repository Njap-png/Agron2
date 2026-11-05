import torch
from torch import nn


class GraphPooling(nn.Module):
    """
    Combine node representations into graph-level representations.

    Supported methods:
        mean: Average node representations.
        max: Select maximum feature values.
        sum: Add node representations.

    The optional batch tensor identifies which graph each node belongs to.
    """

    SUPPORTED_METHODS = ("mean", "max", "sum")

    def __init__(self, method: str = "mean"):
        super().__init__()

        if not isinstance(method, str):
            raise TypeError("method must be a string.")

        if method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"method must be one of {self.SUPPORTED_METHODS}."
            )

        self.method = method

    def forward(
        self,
        node_features: torch.Tensor,
        batch: torch.Tensor | None = None,
        num_graphs: int | None = None,
    ) -> torch.Tensor:
        if not isinstance(node_features, torch.Tensor):
            raise TypeError("node_features must be a PyTorch tensor.")

        if node_features.ndim != 2:
            raise ValueError(
                "node_features must have shape [num_nodes, features]."
            )

        if node_features.shape[0] == 0:
            raise ValueError("node_features cannot contain zero nodes.")

        if node_features.shape[1] == 0:
            raise ValueError("node_features cannot have zero features.")

        if not node_features.is_floating_point():
            raise TypeError("node_features must have a floating-point dtype.")

        num_nodes = node_features.shape[0]

        if batch is None:
            if num_graphs is not None:
                if (
                    isinstance(num_graphs, bool)
                    or not isinstance(num_graphs, int)
                ):
                    raise TypeError("num_graphs must be an integer.")

                if num_graphs != 1:
                    raise ValueError(
                        "num_graphs must be 1 when batch is not provided."
                    )

            batch = torch.zeros(
                num_nodes,
                dtype=torch.long,
                device=node_features.device,
            )
            graph_count = 1

        else:
            if not isinstance(batch, torch.Tensor):
                raise TypeError("batch must be a PyTorch tensor or None.")

            if batch.ndim != 1 or batch.shape[0] != num_nodes:
                raise ValueError(
                    "batch must have shape [num_nodes]."
                )

            if batch.dtype not in (torch.int32, torch.int64):
                raise TypeError("batch must contain integer graph indices.")

            if batch.device != node_features.device:
                raise ValueError(
                    "batch and node_features must be on the same device."
                )

            if torch.any(batch < 0):
                raise ValueError("batch cannot contain negative graph indices.")

            if num_graphs is not None:
                if (
                    isinstance(num_graphs, bool)
                    or not isinstance(num_graphs, int)
                ):
                    raise TypeError("num_graphs must be an integer.")

                if num_graphs <= 0:
                    raise ValueError("num_graphs must be positive.")

                if torch.any(batch >= num_graphs):
                    raise ValueError(
                        "batch contains graph indices outside num_graphs."
                    )

                graph_count = num_graphs
            else:
                graph_count = int(batch.max().item()) + 1

        batch = batch.long()

        counts = torch.zeros(
            graph_count,
            device=node_features.device,
            dtype=node_features.dtype,
        )

        counts.index_add_(
            0,
            batch,
            torch.ones(
                num_nodes,
                device=node_features.device,
                dtype=node_features.dtype,
            ),
        )

        if self.method in ("sum", "mean"):
            output = torch.zeros(
                graph_count,
                node_features.shape[1],
                device=node_features.device,
                dtype=node_features.dtype,
            )

            output.index_add_(0, batch, node_features)

            if self.method == "mean":
                output = output / counts.clamp_min(1).unsqueeze(-1)

            return output

        output = torch.full(
            (graph_count, node_features.shape[1]),
            float("-inf"),
            device=node_features.device,
            dtype=node_features.dtype,
        )

        indices = batch.unsqueeze(-1).expand_as(node_features)

        output.scatter_reduce_(
            0,
            indices,
            node_features,
            reduce="amax",
            include_self=True,
        )

        # Empty graphs receive zero representations.
        output = torch.where(
            counts.unsqueeze(-1) > 0,
            output,
            torch.zeros_like(output),
        )

        return output
