import torch
from torch import nn
import torch.nn.functional as F


class MoELoadBalancingLoss(nn.Module):
    """Auxiliary loss that encourages balanced MoE expert utilization."""

    def forward(self, router_probabilities, expert_indices):
        if not isinstance(router_probabilities, torch.Tensor):
            raise TypeError("router_probabilities must be a tensor.")

        if not isinstance(expert_indices, torch.Tensor):
            raise TypeError("expert_indices must be a tensor.")

        if router_probabilities.ndim not in (2, 3):
            raise ValueError(
                "router_probabilities must have shape "
                "[tokens, experts] or [batch, sequence, experts]."
            )

        if expert_indices.ndim != router_probabilities.ndim:
            raise ValueError(
                "expert_indices and router_probabilities must have "
                "the same number of dimensions."
            )

        if not router_probabilities.is_floating_point():
            raise TypeError("router_probabilities must be floating-point.")

        if expert_indices.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise TypeError("expert_indices must contain integer indices.")

        if router_probabilities.shape[:-1] != expert_indices.shape[:-1]:
            raise ValueError(
                "Token dimensions must match between probabilities "
                "and expert indices."
            )

        num_experts = router_probabilities.shape[-1]

        if num_experts <= 0:
            raise ValueError("At least one expert is required.")

        if expert_indices.shape[-1] <= 0:
            raise ValueError("At least one expert must be selected per token.")

        if expert_indices.numel() == 0:
            raise ValueError("expert_indices cannot be empty.")

        if router_probabilities.numel() == 0:
            raise ValueError("router_probabilities cannot be empty.")

        if expert_indices.device != router_probabilities.device:
            raise ValueError(
                "router_probabilities and expert_indices must be "
                "on the same device."
            )

        if (
            torch.any(expert_indices < 0)
            or torch.any(expert_indices >= num_experts)
        ):
            raise ValueError("expert_indices contain an invalid expert index.")

        probabilities = router_probabilities.reshape(
            -1,
            num_experts,
        )

        assignments = expert_indices.reshape(
            -1,
            expert_indices.shape[-1],
        )

        # Fraction of all routing assignments sent to each expert.
        assignment_counts = F.one_hot(
            assignments.long(),
            num_classes=num_experts,
        ).float()

        assignment_fraction = assignment_counts.mean(dim=(0, 1))

        # Average probability assigned to each expert.
        mean_probability = probabilities.mean(dim=0)

        # Standard Mixture of Experts load-balancing objective.
        loss = num_experts * torch.sum(
            assignment_fraction * mean_probability
        )

        return loss
