"""Twin Delayed Deep Deterministic Policy Gradient algorithm."""

import copy
import math
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from core.learning.reinforcement.ddpg import DDPG
from core.learning.reinforcement.td3_network import TD3Actor, TD3Critic


class TD3(DDPG):
    """Off-policy actor-critic algorithm with twin delayed critics."""

    learning_algorithm_name = "td3"

    def __init__(
        self,
        *args: Any,
        policy_delay: int = 2,
        target_policy_noise: float = 0.2,
        target_noise_clip: float = 0.5,
        **kwargs: Any,
    ) -> None:
        self._validate_positive_integer("policy_delay", policy_delay)
        self._validate_nonnegative_real(
            "target_policy_noise", target_policy_noise
        )
        self._validate_nonnegative_real(
            "target_noise_clip", target_noise_clip
        )

        self.policy_delay = int(policy_delay)
        self.target_policy_noise = float(target_policy_noise)
        self.target_noise_clip = float(target_noise_clip)

        self.critic2: TD3Critic | None = None
        self.target_critic2: TD3Critic | None = None
        self.critic2_optimizer: torch.optim.Optimizer | None = None

        super().__init__(*args, **kwargs)

    def configure(
        self,
        observation_dim: int,
        action_dim: int,
    ) -> None:
        """Initialize one actor and two independent online/target critics."""

        if self.is_configured:
            raise RuntimeError("TD3 is already configured.")

        self._validate_positive_integer("observation_dim", observation_dim)
        self._validate_positive_integer("action_dim", action_dim)

        cuda_devices = (
            list(range(torch.cuda.device_count()))
            if torch.cuda.is_available()
            else []
        )

        rng_context = (
            torch.random.fork_rng(devices=cuda_devices)
            if self.seed is not None
            else nullcontext()
        )

        with rng_context:
            if self.seed is not None:
                torch.manual_seed(self.seed)

            actor = TD3Actor(
                observation_dim=int(observation_dim),
                action_dim=int(action_dim),
                action_low=self._action_low,
                action_high=self._action_high,
                hidden_dims=self.hidden_dims,
            ).to(self.device)

            critic1 = TD3Critic(
                observation_dim=int(observation_dim),
                action_dim=int(action_dim),
                hidden_dims=self.hidden_dims,
            ).to(self.device)

            critic2 = TD3Critic(
                observation_dim=int(observation_dim),
                action_dim=int(action_dim),
                hidden_dims=self.hidden_dims,
            ).to(self.device)

        target_actor = copy.deepcopy(actor)
        target_critic1 = copy.deepcopy(critic1)
        target_critic2 = copy.deepcopy(critic2)

        for network in (
            target_actor,
            target_critic1,
            target_critic2,
        ):
            network.eval()

            for parameter in network.parameters():
                parameter.requires_grad_(False)

        actor_optimizer = torch.optim.Adam(
            actor.parameters(),
            lr=self.actor_learning_rate,
        )
        critic1_optimizer = torch.optim.Adam(
            critic1.parameters(),
            lr=self.critic_learning_rate,
        )
        critic2_optimizer = torch.optim.Adam(
            critic2.parameters(),
            lr=self.critic_learning_rate,
        )

        self.actor = actor
        self.critic = critic1
        self.critic2 = critic2

        self.target_actor = target_actor
        self.target_critic = target_critic1
        self.target_critic2 = target_critic2

        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic1_optimizer
        self.critic2_optimizer = critic2_optimizer

        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)

    @torch.no_grad()
    def soft_update_targets(self, tau: float | None = None) -> None:
        """Apply Polyak averaging to all three target networks."""

        self._require_configured()

        if tau is None:
            tau = self.tau
        else:
            self._validate_positive_real("tau", tau)

            if tau > 1:
                raise ValueError("tau must not exceed 1.")

        assert self.actor is not None
        assert self.critic is not None
        assert self.critic2 is not None
        assert self.target_actor is not None
        assert self.target_critic is not None
        assert self.target_critic2 is not None

        for target, online in (
            (self.target_actor, self.actor),
            (self.target_critic, self.critic),
            (self.target_critic2, self.critic2),
        ):
            for target_parameter, online_parameter in zip(
                target.parameters(),
                online.parameters(),
            ):
                target_parameter.lerp_(online_parameter, float(tau))

            for target_buffer, online_buffer in zip(
                target.buffers(),
                online.buffers(),
            ):
                target_buffer.copy_(online_buffer)

    def train_step(
        self,
        batch_size: int | None = None,
    ) -> dict[str, float] | None:
        """Train both critics and periodically update the actor and targets."""

        self._require_configured()

        if batch_size is None:
            batch_size = self.batch_size
        else:
            self._validate_positive_integer("batch_size", batch_size)

        if len(self.replay_buffer) < batch_size:
            return None

        assert self.actor is not None
        assert self.critic is not None
        assert self.critic2 is not None
        assert self.target_actor is not None
        assert self.target_critic is not None
        assert self.target_critic2 is not None
        assert self.actor_optimizer is not None
        assert self.critic_optimizer is not None
        assert self.critic2_optimizer is not None

        transitions = self.replay_buffer.sample(int(batch_size))

        states = torch.stack(
            [item.state for item in transitions]
        ).to(self.device)

        actions = torch.stack(
            [item.action for item in transitions]
        ).to(self.device)

        rewards = torch.tensor(
            [item.reward for item in transitions],
            dtype=torch.float32,
            device=self.device,
        )

        next_states = torch.stack(
            [item.next_state for item in transitions]
        ).to(self.device)

        terminated = torch.tensor(
            [item.terminated for item in transitions],
            dtype=torch.float32,
            device=self.device,
        )

        networks = (
            self.actor,
            self.critic,
            self.critic2,
            self.target_actor,
            self.target_critic,
            self.target_critic2,
        )

        previous_modes = [network.training for network in networks]

        rollback_states = [
            copy.deepcopy(network.state_dict())
            for network in networks
        ]

        optimizers = (
            self.actor_optimizer,
            self.critic_optimizer,
            self.critic2_optimizer,
        )

        rollback_optimizers = [
            copy.deepcopy(optimizer.state_dict())
            for optimizer in optimizers
        ]

        rollback_update_count = self.update_count

        try:
            self.actor.train()
            self.critic.train()
            self.critic2.train()

            self.target_actor.eval()
            self.target_critic.eval()
            self.target_critic2.eval()

            # Target-policy smoothing and clipped double-Q learning.
            with torch.no_grad():
                next_actions = self.target_actor(next_states)

                noise = torch.randn(
                    next_actions.shape,
                    generator=self._generator,
                    device=self.device,
                    dtype=next_actions.dtype,
                ) * self.target_policy_noise

                noise = noise.clamp(
                    -self.target_noise_clip,
                    self.target_noise_clip,
                )

                next_actions = next_actions + noise

                next_actions = torch.maximum(
                    torch.minimum(
                        next_actions,
                        self.target_actor.action_high,
                    ),
                    self.target_actor.action_low,
                )

                target_q1 = self.target_critic(
                    next_states,
                    next_actions,
                )

                target_q2 = self.target_critic2(
                    next_states,
                    next_actions,
                )

                minimum_target_q = torch.minimum(target_q1, target_q2)

                target_q = (
                    rewards
                    + self.gamma
                    * (1.0 - terminated)
                    * minimum_target_q
                )

            predicted_q1 = self.critic(states, actions)
            predicted_q2 = self.critic2(states, actions)

            critic1_loss = F.mse_loss(predicted_q1, target_q)
            critic2_loss = F.mse_loss(predicted_q2, target_q)

            if not (
                torch.isfinite(critic1_loss).item()
                and torch.isfinite(critic2_loss).item()
            ):
                raise ValueError("TD3 produced a non-finite critic loss.")

            self.actor_optimizer.zero_grad(set_to_none=True)
            self.critic_optimizer.zero_grad(set_to_none=True)
            self.critic2_optimizer.zero_grad(set_to_none=True)

            critic1_loss.backward()
            critic2_loss.backward()

            critic_gradient_norms = []

            for critic, optimizer in (
                (self.critic, self.critic_optimizer),
                (self.critic2, self.critic2_optimizer),
            ):
                gradients = [
                    parameter.grad
                    for parameter in critic.parameters()
                    if parameter.grad is not None
                ]

                if not gradients:
                    raise RuntimeError("TD3 critic produced no gradients.")

                if not all(
                    torch.isfinite(gradient).all().item()
                    for gradient in gradients
                ):
                    raise ValueError(
                        "TD3 critic produced non-finite gradients."
                    )

                if self.gradient_clip is not None:
                    gradient_norm = nn.utils.clip_grad_norm_(
                        critic.parameters(),
                        self.gradient_clip,
                    )
                else:
                    gradient_norm = torch.sqrt(
                        sum(
                            gradient.square().sum()
                            for gradient in gradients
                        )
                    )

                if not torch.isfinite(gradient_norm).item():
                    raise ValueError(
                        "TD3 critic gradient norm is non-finite."
                    )

                critic_gradient_norms.append(gradient_norm)
                optimizer.step()

            self.update_count += 1

            actor_updated = self.update_count % self.policy_delay == 0
            actor_loss_value = 0.0
            actor_gradient_norm_value = 0.0

            if actor_updated:
                critic_gradient_states = [
                    parameter.requires_grad
                    for critic in (self.critic, self.critic2)
                    for parameter in critic.parameters()
                ]

                critic_parameters = [
                    parameter
                    for critic in (self.critic, self.critic2)
                    for parameter in critic.parameters()
                ]

                for parameter in critic_parameters:
                    parameter.requires_grad_(False)

                try:
                    predicted_actions = self.actor(states)

                    actor_loss = -self.critic(
                        states,
                        predicted_actions,
                    ).mean()

                    if not torch.isfinite(actor_loss).item():
                        raise ValueError(
                            "TD3 produced a non-finite actor loss."
                        )

                    self.actor_optimizer.zero_grad(set_to_none=True)
                    actor_loss.backward()

                finally:
                    for parameter, requires_grad in zip(
                        critic_parameters,
                        critic_gradient_states,
                    ):
                        parameter.requires_grad_(requires_grad)

                actor_gradients = [
                    parameter.grad
                    for parameter in self.actor.parameters()
                    if parameter.grad is not None
                ]

                if not actor_gradients:
                    raise RuntimeError(
                        "TD3 actor produced no gradients."
                    )

                if not all(
                    torch.isfinite(gradient).all().item()
                    for gradient in actor_gradients
                ):
                    raise ValueError(
                        "TD3 actor produced non-finite gradients."
                    )

                if self.gradient_clip is not None:
                    actor_gradient_norm = nn.utils.clip_grad_norm_(
                        self.actor.parameters(),
                        self.gradient_clip,
                    )
                else:
                    actor_gradient_norm = torch.sqrt(
                        sum(
                            gradient.square().sum()
                            for gradient in actor_gradients
                        )
                    )

                if not torch.isfinite(actor_gradient_norm).item():
                    raise ValueError(
                        "TD3 actor gradient norm is non-finite."
                    )

                self.actor_optimizer.step()

                actor_loss_value = float(actor_loss.detach().item())
                actor_gradient_norm_value = float(
                    actor_gradient_norm.detach().item()
                )

                # TD3 updates all target networks only after actor updates.
                self.soft_update_targets()

            for optimizer in optimizers:
                for state in optimizer.state.values():
                    for value in state.values():
                        if (
                            torch.is_tensor(value)
                            and not torch.isfinite(value).all().item()
                        ):
                            raise ValueError(
                                "TD3 optimizer produced non-finite state."
                            )

            for network in networks:
                if not all(
                    torch.isfinite(parameter).all().item()
                    for parameter in network.parameters()
                ):
                    raise ValueError(
                        "TD3 produced non-finite network parameters."
                    )

            metrics = {
                "actor_loss": actor_loss_value,
                "critic1_loss": float(critic1_loss.detach().item()),
                "critic2_loss": float(critic2_loss.detach().item()),
                "critic_loss": float(
                    (critic1_loss + critic2_loss).detach().item()
                ),
                "mean_q1": float(predicted_q1.detach().mean().item()),
                "mean_q2": float(predicted_q2.detach().mean().item()),
                "mean_target_q": float(target_q.mean().item()),
                "critic1_gradient_norm": float(
                    critic_gradient_norms[0].detach().item()
                ),
                "critic2_gradient_norm": float(
                    critic_gradient_norms[1].detach().item()
                ),
                "actor_gradient_norm": actor_gradient_norm_value,
                "actor_updated": float(actor_updated),
                "transitions": float(batch_size),
                "updates": float(self.update_count),
            }

            if not all(math.isfinite(value) for value in metrics.values()):
                raise ValueError("TD3 produced non-finite metrics.")

            return metrics

        except Exception:
            for network, state in zip(networks, rollback_states):
                network.load_state_dict(state)

            for optimizer, state in zip(
                optimizers,
                rollback_optimizers,
            ):
                optimizer.load_state_dict(state)

            self.update_count = rollback_update_count

            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)

            raise

        finally:
            for network, training_mode in zip(networks, previous_modes):
                network.train(training_mode)

    def update(
        self,
        batch_size: int | None = None,
    ) -> dict[str, float] | None:
        """Alias for train_step()."""

        return self.train_step(batch_size=batch_size)


__all__ = ["TD3"]
