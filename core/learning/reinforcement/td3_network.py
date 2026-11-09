"""Network components for Twin Delayed DDPG."""

from core.learning.reinforcement.ddpg_network import (
    DDPGActor,
    DDPGCritic,
)


class TD3Actor(DDPGActor):
    """Bounded deterministic actor used by TD3."""

    pass


class TD3Critic(DDPGCritic):
    """Independent Q-network used by TD3."""

    pass


__all__ = [
    "TD3Actor",
    "TD3Critic",
]
