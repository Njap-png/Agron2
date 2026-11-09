import pytest
import torch

from core.learning.reinforcement.td3_network import TD3Actor, TD3Critic


@pytest.fixture
def actor():
    return TD3Actor(
        observation_dim=4,
        action_dim=2,
        action_low=-2.0,
        action_high=3.0,
        hidden_dims=(32, 32),
    )


@pytest.fixture
def critic():
    return TD3Critic(
        observation_dim=4,
        action_dim=2,
        hidden_dims=(32, 32),
    )


def test_td3_actor_initialization(actor):
    assert actor.observation_dim == 4
    assert actor.action_dim == 2
    assert actor.hidden_dims == (32, 32)


def test_td3_actor_forward_shape_and_finite_output(actor):
    actions = actor(torch.randn(5, 4))
    assert actions.shape == (5, 2)
    assert torch.isfinite(actions).all()


def test_td3_actor_accepts_single_observation(actor):
    assert actor(torch.randn(4)).shape == (1, 2)


def test_td3_actor_respects_action_bounds(actor):
    actions = actor(torch.randn(100, 4))
    assert torch.all(actions >= -2.0)
    assert torch.all(actions <= 3.0)


def test_td3_actor_supports_per_dimension_bounds():
    model = TD3Actor(
        4,
        2,
        action_low=[-1.0, 0.0],
        action_high=[1.0, 5.0],
    )
    actions = model(torch.randn(100, 4))

    assert torch.all(actions[:, 0] >= -1.0)
    assert torch.all(actions[:, 0] <= 1.0)
    assert torch.all(actions[:, 1] >= 0.0)
    assert torch.all(actions[:, 1] <= 5.0)


@pytest.mark.parametrize(
    "observation_dim,action_dim",
    [(0, 2), (4, 0), (-1, 2)],
)
def test_td3_actor_rejects_invalid_dimensions(observation_dim, action_dim):
    with pytest.raises(ValueError):
        TD3Actor(observation_dim, action_dim)


def test_td3_actor_receives_gradients(actor):
    observations = torch.randn(8, 4)
    actions = actor(observations)
    loss = actions.square().mean()
    loss.backward()

    gradient = actor.network[-1].weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()


def test_td3_actor_action_bounds_are_registered_buffers(actor):
    buffers = dict(actor.named_buffers())
    assert "action_low" in buffers
    assert "action_high" in buffers


def test_td3_actor_output_is_deterministic(actor):
    observations = torch.randn(5, 4)
    assert torch.equal(actor(observations), actor(observations))


def test_td3_critic_initialization(critic):
    assert critic.observation_dim == 4
    assert critic.action_dim == 2


def test_td3_critic_forward_shape_and_finite_output(critic):
    values = critic(torch.randn(5, 4), torch.randn(5, 2))
    assert values.shape == (5,)
    assert torch.isfinite(values).all()


def test_td3_critic_accepts_single_observation_and_action(critic):
    value = critic(torch.randn(4), torch.randn(2))
    assert value.shape == (1,)


def test_td3_critic_rejects_wrong_observation_shape(critic):
    with pytest.raises(ValueError):
        critic(torch.randn(5, 3), torch.randn(5, 2))


def test_td3_critic_rejects_wrong_action_shape(critic):
    with pytest.raises(ValueError):
        critic(torch.randn(5, 4), torch.randn(5, 3))


def test_td3_critic_rejects_mismatched_batch_sizes(critic):
    with pytest.raises(ValueError):
        critic(torch.randn(5, 4), torch.randn(4, 2))


def test_td3_critic_receives_gradients(critic):
    observations = torch.randn(8, 4)
    actions = torch.randn(8, 2)

    critic(observations, actions).mean().backward()

    gradient = critic.network[-1].weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
