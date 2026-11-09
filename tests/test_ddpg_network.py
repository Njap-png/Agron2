import pytest
import torch

from core.learning.reinforcement.ddpg_network import DDPGActor, DDPGCritic


@pytest.fixture
def actor():
    return DDPGActor(
        observation_dim=4,
        action_dim=2,
        action_low=-2.0,
        action_high=3.0,
        hidden_dims=(32, 32),
    )


@pytest.fixture
def critic():
    return DDPGCritic(
        observation_dim=4,
        action_dim=2,
        hidden_dims=(32, 32),
    )


def test_actor_initialization(actor):
    assert actor.observation_dim == 4
    assert actor.action_dim == 2
    assert actor.hidden_dims == (32, 32)


def test_actor_forward_shapes(actor):
    actions = actor(torch.randn(5, 4))
    assert actions.shape == (5, 2)
    assert torch.isfinite(actions).all()


def test_actor_accepts_single_observation(actor):
    assert actor(torch.randn(4)).shape == (1, 2)


def test_actor_respects_scalar_action_bounds(actor):
    actions = actor(torch.randn(100, 4))
    assert torch.all(actions >= -2.0)
    assert torch.all(actions <= 3.0)


def test_actor_respects_per_dimension_action_bounds():
    model = DDPGActor(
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
def test_actor_rejects_invalid_dimensions(observation_dim, action_dim):
    with pytest.raises(ValueError):
        DDPGActor(observation_dim, action_dim)


@pytest.mark.parametrize(
    "observation_dim,action_dim",
    [(True, 2), (4, False), (4.5, 2)],
)
def test_actor_rejects_non_integer_dimensions(observation_dim, action_dim):
    with pytest.raises(TypeError):
        DDPGActor(observation_dim, action_dim)


@pytest.mark.parametrize("hidden_dims", [(), [], None, 32])
def test_actor_rejects_invalid_hidden_dims(hidden_dims):
    with pytest.raises(ValueError):
        DDPGActor(4, 2, hidden_dims=hidden_dims)


@pytest.mark.parametrize("bounds", [(2.0, 1.0), (1.0, 1.0)])
def test_actor_rejects_invalid_action_bounds(bounds):
    with pytest.raises(ValueError):
        DDPGActor(4, 2, action_low=bounds[0], action_high=bounds[1])


def test_actor_rejects_wrong_action_bound_shape():
    with pytest.raises(ValueError):
        DDPGActor(4, 2, action_low=[-1.0, -2.0, -3.0])


def test_actor_rejects_non_finite_action_bounds():
    with pytest.raises(ValueError):
        DDPGActor(4, 2, action_low=float("-inf"))



@pytest.mark.parametrize(
    "bounds",
    [
        {"action_low": True},
        {"action_high": False},
        {"action_low": [False, 0.0]},
        {"action_high": [1.0, True]},
    ],
)
def test_actor_rejects_boolean_action_bounds(bounds):
    with pytest.raises(TypeError):
        DDPGActor(4, 2, **bounds)


@pytest.mark.parametrize(
    "observations",
    [
        torch.ones(2, 4, 3),
        torch.ones(2, 5),
        torch.empty(0, 4),
        torch.tensor([[float("nan"), 1, 2, 3]]),
        torch.tensor([[float("inf"), 1, 2, 3]]),
        torch.tensor([[True, False, True, False]]),
    ],
)
def test_actor_rejects_invalid_observations(actor, observations):
    with pytest.raises((TypeError, ValueError)):
        actor(observations)


def test_critic_initialization(critic):
    assert critic.observation_dim == 4
    assert critic.action_dim == 2


def test_critic_forward_shapes(critic):
    values = critic(torch.randn(5, 4), torch.randn(5, 2))
    assert values.shape == (5,)
    assert torch.isfinite(values).all()


def test_critic_accepts_single_observation_and_action(critic):
    value = critic(torch.randn(4), torch.randn(2))
    assert value.shape == (1,)


def test_critic_rejects_wrong_observation_shape(critic):
    with pytest.raises(ValueError):
        critic(torch.randn(5, 3), torch.randn(5, 2))


def test_critic_rejects_wrong_action_shape(critic):
    with pytest.raises(ValueError):
        critic(torch.randn(5, 4), torch.randn(5, 3))


def test_critic_rejects_mismatched_batch_sizes(critic):
    with pytest.raises(ValueError):
        critic(torch.randn(5, 4), torch.randn(4, 2))


@pytest.mark.parametrize(
    "observations,actions",
    [
        (torch.tensor([[float("nan"), 1, 2, 3]]), torch.zeros(1, 2)),
        (torch.zeros(1, 4), torch.tensor([[float("inf"), 0.0]])),
        (torch.tensor([[True, False, True, False]]), torch.zeros(1, 2)),
        (torch.zeros(1, 4), torch.tensor([[1 + 2j, 0.0]])),
    ],
)
def test_critic_rejects_invalid_values(critic, observations, actions):
    with pytest.raises((TypeError, ValueError)):
        critic(observations, actions)


def test_actor_and_critic_receive_gradients(actor, critic):
    observations = torch.randn(8, 4)
    actions = actor(observations)
    values = critic(observations, actions)

    (-values.mean()).backward()

    assert actor.network[-1].weight.grad is not None
    assert critic.network[-1].weight.grad is not None
    assert torch.isfinite(actor.network[-1].weight.grad).all()
    assert torch.isfinite(critic.network[-1].weight.grad).all()


def test_action_bounds_are_registered_buffers(actor):
    assert "action_low" in dict(actor.named_buffers())
    assert "action_high" in dict(actor.named_buffers())


def test_actor_deterministic_output(actor):
    observations = torch.randn(5, 4)
    assert torch.equal(actor(observations), actor(observations))
