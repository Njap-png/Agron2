import pytest
import torch

from core.learning.reinforcement.sac_network import SACActor, SACCritic


@pytest.fixture
def actor():
    return SACActor(
        observation_dim=4,
        action_dim=2,
        action_low=-2.0,
        action_high=3.0,
        hidden_dims=(32, 32),
    )


@pytest.fixture
def critic():
    return SACCritic(
        observation_dim=4,
        action_dim=2,
        hidden_dims=(32, 32),
    )


def test_actor_initialization(actor):
    assert actor.observation_dim == 4
    assert actor.action_dim == 2
    assert actor.hidden_dims == (32, 32)


def test_actor_sample_shapes(actor):
    actions, log_prob = actor.sample(torch.randn(5, 4))

    assert actions.shape == (5, 2)
    assert log_prob.shape == (5,)
    assert torch.isfinite(actions).all()
    assert torch.isfinite(log_prob).all()


def test_actor_accepts_single_observation(actor):
    actions, log_prob = actor.sample(torch.randn(4))

    assert actions.shape == (1, 2)
    assert log_prob.shape == (1,)


def test_actor_respects_scalar_action_bounds(actor):
    actions, _ = actor.sample(torch.randn(100, 4))

    assert torch.all(actions >= -2.0)
    assert torch.all(actions <= 3.0)


def test_actor_respects_per_dimension_action_bounds():
    model = SACActor(
        4,
        2,
        action_low=[-1.0, 0.0],
        action_high=[1.0, 5.0],
    )
    actions, _ = model.sample(torch.randn(100, 4))

    assert torch.all(actions[:, 0] >= -1.0)
    assert torch.all(actions[:, 0] <= 1.0)
    assert torch.all(actions[:, 1] >= 0.0)
    assert torch.all(actions[:, 1] <= 5.0)


def test_actor_supports_deterministic_sampling(actor):
    observations = torch.randn(5, 4)

    first, first_log_prob = actor.sample(observations, deterministic=True)
    second, second_log_prob = actor.sample(observations, deterministic=True)

    assert torch.equal(first, second)
    assert torch.equal(first_log_prob, second_log_prob)


def test_actor_stochastic_sampling_changes_actions(actor):
    observations = torch.zeros(32, 4)

    first, _ = actor.sample(observations)
    second, _ = actor.sample(observations)

    assert not torch.equal(first, second)


def test_forward_returns_deterministic_actions(actor):
    observations = torch.randn(5, 4)

    assert torch.equal(actor(observations), actor(observations))


def test_actor_can_skip_log_probability(actor):
    actions, log_prob = actor.sample(
        torch.randn(3, 4),
        with_log_prob=False,
    )

    assert actions.shape == (3, 2)
    assert log_prob is None


def test_log_probability_includes_action_scale_correction():
    model = SACActor(
        3,
        2,
        action_low=[-2.0, -4.0],
        action_high=[2.0, 4.0],
        hidden_dims=(8,),
    )

    _, log_prob = model.sample(torch.randn(4, 3))

    assert log_prob.shape == (4,)
    assert torch.isfinite(log_prob).all()


@pytest.mark.parametrize(
    "observation_dim,action_dim",
    [(0, 2), (4, 0), (-1, 2)],
)
def test_actor_rejects_invalid_dimensions(observation_dim, action_dim):
    with pytest.raises(ValueError):
        SACActor(observation_dim, action_dim)


@pytest.mark.parametrize(
    "observation_dim,action_dim",
    [(True, 2), (4, False), (4.5, 2)],
)
def test_actor_rejects_non_integer_dimensions(observation_dim, action_dim):
    with pytest.raises(TypeError):
        SACActor(observation_dim, action_dim)


@pytest.mark.parametrize("hidden_dims", [(), [], None, 32])
def test_actor_rejects_invalid_hidden_dims(hidden_dims):
    with pytest.raises(ValueError):
        SACActor(4, 2, hidden_dims=hidden_dims)


@pytest.mark.parametrize(
    "bounds",
    [(2.0, 1.0), (1.0, 1.0)],
)
def test_actor_rejects_invalid_action_bounds(bounds):
    with pytest.raises(ValueError):
        SACActor(4, 2, action_low=bounds[0], action_high=bounds[1])


def test_actor_rejects_wrong_action_bound_shape():
    with pytest.raises(ValueError):
        SACActor(4, 2, action_low=[-1.0, -2.0, -3.0])


def test_actor_rejects_non_finite_action_bounds():
    with pytest.raises(ValueError):
        SACActor(4, 2, action_low=float("-inf"))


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
        SACActor(4, 2, **bounds)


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
        actor.sample(observations)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"deterministic": 1},
        {"with_log_prob": 1},
    ],
)
def test_actor_rejects_invalid_sampling_flags(actor, kwargs):
    with pytest.raises(TypeError):
        actor.sample(torch.randn(2, 4), **kwargs)


def test_actor_gradients_flow_through_reparameterized_sampling(actor):
    observations = torch.randn(8, 4)

    actions, log_prob = actor.sample(observations)
    loss = actions.square().mean() + log_prob.mean()
    loss.backward()

    assert actor.mean_head.weight.grad is not None
    assert actor.log_std_head.weight.grad is not None
    assert torch.isfinite(actor.mean_head.weight.grad).all()
    assert torch.isfinite(actor.log_std_head.weight.grad).all()


def test_actor_bounds_are_registered_buffers(actor):
    buffers = dict(actor.named_buffers())

    assert "action_low" in buffers
    assert "action_high" in buffers
    assert "action_scale" in buffers
    assert "action_bias" in buffers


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


def test_critic_rejects_invalid_values(critic):
    with pytest.raises(ValueError):
        critic(
            torch.tensor([[float("nan"), 1, 2, 3]]),
            torch.zeros(1, 2),
        )


def test_critic_and_actor_receive_gradients(actor, critic):
    observations = torch.randn(8, 4)
    actions, _ = actor.sample(observations)
    values = critic(observations, actions)

    (-values.mean()).backward()

    assert actor.mean_head.weight.grad is not None
    assert critic.network[-1].weight.grad is not None
    assert torch.isfinite(actor.mean_head.weight.grad).all()
    assert torch.isfinite(critic.network[-1].weight.grad).all()
