import pytest
import torch

from core.learning.reinforcement.a2c_network import A2CActorCritic


@pytest.fixture
def network():
    return A2CActorCritic(
        observation_dim=4,
        action_dim=3,
        hidden_dims=(32, 32),
    )


def test_network_initialization():
    model = A2CActorCritic(4, 3)
    assert model.observation_dim == 4
    assert model.action_dim == 3
    assert model.hidden_dims == (128, 128)


@pytest.mark.parametrize(
    "observation_dim,action_dim",
    [
        (0, 3),
        (4, 0),
        (-1, 3),
        (4, -2),
    ],
)
def test_rejects_invalid_dimensions(observation_dim, action_dim):
    with pytest.raises(ValueError):
        A2CActorCritic(observation_dim, action_dim)


@pytest.mark.parametrize(
    "observation_dim,action_dim",
    [
        (True, 3),
        (4, False),
        (4.5, 3),
    ],
)
def test_rejects_non_integer_dimensions(observation_dim, action_dim):
    with pytest.raises(TypeError):
        A2CActorCritic(observation_dim, action_dim)


@pytest.mark.parametrize("hidden_dims", [(), [], None, 32])
def test_rejects_invalid_hidden_dimensions(hidden_dims):
    with pytest.raises(ValueError):
        A2CActorCritic(4, 3, hidden_dims=hidden_dims)


@pytest.mark.parametrize("hidden_dims", [(32, 0), (32, -4), (True, 32)])
def test_rejects_invalid_hidden_layer_sizes(hidden_dims):
    with pytest.raises((TypeError, ValueError)):
        A2CActorCritic(4, 3, hidden_dims=hidden_dims)


def test_forward_shapes(network):
    logits, values = network(torch.randn(5, 4))

    assert logits.shape == (5, 3)
    assert values.shape == (5,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()


def test_accepts_single_observation(network):
    logits, values = network(torch.randn(4))

    assert logits.shape == (1, 3)
    assert values.shape == (1,)


def test_rejects_empty_observation_batch(network):
    with pytest.raises(ValueError):
        network(torch.empty(0, 4))


@pytest.mark.parametrize(
    "observations",
    [
        torch.ones(5, 4, 2),
        torch.ones(5, 5),
    ],
)
def test_rejects_wrong_observation_shape(network, observations):
    with pytest.raises(ValueError):
        network(observations)


@pytest.mark.parametrize(
    "observations",
    [
        torch.tensor([[True, False, True, False]]),
        torch.tensor([[1 + 2j, 2, 3, 4]]),
        torch.tensor([[float("nan"), 1, 2, 3]]),
        torch.tensor([[float("inf"), 1, 2, 3]]),
    ],
)
def test_rejects_invalid_observation_values(network, observations):
    with pytest.raises((TypeError, ValueError)):
        network(observations)


def test_rejects_non_numeric_observations(network):
    with pytest.raises(TypeError):
        network([["a", "b", "c", "d"]])


def test_evaluate_actions_shapes(network):
    observations = torch.randn(5, 4)
    actions = torch.tensor([0, 1, 2, 0, 1])

    log_probs, values, entropy = network.evaluate_actions(
        observations,
        actions,
    )

    assert log_probs.shape == (5,)
    assert values.shape == (5,)
    assert entropy.shape == (5,)


def test_accepts_column_vector_actions(network):
    observations = torch.randn(3, 4)
    actions = torch.tensor([[0], [1], [2]])

    log_probs, values, entropy = network.evaluate_actions(
        observations,
        actions,
    )

    assert log_probs.shape == (3,)
    assert values.shape == (3,)
    assert entropy.shape == (3,)


@pytest.mark.parametrize(
    "actions",
    [
        torch.tensor([0.0, 1.0]),
        torch.tensor([True, False]),
        torch.tensor([0, 1, 2]),
        torch.tensor([[0, 1]]),
        torch.tensor([-1, 0]),
        torch.tensor([0, 3]),
    ],
)
def test_rejects_invalid_actions(network, actions):
    observations = torch.randn(2, 4)

    with pytest.raises((TypeError, ValueError)):
        network.evaluate_actions(observations, actions)


def test_rejects_non_numeric_actions(network):
    with pytest.raises(TypeError):
        network.evaluate_actions(
            torch.randn(2, 4),
            ["left", "right"],
        )


def test_deterministic_action_selection(network):
    observations = torch.randn(8, 4)

    first = network.act(observations, deterministic=True)[0]
    second = network.act(observations, deterministic=True)[0]

    assert torch.equal(first, second)


def test_deterministic_actions_are_greedy(network):
    observations = torch.randn(8, 4)

    actions, _, _ = network.act(
        observations,
        deterministic=True,
    )

    logits, _ = network(observations)

    assert torch.equal(actions, logits.argmax(dim=-1))


def test_seeded_action_selection_is_reproducible(network):
    observations = torch.randn(20, 4)

    generator_one = torch.Generator().manual_seed(123)
    generator_two = torch.Generator().manual_seed(123)

    actions_one, _, _ = network.act(
        observations,
        generator=generator_one,
    )
    actions_two, _, _ = network.act(
        observations,
        generator=generator_two,
    )

    assert torch.equal(actions_one, actions_two)


def test_rejects_invalid_deterministic_argument(network):
    with pytest.raises(TypeError):
        network.act(torch.randn(2, 4), deterministic=1)


def test_predict_returns_valid_actions(network):
    actions = network.predict(torch.randn(6, 4))

    assert actions.shape == (6,)
    assert torch.all(actions >= 0)
    assert torch.all(actions < network.action_dim)


def test_actor_and_critic_receive_gradients(network):
    observations = torch.randn(8, 4)
    actions = torch.randint(0, 3, (8,))

    log_probs, values, entropy = network.evaluate_actions(
        observations,
        actions,
    )

    loss = -log_probs.mean() + values.square().mean() - 0.01 * entropy.mean()
    loss.backward()

    assert network.actor.weight.grad is not None
    assert network.critic.weight.grad is not None
    assert network.feature_extractor[0].weight.grad is not None

    assert torch.isfinite(network.actor.weight.grad).all()
    assert torch.isfinite(network.critic.weight.grad).all()


def test_action_selection_does_not_build_gradients(network):
    actions, log_probs, values = network.act(torch.randn(4, 4))

    assert not actions.requires_grad
    assert not log_probs.requires_grad
    assert not values.requires_grad
