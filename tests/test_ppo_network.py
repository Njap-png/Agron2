import pytest
import torch

from core.learning.reinforcement.ppo_network import PPOActorCritic


def test_discrete_network_output_shapes():
    network = PPOActorCritic(4, 3)

    logits, values = network(torch.zeros(5, 4))

    assert logits.shape == (5, 3)
    assert values.shape == (5,)


def test_continuous_network_output_shapes():
    network = PPOActorCritic(4, 2, continuous=True)

    means, values = network(torch.zeros(5, 4))

    assert means.shape == (5, 2)
    assert values.shape == (5,)
    assert network.log_std.shape == (2,)


def test_discrete_network_samples_valid_actions():
    network = PPOActorCritic(4, 3)

    actions, log_probs, values = network.act(torch.zeros(8, 4))

    assert actions.shape == (8,)
    assert torch.all(actions >= 0)
    assert torch.all(actions < 3)
    assert log_probs.shape == (8,)
    assert values.shape == (8,)


def test_continuous_network_samples_valid_actions():
    network = PPOActorCritic(4, 2, continuous=True)

    actions, log_probs, values = network.act(torch.zeros(8, 4))

    assert actions.shape == (8, 2)
    assert torch.isfinite(actions).all()
    assert log_probs.shape == (8,)
    assert values.shape == (8,)


def test_discrete_deterministic_actions_choose_highest_logit():
    network = PPOActorCritic(4, 3)

    with torch.no_grad():
        network.actor.weight.zero_()
        network.actor.bias.copy_(torch.tensor([0.0, 5.0, 1.0]))

    actions = network.predict(torch.zeros(2, 4))

    assert torch.equal(actions, torch.tensor([1, 1]))


def test_continuous_deterministic_actions_use_distribution_mean():
    network = PPOActorCritic(4, 2, continuous=True)

    with torch.no_grad():
        network.actor.weight.zero_()
        network.actor.bias.copy_(torch.tensor([1.5, -2.0]))

    actions = network.predict(torch.zeros(2, 4))

    assert torch.allclose(
        actions,
        torch.tensor([[1.5, -2.0], [1.5, -2.0]]),
    )


def test_discrete_evaluate_actions_returns_metrics():
    network = PPOActorCritic(4, 3)

    log_probs, values, entropy = network.evaluate_actions(
        torch.zeros(4, 4),
        torch.tensor([0, 1, 2, 0]),
    )

    assert log_probs.shape == (4,)
    assert values.shape == (4,)
    assert entropy.shape == (4,)
    assert torch.isfinite(log_probs).all()
    assert torch.all(entropy > 0)


def test_continuous_evaluate_actions_returns_metrics():
    network = PPOActorCritic(4, 2, continuous=True)

    log_probs, values, entropy = network.evaluate_actions(
        torch.zeros(4, 4),
        torch.zeros(4, 2),
    )

    assert log_probs.shape == (4,)
    assert values.shape == (4,)
    assert entropy.shape == (4,)
    assert torch.isfinite(log_probs).all()
    assert torch.isfinite(entropy).all()


def test_network_supports_single_observation():
    network = PPOActorCritic(4, 2)

    logits, values = network([0.0, 0.0, 0.0, 0.0])

    assert logits.shape == (1, 2)
    assert values.shape == (1,)


def test_network_supports_custom_hidden_dimensions():
    network = PPOActorCritic(4, 2, hidden_dims=(32, 16, 8))

    assert network.hidden_dims == (32, 16, 8)

    logits, values = network(torch.zeros(3, 4))

    assert logits.shape == (3, 2)
    assert values.shape == (3,)


def test_network_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        PPOActorCritic(0, 2)

    with pytest.raises(ValueError):
        PPOActorCritic(4, 0)


def test_network_rejects_boolean_dimensions():
    with pytest.raises(TypeError):
        PPOActorCritic(True, 2)


def test_network_rejects_invalid_hidden_dimensions():
    with pytest.raises(ValueError):
        PPOActorCritic(4, 2, hidden_dims=())

    with pytest.raises(ValueError):
        PPOActorCritic(4, 2, hidden_dims=(32, 0))


def test_network_rejects_invalid_observation_shape():
    network = PPOActorCritic(4, 2)

    with pytest.raises(ValueError):
        network(torch.zeros(2, 3))


def test_network_rejects_non_finite_observations():
    network = PPOActorCritic(4, 2)

    with pytest.raises(ValueError):
        network([[0.0, 0.0, float("nan"), 0.0]])


def test_network_rejects_invalid_discrete_actions():
    network = PPOActorCritic(4, 3)

    with pytest.raises(ValueError):
        network.evaluate_actions(
            torch.zeros(2, 4),
            torch.tensor([0, 3]),
        )


def test_network_rejects_floating_discrete_actions():
    network = PPOActorCritic(4, 3)

    with pytest.raises(TypeError):
        network.evaluate_actions(
            torch.zeros(2, 4),
            torch.tensor([0.0, 1.0]),
        )


def test_network_rejects_invalid_continuous_action_shape():
    network = PPOActorCritic(4, 2, continuous=True)

    with pytest.raises(ValueError):
        network.evaluate_actions(
            torch.zeros(2, 4),
            torch.zeros(2, 3),
        )


def test_network_gradients_flow_through_actor_and_critic():
    network = PPOActorCritic(4, 3)

    observations = torch.randn(5, 4)
    actions = torch.tensor([0, 1, 2, 0, 1])

    log_probs, values, entropy = network.evaluate_actions(
        observations,
        actions,
    )

    loss = -log_probs.mean() + values.square().mean() - entropy.mean()
    loss.backward()

    assert network.actor.weight.grad is not None
    assert network.critic.weight.grad is not None
    assert network.feature_extractor[0].weight.grad is not None


def test_continuous_network_learns_standard_deviation():
    network = PPOActorCritic(4, 2, continuous=True)

    actions = torch.zeros(5, 2)

    log_probs, values, entropy = network.evaluate_actions(
        torch.randn(5, 4),
        actions,
    )

    loss = -log_probs.mean() - entropy.mean() + values.square().mean()
    loss.backward()

    assert network.log_std.grad is not None
    assert torch.isfinite(network.log_std.grad).all()


def test_network_predict_runs_without_gradients():
    network = PPOActorCritic(4, 2)

    actions = network.predict(torch.zeros(2, 4))

    assert not actions.requires_grad


def test_network_rejects_invalid_deterministic_flag():
    network = PPOActorCritic(4, 2)

    with pytest.raises(TypeError):
        network.act(torch.zeros(2, 4), deterministic=1)


def test_network_rejects_invalid_continuous_action_values():
    network = PPOActorCritic(4, 2, continuous=True)

    with pytest.raises(ValueError):
        network.evaluate_actions(
            torch.zeros(2, 4),
            torch.tensor([[0.0, float("inf")], [0.0, 0.0]]),
        )
