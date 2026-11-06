import pytest
import torch

from core.learning.reinforcement.dqn_network import DQNNetwork


def test_network_returns_q_values_for_single_observation():
    network = DQNNetwork(observation_dim=4, action_dim=2)

    output = network(torch.randn(4))

    assert output.shape == (1, 2)


def test_network_returns_q_values_for_batch():
    network = DQNNetwork(observation_dim=4, action_dim=3)

    output = network(torch.randn(8, 4))

    assert output.shape == (8, 3)


def test_network_supports_custom_hidden_dimensions():
    network = DQNNetwork(
        observation_dim=5,
        action_dim=2,
        hidden_dims=(64, 32, 16),
    )

    output = network(torch.randn(3, 5))

    assert output.shape == (3, 2)
    assert network.hidden_dims == (64, 32, 16)


def test_network_without_default_hidden_dimensions_is_rejected():
    with pytest.raises(ValueError):
        DQNNetwork(4, 2, hidden_dims=())


def test_network_rejects_invalid_observation_dimension():
    with pytest.raises(ValueError):
        DQNNetwork(0, 2)


def test_network_rejects_invalid_action_dimension():
    with pytest.raises(ValueError):
        DQNNetwork(4, 0)


def test_network_rejects_boolean_dimensions():
    with pytest.raises(TypeError):
        DQNNetwork(True, 2)

    with pytest.raises(TypeError):
        DQNNetwork(4, False)


def test_network_rejects_invalid_hidden_dimensions():
    with pytest.raises(ValueError):
        DQNNetwork(4, 2, hidden_dims=(32, 0))


def test_network_rejects_incorrect_observation_shape():
    network = DQNNetwork(4, 2)

    with pytest.raises(ValueError):
        network(torch.randn(3, 5))


def test_network_rejects_three_dimensional_input():
    network = DQNNetwork(4, 2)

    with pytest.raises(ValueError):
        network(torch.randn(2, 3, 4))


def test_network_rejects_integer_observations():
    network = DQNNetwork(4, 2)

    with pytest.raises(TypeError):
        network(torch.tensor([1, 2, 3, 4]))


def test_network_rejects_non_tensor_input():
    network = DQNNetwork(4, 2)

    with pytest.raises(TypeError):
        network([1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_network_rejects_non_finite_observations(invalid_value):
    network = DQNNetwork(4, 2)
    observations = torch.zeros(4)
    observations[0] = invalid_value

    with pytest.raises(ValueError):
        network(observations)


def test_network_rejects_empty_batch():
    network = DQNNetwork(4, 2)

    with pytest.raises(ValueError):
        network(torch.empty(0, 4))


def test_network_supports_gradient_propagation():
    network = DQNNetwork(4, 2)
    observations = torch.randn(5, 4)

    output = network(observations)
    loss = output.square().mean()
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in network.parameters()
        if parameter.grad is not None
    ]

    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(gradient.abs().sum().item() > 0 for gradient in gradients)


def test_dueling_network_returns_q_values_for_single_observation():
    network = DQNNetwork(4, 3, dueling=True)

    output = network(torch.randn(4))

    assert output.shape == (1, 3)


def test_dueling_network_returns_q_values_for_batch():
    network = DQNNetwork(4, 3, dueling=True)

    output = network(torch.randn(8, 4))

    assert output.shape == (8, 3)


def test_dueling_network_uses_centered_advantages():
    network = DQNNetwork(4, 3, hidden_dims=(8,), dueling=True)

    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()

        network.value_stream[-1].bias.fill_(5.0)
        network.advantage_stream[-1].bias.copy_(
            torch.tensor([1.0, 2.0, 3.0])
        )

    output = network(torch.zeros(1, 4))

    expected = torch.tensor([[4.0, 5.0, 6.0]])

    assert torch.allclose(output, expected)


def test_dueling_network_has_separate_value_and_advantage_streams():
    network = DQNNetwork(4, 3, dueling=True)

    assert network.value_stream is not None
    assert network.advantage_stream is not None
    assert network.value_stream[-1].out_features == 1
    assert network.advantage_stream[-1].out_features == 3


def test_standard_network_does_not_create_dueling_streams():
    network = DQNNetwork(4, 3)

    assert network.dueling is False
    assert network.value_stream is None
    assert network.advantage_stream is None


def test_dueling_network_supports_gradient_propagation():
    network = DQNNetwork(4, 3, dueling=True)
    observations = torch.randn(5, 4)

    output = network(observations)
    loss = output.square().mean()
    loss.backward()

    for module in (
        network.network,
        network.value_stream,
        network.advantage_stream,
    ):
        gradients = [
            parameter.grad
            for parameter in module.parameters()
            if parameter.grad is not None
        ]

        assert gradients
        assert all(
            torch.isfinite(gradient).all()
            for gradient in gradients
        )
        assert any(
            gradient.abs().sum().item() > 0
            for gradient in gradients
        )


def test_network_rejects_non_boolean_dueling_option():
    with pytest.raises(TypeError):
        DQNNetwork(4, 2, dueling=1)
