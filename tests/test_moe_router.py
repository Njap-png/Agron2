import pytest
import torch

from core.architectures.moe.router import MoERouter


def test_router_returns_expected_shapes():
    router = MoERouter(d_model=32, num_experts=4, top_k=2)

    outputs = router(torch.randn(2, 8, 32))

    assert outputs["router_logits"].shape == (2, 8, 4)
    assert outputs["router_probabilities"].shape == (2, 8, 4)
    assert outputs["expert_indices"].shape == (2, 8, 2)
    assert outputs["routing_weights"].shape == (2, 8, 2)


def test_router_supports_top_one():
    router = MoERouter(d_model=16, num_experts=4, top_k=1)

    outputs = router(torch.randn(2, 5, 16))

    assert outputs["expert_indices"].shape == (2, 5, 1)
    assert outputs["routing_weights"].shape == (2, 5, 1)


def test_router_supports_all_experts():
    router = MoERouter(d_model=16, num_experts=4, top_k=4)

    outputs = router(torch.randn(2, 5, 16))

    assert outputs["expert_indices"].shape == (2, 5, 4)


def test_router_supports_two_dimensional_inputs():
    router = MoERouter(d_model=16, num_experts=4, top_k=2)

    outputs = router(torch.randn(10, 16))

    assert outputs["router_logits"].shape == (10, 4)
    assert outputs["expert_indices"].shape == (10, 2)


def test_selected_expert_indices_are_valid():
    router = MoERouter(d_model=16, num_experts=4, top_k=2)

    outputs = router(torch.randn(2, 5, 16))
    indices = outputs["expert_indices"]

    assert torch.all(indices >= 0)
    assert torch.all(indices < 4)


def test_selected_experts_are_unique_per_token():
    router = MoERouter(d_model=16, num_experts=4, top_k=3)

    indices = router(torch.randn(2, 5, 16))["expert_indices"]

    for token_indices in indices.reshape(-1, 3):
        assert len(torch.unique(token_indices)) == 3


def test_routing_weights_sum_to_one():
    router = MoERouter(d_model=16, num_experts=4, top_k=2)

    weights = router(torch.randn(2, 5, 16))["routing_weights"]

    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(2, 5),
        atol=1e-6,
    )


def test_router_probabilities_sum_to_one():
    router = MoERouter(d_model=16, num_experts=4, top_k=2)

    probabilities = router(
        torch.randn(2, 5, 16)
    )["router_probabilities"]

    assert torch.allclose(
        probabilities.sum(dim=-1),
        torch.ones(2, 5),
        atol=1e-6,
    )


def test_router_probabilities_are_valid():
    router = MoERouter(d_model=16, num_experts=4, top_k=2)

    probabilities = router(
        torch.randn(2, 5, 16)
    )["router_probabilities"]

    assert torch.all(probabilities >= 0)
    assert torch.all(probabilities <= 1)


def test_router_propagates_gradients():
    router = MoERouter(d_model=16, num_experts=4, top_k=2)

    inputs = torch.randn(2, 5, 16, requires_grad=True)
    outputs = router(inputs)

    loss = outputs["routing_weights"].sum()
    loss.backward()

    assert router.gate.weight.grad is not None
    assert torch.isfinite(router.gate.weight.grad).all()


@pytest.mark.parametrize(
    "key,value",
    [
        ("d_model", 0),
        ("d_model", -1),
        ("d_model", True),
        ("num_experts", 0),
        ("num_experts", -1),
        ("num_experts", True),
    ],
)
def test_router_rejects_invalid_dimensions(key, value):
    config = {
        "d_model": 16,
        "num_experts": 4,
    }
    config[key] = value

    with pytest.raises(ValueError):
        MoERouter(**config)


@pytest.mark.parametrize("top_k", [0, -1, 5, True, 1.5])
def test_router_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        MoERouter(
            d_model=16,
            num_experts=4,
            top_k=top_k,
        )


def test_router_rejects_wrong_input_dimension():
    router = MoERouter(d_model=16, num_experts=4)

    with pytest.raises(ValueError, match="Expected final dimension"):
        router(torch.randn(2, 5, 32))


def test_router_rejects_invalid_input_rank():
    router = MoERouter(d_model=16, num_experts=4)

    with pytest.raises(ValueError, match="hidden_states"):
        router(torch.randn(16))


def test_router_rejects_integer_inputs():
    router = MoERouter(d_model=16, num_experts=4)

    with pytest.raises(TypeError, match="floating-point"):
        router(torch.ones(2, 5, 16, dtype=torch.long))


def test_router_rejects_non_tensor_inputs():
    router = MoERouter(d_model=16, num_experts=4)

    with pytest.raises(TypeError, match="PyTorch tensor"):
        router([[1.0] * 16])

def test_top_one_routing_weight_provides_gradient():
    router = MoERouter(d_model=16, num_experts=4, top_k=1)

    inputs = torch.randn(2, 5, 16)
    outputs = router(inputs)

    loss = outputs["routing_weights"].sum()
    loss.backward()

    assert router.gate.weight.grad is not None
    assert torch.count_nonzero(router.gate.weight.grad) > 0


def test_top_two_routing_weights_provide_nonzero_gradient():
    router = MoERouter(d_model=16, num_experts=4, top_k=2)

    inputs = torch.randn(2, 5, 16)
    outputs = router(inputs)

    loss = (outputs["routing_weights"] * torch.tensor(
        [0.3, 0.8]
    )).sum()

    loss.backward()

    assert router.gate.weight.grad is not None
    assert torch.count_nonzero(router.gate.weight.grad) > 0
