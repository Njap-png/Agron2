import pytest
import torch

from core.learning.representation import RepresentationLearner


def test_output_shape():
    model = RepresentationLearner(
        input_dim=20,
        representation_dim=8,
    )
    output = model(torch.randn(4, 20))
    assert output.shape == (4, 8)


def test_normalized_representations():
    model = RepresentationLearner(
        input_dim=20,
        representation_dim=8,
        normalize=True,
    )
    output = model(torch.randn(4, 20))
    norms = torch.linalg.vector_norm(output, dim=1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-6)


def test_normalization_can_be_disabled():
    model = RepresentationLearner(
        input_dim=20,
        representation_dim=8,
        normalize=False,
    )
    assert model.normalize is False


def test_forward_matches_encode():
    model = RepresentationLearner(input_dim=10, representation_dim=5)
    inputs = torch.randn(3, 10)
    assert torch.allclose(model(inputs), model.encode(inputs))


def test_contrastive_loss_is_finite():
    model = RepresentationLearner(input_dim=10, representation_dim=5)
    first = torch.randn(4, 10)
    second = first + 0.05 * torch.randn(4, 10)

    loss = model.contrastive_loss(first, second)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0


def test_contrastive_loss_supports_backpropagation():
    model = RepresentationLearner(input_dim=10, representation_dim=5)
    first = torch.randn(4, 10)
    second = torch.randn(4, 10)

    loss = model.contrastive_loss(first, second)
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_optimizer_updates_parameters():
    model = RepresentationLearner(input_dim=10, representation_dim=5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    first = torch.randn(4, 10)
    second = torch.randn(4, 10)

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    optimizer.zero_grad()
    loss = model.contrastive_loss(first, second)
    loss.backward()
    optimizer.step()

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, model.parameters())
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_dim": 0},
        {"input_dim": -1},
        {"representation_dim": 0},
        {"hidden_dim": 0},
        {"input_dim": 10, "representation_dim": 20, "hidden_dim": 10},
    ],
)
def test_invalid_dimensions_are_rejected(kwargs):
    defaults = {
        "input_dim": 10,
        "representation_dim": 5,
        "hidden_dim": 10,
    }
    defaults.update(kwargs)

    with pytest.raises((TypeError, ValueError)):
        RepresentationLearner(**defaults)


def test_invalid_input_shape_is_rejected():
    model = RepresentationLearner(input_dim=10, representation_dim=5)

    with pytest.raises(ValueError):
        model(torch.randn(4, 10, 2))


def test_wrong_input_dimension_is_rejected():
    model = RepresentationLearner(input_dim=10, representation_dim=5)

    with pytest.raises(ValueError):
        model(torch.randn(4, 12))


def test_non_finite_input_is_rejected():
    model = RepresentationLearner(input_dim=10, representation_dim=5)
    inputs = torch.randn(4, 10)
    inputs[0, 0] = float("nan")

    with pytest.raises(ValueError):
        model(inputs)


def test_contrastive_loss_requires_at_least_two_pairs():
    model = RepresentationLearner(input_dim=10, representation_dim=5)

    with pytest.raises(ValueError):
        model.contrastive_loss(torch.randn(1, 10), torch.randn(1, 10))


def test_contrastive_loss_rejects_mismatched_batches():
    model = RepresentationLearner(input_dim=10, representation_dim=5)

    with pytest.raises(ValueError):
        model.contrastive_loss(torch.randn(3, 10), torch.randn(4, 10))


def test_invalid_temperature_is_rejected():
    with pytest.raises(ValueError):
        RepresentationLearner(input_dim=10, temperature=0)


def test_invalid_normalize_option_is_rejected():
    with pytest.raises(TypeError):
        RepresentationLearner(input_dim=10, normalize="yes")
