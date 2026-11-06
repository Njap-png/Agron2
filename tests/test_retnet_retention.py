import pytest
import torch

from core.architectures.retnet.retention import MultiScaleRetention


def test_retention_output_shape():
    model = MultiScaleRetention(
        d_model=32,
        n_heads=4,
        dropout=0.0,
    )

    x = torch.randn(2, 8, 32)
    output = model(x)

    assert output.shape == (2, 8, 32)


def test_retention_output_is_finite():
    model = MultiScaleRetention(
        d_model=32,
        n_heads=4,
        dropout=0.0,
    )

    output = model(torch.randn(2, 8, 32))

    assert torch.isfinite(output).all()


def test_retention_heads_have_different_decay_rates():
    model = MultiScaleRetention(
        d_model=32,
        n_heads=4,
    )

    assert model.decay_rates.shape == (4,)
    assert torch.all(model.decay_rates[1:] > model.decay_rates[:-1])


def test_retention_is_causal():
    torch.manual_seed(42)

    model = MultiScaleRetention(
        d_model=32,
        n_heads=4,
        dropout=0.0,
    )
    model.eval()

    original = torch.randn(1, 8, 32)
    modified = original.clone()

    # Change only future tokens.
    modified[:, 5:, :] += 100.0

    original_output = model(original)
    modified_output = model(modified)

    # Outputs before the changed future tokens must remain identical.
    assert torch.allclose(
        original_output[:, :5, :],
        modified_output[:, :5, :],
        atol=1e-6,
    )


def test_retention_supports_gradient_flow():
    model = MultiScaleRetention(
        d_model=32,
        n_heads=4,
        dropout=0.0,
    )

    x = torch.randn(2, 8, 32, requires_grad=True)

    output = model(x)
    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_retention_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        MultiScaleRetention(d_model=30, n_heads=4)


def test_retention_rejects_wrong_input_dimension():
    model = MultiScaleRetention(d_model=32, n_heads=4)

    with pytest.raises(ValueError, match="Expected 32 features"):
        model(torch.randn(2, 8, 16))


def test_retention_rejects_empty_sequence():
    model = MultiScaleRetention(d_model=32, n_heads=4)

    with pytest.raises(ValueError, match="cannot be empty"):
        model(torch.randn(2, 0, 32))


def test_retention_rejects_wrong_input_rank():
    model = MultiScaleRetention(d_model=32, n_heads=4)

    with pytest.raises(ValueError, match="shape"):
        model(torch.randn(2, 32))
