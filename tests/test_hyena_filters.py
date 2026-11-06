import pytest
import torch

from core.architectures.hyena.filters import ImplicitFilter


def test_filter_output_shape():
    module = ImplicitFilter(d_model=128, max_length=256)

    result = module(length=64)

    assert result.shape == (64, 128)


def test_filter_supports_variable_lengths():
    module = ImplicitFilter(d_model=32, max_length=128)

    for length in (1, 16, 64, 128):
        result = module(length=length)
        assert result.shape == (length, 32)


def test_filter_positional_features_shape():
    module = ImplicitFilter(
        d_model=32,
        max_length=128,
        filter_hidden_dimension=63,
    )

    features = module.positional_features(length=20)

    assert features.shape == (20, 63)


def test_filter_rejects_invalid_lengths():
    module = ImplicitFilter(d_model=32, max_length=64)

    with pytest.raises(ValueError):
        module(length=0)

    with pytest.raises(ValueError):
        module(length=65)


def test_filter_rejects_non_integer_length():
    module = ImplicitFilter(d_model=32, max_length=64)

    with pytest.raises(TypeError):
        module(length=10.5)


def test_filter_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        ImplicitFilter(d_model=0, max_length=64)

    with pytest.raises(ValueError):
        ImplicitFilter(d_model=32, max_length=0)

    with pytest.raises(ValueError):
        ImplicitFilter(
            d_model=32,
            max_length=64,
            filter_layers=1,
        )


def test_filter_gradients_propagate():
    module = ImplicitFilter(d_model=32, max_length=64)

    result = module(length=16)
    loss = result.square().mean()
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in module.network.parameters()
        if parameter.requires_grad
    ]

    assert gradients
    assert all(gradient is not None for gradient in gradients)
    assert any(torch.count_nonzero(gradient).item() > 0 for gradient in gradients)


def test_filter_outputs_finite_values():
    module = ImplicitFilter(d_model=32, max_length=64)

    result = module(length=32)

    assert torch.isfinite(result).all()
