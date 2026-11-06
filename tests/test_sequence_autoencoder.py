import pytest
import torch

from core.learning.sequence_autoencoder import SequenceAutoencoder


@pytest.fixture(params=["layernorm", "rmsnorm"])
def model(request):
    return SequenceAutoencoder(
        input_dim=16,
        latent_dim=8,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_sequence_length=20,
        dropout=0.0,
        normalization=request.param,
    )


def test_forward_reconstructs_original_shape(model):
    x = torch.randn(3, 12, 16)

    reconstruction = model(x)

    assert reconstruction.shape == x.shape
    assert torch.isfinite(reconstruction).all()


def test_supports_different_sequence_lengths(model):
    for sequence_length in (1, 5, 12, 20):
        x = torch.randn(2, sequence_length, 16)

        reconstruction = model(x)

        assert reconstruction.shape == x.shape
        assert torch.isfinite(reconstruction).all()


def test_encode_returns_global_latent_vector(model):
    x = torch.randn(4, 10, 16)

    latent = model.encode(x)

    assert latent.shape == (4, 8)
    assert torch.isfinite(latent).all()


def test_padding_mask_excludes_padded_positions(model):
    x = torch.randn(3, 12, 16)

    mask = torch.tensor([
        [True] * 12,
        [True] * 9 + [False] * 3,
        [True] * 6 + [False] * 6,
    ])

    reconstruction = model(x, mask)

    assert reconstruction.shape == x.shape
    assert torch.all(reconstruction[~mask] == 0)
    assert torch.isfinite(reconstruction).all()


def test_padding_values_do_not_change_valid_reconstruction(model):
    x = torch.randn(2, 10, 16)
    mask = torch.tensor([
        [True] * 10,
        [True] * 6 + [False] * 4,
    ])

    altered = x.clone()
    altered[~mask] = 1000.0

    model.eval()

    first = model(x, mask)
    second = model(altered, mask)

    assert torch.allclose(
        first[mask],
        second[mask],
        atol=1e-5,
        rtol=1e-5,
    )


def test_reconstruction_loss_supports_padding_mask(model):
    target = torch.randn(2, 8, 16)
    reconstruction = torch.randn(2, 8, 16)

    mask = torch.tensor([
        [True] * 8,
        [True] * 5 + [False] * 3,
    ])

    loss = model.reconstruction_loss(
        target,
        reconstruction,
        mask,
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_backward_produces_finite_gradients(model):
    x = torch.randn(3, 10, 16)

    reconstruction = model(x)
    loss = model.reconstruction_loss(x, reconstruction)
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_rejects_wrong_input_dimensions(model):
    with pytest.raises(ValueError):
        model(torch.randn(2, 10))

    with pytest.raises(ValueError):
        model(torch.randn(2, 10, 12))


def test_rejects_empty_sequences(model):
    with pytest.raises(ValueError):
        model(torch.randn(2, 0, 16))


def test_rejects_sequence_longer_than_limit(model):
    with pytest.raises(ValueError):
        model(torch.randn(2, 21, 16))


def test_rejects_non_finite_input(model):
    x = torch.randn(2, 5, 16)
    x[0, 0, 0] = float("nan")

    with pytest.raises(ValueError):
        model(x)


def test_rejects_invalid_padding_mask_shape(model):
    x = torch.randn(2, 8, 16)
    mask = torch.ones(2, 7, dtype=torch.bool)

    with pytest.raises(ValueError):
        model(x, mask)


def test_rejects_non_boolean_padding_mask(model):
    x = torch.randn(2, 8, 16)
    mask = torch.ones(2, 8)

    with pytest.raises(TypeError):
        model(x, mask)


def test_rejects_sequences_with_no_valid_positions(model):
    x = torch.randn(2, 8, 16)
    mask = torch.tensor([
        [True] * 8,
        [False] * 8,
    ])

    with pytest.raises(ValueError):
        model(x, mask)


def test_rejects_invalid_latent_shape(model):
    with pytest.raises(ValueError):
        model.decode(torch.randn(2, 7), sequence_length=8)


def test_rejects_invalid_sequence_length(model):
    latent = torch.randn(2, 8)

    with pytest.raises(ValueError):
        model.decode(latent, sequence_length=21)

    with pytest.raises(ValueError):
        model.decode(latent, sequence_length=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_dim": 0, "latent_dim": 8},
        {"input_dim": 16, "latent_dim": 0},
        {"input_dim": 16, "latent_dim": 8, "d_model": 0},
        {"input_dim": 16, "latent_dim": 8, "n_heads": 0},
        {"input_dim": 16, "latent_dim": 8, "d_model": 30, "n_heads": 4},
        {"input_dim": 16, "latent_dim": 8, "max_sequence_length": 0},
        {"input_dim": 16, "latent_dim": 8, "dropout": 1.0},
        {"input_dim": 16, "latent_dim": 8, "activation": "invalid"},
        {"input_dim": 16, "latent_dim": 8, "normalization": "invalid"},
    ],
)
def test_rejects_invalid_model_configuration(kwargs):
    with pytest.raises(ValueError):
        SequenceAutoencoder(**kwargs)
