import pytest
import torch

from core.learning.autoencoder import Autoencoder


def test_output_shape():
    model = Autoencoder(input_dim=20, latent_dim=5)
    x = torch.randn(8, 20)
    assert model(x).shape == (8, 20)


def test_encoder_compresses_input():
    model = Autoencoder(input_dim=20, latent_dim=5)
    x = torch.randn(8, 20)
    assert model.encode(x).shape == (8, 5)


def test_decoder_reconstructs_input_shape():
    model = Autoencoder(input_dim=20, latent_dim=5)
    latent = torch.randn(8, 5)
    assert model.decode(latent).shape == (8, 20)


def test_reconstruction_loss_is_finite():
    model = Autoencoder(input_dim=20, latent_dim=5)
    x = torch.randn(8, 20)
    reconstructed = model(x)
    loss = model.reconstruction_loss(x, reconstructed)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_gradients_flow():
    model = Autoencoder(input_dim=20, latent_dim=5)
    x = torch.randn(8, 20)
    loss = model.reconstruction_loss(x, model(x))
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    assert all(gradient is not None for gradient in gradients)


def test_invalid_dimensions_are_rejected():
    with pytest.raises(ValueError):
        Autoencoder(input_dim=20, latent_dim=20)

    with pytest.raises(ValueError):
        Autoencoder(input_dim=0, latent_dim=2)


def test_invalid_input_shape_is_rejected():
    model = Autoencoder(input_dim=20, latent_dim=5)

    with pytest.raises(ValueError):
        model(torch.randn(8, 10))


def test_invalid_decoder_input_is_rejected():
    model = Autoencoder(input_dim=20, latent_dim=5)

    with pytest.raises(ValueError):
        model.decode(torch.randn(8, 10))


def test_training_step_updates_parameters():
    model = Autoencoder(input_dim=20, latent_dim=5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    x = torch.randn(8, 20)

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    optimizer.zero_grad()
    loss = model.reconstruction_loss(x, model(x))
    loss.backward()
    optimizer.step()

    after = list(model.parameters())

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )
