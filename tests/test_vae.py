import pytest
import torch

from core.learning.vae import VariationalAutoencoder


@pytest.fixture
def model():
    return VariationalAutoencoder(
        input_dim=20,
        latent_dim=5,
        hidden_dim=16,
    )


@pytest.fixture
def sample_data():
    return torch.randn(8, 20)


def test_model_construction(model):
    assert model.input_dim == 20
    assert model.latent_dim == 5
    assert model.hidden_dim == 16


def test_encoder_output_shapes(model, sample_data):
    mean, log_variance = model.encode(sample_data)

    assert mean.shape == (8, 5)
    assert log_variance.shape == (8, 5)


def test_reparameterization_output_shape(model):
    mean = torch.zeros(8, 5)
    log_variance = torch.zeros(8, 5)

    latent = model.reparameterize(mean, log_variance)

    assert latent.shape == (8, 5)


def test_reparameterization_uses_random_sampling(model):
    mean = torch.zeros(8, 5)
    log_variance = torch.zeros(8, 5)

    first = model.reparameterize(mean, log_variance)
    second = model.reparameterize(mean, log_variance)

    assert not torch.equal(first, second)


def test_decoder_output_shape(model):
    latent = torch.randn(8, 5)

    reconstruction = model.decode(latent)

    assert reconstruction.shape == (8, 20)


def test_forward_output_shapes(model, sample_data):
    reconstruction, mean, log_variance = model(sample_data)

    assert reconstruction.shape == sample_data.shape
    assert mean.shape == (8, 5)
    assert log_variance.shape == (8, 5)


def test_loss_function_returns_three_losses(model, sample_data):
    reconstruction, mean, log_variance = model(sample_data)

    total, reconstruction_loss, kl_divergence = model.loss_function(
        reconstruction,
        sample_data,
        mean,
        log_variance,
    )

    assert total.ndim == 0
    assert reconstruction_loss.ndim == 0
    assert kl_divergence.ndim == 0
    assert torch.isfinite(total)


def test_loss_components_are_non_negative(model, sample_data):
    reconstruction, mean, log_variance = model(sample_data)

    total, reconstruction_loss, kl_divergence = model.loss_function(
        reconstruction,
        sample_data,
        mean,
        log_variance,
    )

    assert reconstruction_loss.item() >= 0
    assert kl_divergence.item() >= -1e-6
    assert total.item() >= -1e-6


def test_kl_divergence_is_zero_for_standard_normal():
    model = VariationalAutoencoder(10, 3)

    reconstruction = torch.zeros(4, 10)
    target = torch.zeros(4, 10)
    mean = torch.zeros(4, 3)
    log_variance = torch.zeros(4, 3)

    _, _, kl_divergence = model.loss_function(
        reconstruction,
        target,
        mean,
        log_variance,
    )

    assert kl_divergence.item() == pytest.approx(0.0)


def test_gradients_flow_through_model(model, sample_data):
    reconstruction, mean, log_variance = model(sample_data)

    loss, _, _ = model.loss_function(
        reconstruction,
        sample_data,
        mean,
        log_variance,
    )

    loss.backward()

    assert model.mean_layer.weight.grad is not None
    assert model.log_variance_layer.weight.grad is not None
    assert model.decoder[0].weight.grad is not None


def test_optimizer_updates_parameters(model, sample_data):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    original = model.mean_layer.weight.detach().clone()

    optimizer.zero_grad()

    reconstruction, mean, log_variance = model(sample_data)

    loss, _, _ = model.loss_function(
        reconstruction,
        sample_data,
        mean,
        log_variance,
    )

    loss.backward()
    optimizer.step()

    assert not torch.equal(original, model.mean_layer.weight)


def test_sample_generates_correct_shape(model):
    generated = model.sample(12)

    assert generated.shape == (12, 20)
    assert torch.isfinite(generated).all()


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        VariationalAutoencoder(20, 20)

    with pytest.raises(ValueError):
        VariationalAutoencoder(20, 5, 0)

    with pytest.raises(TypeError):
        VariationalAutoencoder(20.5, 5)


def test_encode_rejects_wrong_input_shape(model):
    with pytest.raises(ValueError):
        model.encode(torch.randn(8, 10))


def test_encode_rejects_integer_input(model):
    with pytest.raises(TypeError):
        model.encode(torch.ones(8, 20, dtype=torch.int64))


def test_encode_rejects_non_finite_input(model):
    data = torch.randn(8, 20)
    data[0, 0] = float("nan")

    with pytest.raises(ValueError):
        model.encode(data)


def test_decode_rejects_wrong_latent_shape(model):
    with pytest.raises(ValueError):
        model.decode(torch.randn(8, 10))


def test_reparameterization_rejects_mismatched_shapes(model):
    with pytest.raises(ValueError):
        model.reparameterize(
            torch.zeros(8, 5),
            torch.zeros(8, 4),
        )


def test_sample_rejects_invalid_count(model):
    with pytest.raises(ValueError):
        model.sample(0)

    with pytest.raises(TypeError):
        model.sample(2.5)
