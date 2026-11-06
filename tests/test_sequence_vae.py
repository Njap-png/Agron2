import pytest
import torch

from core.learning.sequence_vae import SequenceVAE


@pytest.fixture(params=["layernorm", "rmsnorm"])
def model(request):
    torch.manual_seed(42)

    return SequenceVAE(
        input_dim=16,
        latent_dim=8,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_sequence_length=32,
        dropout=0.0,
        normalization=request.param,
    )


def make_input(batch=3, sequence=12, features=16):
    return torch.randn(batch, sequence, features)


def test_forward_shapes_and_finite_values(model):
    x = make_input()

    model.train()
    reconstruction, mu, logvar = model(x)

    assert reconstruction.shape == x.shape
    assert mu.shape == (3, 8)
    assert logvar.shape == (3, 8)

    assert torch.isfinite(reconstruction).all()
    assert torch.isfinite(mu).all()
    assert torch.isfinite(logvar).all()


def test_evaluation_is_deterministic(model):
    x = make_input()

    model.eval()

    first = model(x)
    second = model(x)

    for first_value, second_value in zip(first, second):
        assert torch.allclose(first_value, second_value)


def test_training_uses_stochastic_sampling(model):
    x = make_input()

    model.train()

    first = model(x)
    second = model(x)

    assert not torch.allclose(first[0], second[0])


def test_evaluation_uses_latent_mean(model):
    mu = torch.randn(3, 8)
    logvar = torch.randn(3, 8)

    result = model.reparameterize(mu, logvar, sample=False)

    assert result is mu


def test_reparameterization_is_stochastic(model):
    mu = torch.zeros(3, 8)
    logvar = torch.zeros(3, 8)

    first = model.reparameterize(mu, logvar)
    second = model.reparameterize(mu, logvar)

    assert first.shape == mu.shape
    assert not torch.equal(first, second)


def test_reparameterization_gradient_flow(model):
    mu = torch.randn(3, 8, requires_grad=True)
    logvar = torch.zeros(3, 8, requires_grad=True)

    latent = model.reparameterize(mu, logvar)
    latent.sum().backward()

    assert mu.grad is not None
    assert logvar.grad is not None
    assert torch.isfinite(mu.grad).all()
    assert torch.isfinite(logvar.grad).all()


def test_loss_function_returns_all_components(model):
    x = make_input()

    model.train()
    reconstruction, mu, logvar = model(x)

    losses = model.loss_function(
        x,
        reconstruction,
        mu,
        logvar,
    )

    assert set(losses) == {
        "loss",
        "reconstruction_loss",
        "kl_divergence",
    }

    for value in losses.values():
        assert value.ndim == 0
        assert torch.isfinite(value)


def test_kl_divergence_zero_at_standard_normal(model):
    x = make_input()
    reconstruction = torch.zeros_like(x)
    mu = torch.zeros(3, 8)
    logvar = torch.zeros(3, 8)

    losses = model.loss_function(
        x,
        reconstruction,
        mu,
        logvar,
    )

    assert torch.allclose(
        losses["kl_divergence"],
        torch.tensor(0.0),
        atol=1e-7,
    )


def test_beta_controls_kl_contribution(model):
    x = make_input()
    reconstruction = torch.zeros_like(x)
    mu = torch.ones(3, 8)
    logvar = torch.zeros(3, 8)

    ordinary = model.loss_function(
        x, reconstruction, mu, logvar, beta=1.0
    )
    weighted = model.loss_function(
        x, reconstruction, mu, logvar, beta=2.0
    )

    assert torch.allclose(
        weighted["loss"] - ordinary["loss"],
        ordinary["kl_divergence"],
    )


def test_masked_loss_ignores_padding(model):
    x = make_input(batch=2, sequence=10)

    mask = torch.tensor([
        [True] * 10,
        [True] * 6 + [False] * 4,
    ])

    reconstruction = torch.zeros_like(x)
    altered = reconstruction.clone()
    altered[~mask] = 1000.0

    mu = torch.zeros(2, 8)
    logvar = torch.zeros(2, 8)

    first = model.loss_function(
        x, reconstruction, mu, logvar, mask
    )
    second = model.loss_function(
        x, altered, mu, logvar, mask
    )

    assert torch.allclose(
        first["reconstruction_loss"],
        second["reconstruction_loss"],
    )


def test_padding_values_do_not_change_valid_reconstruction(model):
    x = make_input(batch=2, sequence=10)

    mask = torch.tensor([
        [True] * 10,
        [True] * 6 + [False] * 4,
    ])

    altered = x.clone()
    altered[~mask] = 1000.0

    model.eval()

    first = model(x, mask)[0]
    second = model(altered, mask)[0]

    assert torch.allclose(
        first[mask],
        second[mask],
        atol=1e-5,
        rtol=1e-5,
    )

    assert torch.count_nonzero(first[~mask]) == 0
    assert torch.count_nonzero(second[~mask]) == 0


def test_variable_sequence_lengths(model):
    model.eval()

    for length in [1, 5, 12, 20, 32]:
        x = make_input(batch=2, sequence=length)
        reconstruction, mu, logvar = model(x)

        assert reconstruction.shape == x.shape
        assert mu.shape == (2, 8)
        assert logvar.shape == (2, 8)


def test_prior_sampling_shape_and_finite_values(model):
    model.eval()

    generated = model.sample(
        num_samples=4,
        sequence_length=12,
    )

    assert generated.shape == (4, 12, 16)
    assert torch.isfinite(generated).all()


def test_prior_sampling_is_stochastic(model):
    model.eval()

    first = model.sample(3, 12)
    second = model.sample(3, 12)

    assert not torch.equal(first, second)


def test_prior_sampling_respects_padding_mask(model):
    mask = torch.tensor([
        [True] * 12,
        [True] * 7 + [False] * 5,
    ])

    generated = model.sample(2, 12, mask)

    assert generated.shape == (2, 12, 16)
    assert torch.count_nonzero(generated[~mask]) == 0


def test_full_model_gradient_flow(model):
    x = make_input()

    model.train()
    reconstruction, mu, logvar = model(x)

    losses = model.loss_function(
        x,
        reconstruction,
        mu,
        logvar,
    )

    losses["loss"].backward()

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name


def test_logvar_is_clamped(model):
    x = make_input()

    model.eval()
    _, _, logvar = model(x)

    assert logvar.min() >= -20.0
    assert logvar.max() <= 20.0


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True])
def test_invalid_sample_count(model, invalid):
    with pytest.raises(ValueError):
        model.sample(invalid, 12)


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, 33])
def test_invalid_sample_sequence_length(model, invalid):
    with pytest.raises(ValueError):
        model.sample(2, invalid)


def test_invalid_mu_shape(model):
    with pytest.raises(ValueError):
        model.reparameterize(
            torch.randn(3, 7),
            torch.randn(3, 8),
        )


def test_invalid_reparameterization_type(model):
    with pytest.raises(TypeError):
        model.reparameterize(
            torch.randn(3, 8),
            torch.randn(3, 8),
            sample=1,
        )


def test_invalid_beta(model):
    x = make_input()
    reconstruction, mu, logvar = model(x)

    for beta in [-1, float("inf"), float("nan"), True]:
        with pytest.raises(ValueError):
            model.loss_function(
                x, reconstruction, mu, logvar, beta=beta
            )


def test_invalid_padding_mask(model):
    x = make_input()
    mask = torch.ones(3, 12, dtype=torch.float32)

    with pytest.raises(TypeError):
        model(x, mask)


def test_all_padding_mask_is_rejected(model):
    x = make_input()
    mask = torch.zeros(3, 12, dtype=torch.bool)

    with pytest.raises(ValueError):
        model(x, mask)


def test_non_finite_input_is_rejected(model):
    x = make_input()
    x[0, 0, 0] = float("nan")

    with pytest.raises(ValueError):
        model(x)


def test_invalid_target_shape_in_loss(model):
    x = make_input()
    reconstruction, mu, logvar = model(x)

    with pytest.raises(ValueError):
        model.loss_function(
            x[:, :-1],
            reconstruction,
            mu,
            logvar,
        )


def test_invalid_latent_statistics_shape(model):
    x = make_input()
    reconstruction, mu, logvar = model(x)

    with pytest.raises(ValueError):
        model.loss_function(
            x,
            reconstruction,
            mu[:, :-1],
            logvar,
        )


def test_loss_rejects_individual_all_padding_sequence(model):
    x = make_input(batch=2, sequence=10)
    reconstruction = torch.zeros_like(x)
    mu = torch.zeros(2, 8)
    logvar = torch.zeros(2, 8)

    mask = torch.tensor([
        [True] * 10,
        [False] * 10,
    ])

    with pytest.raises(ValueError, match="Every sequence"):
        model.loss_function(
            x, reconstruction, mu, logvar, mask
        )


def test_loss_rejects_sequence_exceeding_maximum_length(model):
    x = make_input(batch=2, sequence=33)
    reconstruction = torch.zeros_like(x)
    mu = torch.zeros(2, 8)
    logvar = torch.zeros(2, 8)

    with pytest.raises(ValueError, match="max_sequence_length"):
        model.loss_function(
            x, reconstruction, mu, logvar
        )
