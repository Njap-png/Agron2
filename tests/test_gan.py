import pytest
import torch

from core.learning.gan import (
    Generator,
    Discriminator,
    GenerativeAdversarialNetwork,
)


def test_generator_construction():
    model = Generator(noise_dim=16, output_dim=8, hidden_dim=32)

    assert model.noise_dim == 16
    assert model.output_dim == 8
    assert model.hidden_dim == 32


def test_generator_output_shape():
    model = Generator(noise_dim=16, output_dim=8)
    noise = torch.randn(4, 16)

    output = model(noise)

    assert output.shape == (4, 8)


def test_generator_rejects_wrong_noise_shape():
    model = Generator(noise_dim=16, output_dim=8)

    with pytest.raises(ValueError):
        model(torch.randn(4, 10))


def test_generator_rejects_integer_noise():
    model = Generator(noise_dim=16, output_dim=8)

    with pytest.raises(TypeError):
        model(torch.ones(4, 16, dtype=torch.long))


def test_generator_rejects_non_finite_noise():
    model = Generator(noise_dim=16, output_dim=8)
    noise = torch.randn(4, 16)
    noise[0, 0] = float("nan")

    with pytest.raises(ValueError):
        model(noise)


def test_generator_rejects_empty_batch():
    model = Generator(noise_dim=16, output_dim=8)

    with pytest.raises(ValueError):
        model(torch.empty(0, 16))


def test_generator_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        Generator(noise_dim=0, output_dim=8)

    with pytest.raises(ValueError):
        Generator(noise_dim=16, output_dim=-1)

    with pytest.raises(ValueError):
        Generator(noise_dim=True, output_dim=8)


def test_discriminator_construction():
    model = Discriminator(input_dim=8, hidden_dim=32)

    assert model.input_dim == 8
    assert model.hidden_dim == 32


def test_discriminator_output_shape():
    model = Discriminator(input_dim=8)
    data = torch.randn(4, 8)

    output = model(data)

    assert output.shape == (4, 1)


def test_discriminator_returns_logits():
    model = Discriminator(input_dim=8)
    data = torch.randn(4, 8)

    output = model(data)

    assert torch.isfinite(output).all()


def test_discriminator_rejects_wrong_input_shape():
    model = Discriminator(input_dim=8)

    with pytest.raises(ValueError):
        model(torch.randn(4, 12))


def test_discriminator_rejects_integer_input():
    model = Discriminator(input_dim=8)

    with pytest.raises(TypeError):
        model(torch.ones(4, 8, dtype=torch.long))


def test_discriminator_rejects_non_finite_input():
    model = Discriminator(input_dim=8)
    data = torch.randn(4, 8)
    data[0, 0] = float("inf")

    with pytest.raises(ValueError):
        model(data)


def test_discriminator_rejects_empty_batch():
    model = Discriminator(input_dim=8)

    with pytest.raises(ValueError):
        model(torch.empty(0, 8))


def test_discriminator_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        Discriminator(input_dim=0)

    with pytest.raises(ValueError):
        Discriminator(input_dim=8, hidden_dim=-1)


def test_gan_construction():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
        hidden_dim=32,
    )

    assert isinstance(model.generator, Generator)
    assert isinstance(model.discriminator, Discriminator)


def test_gan_generate():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    output = model.generate(torch.randn(5, 16))

    assert output.shape == (5, 8)


def test_gan_discriminate():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    output = model.discriminate(torch.randn(5, 8))

    assert output.shape == (5, 1)


def test_discriminator_loss_is_finite():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    real_logits = torch.randn(5, 1)
    fake_logits = torch.randn(5, 1)

    loss = model.discriminator_loss(real_logits, fake_logits)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_generator_loss_is_finite():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    fake_logits = torch.randn(5, 1)

    loss = model.generator_loss(fake_logits)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_discriminator_loss_rejects_mismatched_shapes():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    with pytest.raises(ValueError):
        model.discriminator_loss(
            torch.randn(5, 1),
            torch.randn(4, 1),
        )


def test_generator_loss_rejects_empty_logits():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    with pytest.raises(ValueError):
        model.generator_loss(torch.empty(0, 1))


def test_discriminator_loss_backpropagates():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    real = torch.randn(5, 8)
    fake = model.generate(torch.randn(5, 16)).detach()

    loss = model.discriminator_loss(
        model.discriminate(real),
        model.discriminate(fake),
    )

    loss.backward()

    assert any(
        parameter.grad is not None
        for parameter in model.discriminator.parameters()
    )


def test_generator_loss_backpropagates():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    fake = model.generate(torch.randn(5, 16))
    loss = model.generator_loss(model.discriminate(fake))

    loss.backward()

    assert any(
        parameter.grad is not None
        for parameter in model.generator.parameters()
    )


def test_generator_and_discriminator_parameters_are_independent():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    generator_parameters = {
        id(parameter) for parameter in model.generator.parameters()
    }
    discriminator_parameters = {
        id(parameter) for parameter in model.discriminator.parameters()
    }

    assert generator_parameters.isdisjoint(discriminator_parameters)


def test_sample_generates_correct_shape():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    samples = model.sample(10)

    assert samples.shape == (10, 8)
    assert torch.isfinite(samples).all()


def test_sample_preserves_training_state():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    model.generator.train()
    model.sample(5)

    assert model.generator.training


def test_sample_rejects_invalid_count():
    model = GenerativeAdversarialNetwork(
        noise_dim=16,
        data_dim=8,
    )

    with pytest.raises(ValueError):
        model.sample(0)

    with pytest.raises(ValueError):
        model.sample(-1)

    with pytest.raises(ValueError):
        model.sample(True)
