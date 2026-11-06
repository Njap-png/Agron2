import pytest
import torch

from core.architectures.hyena.model import AgronHyena
from core.interfaces import SequenceEncoderInterface


@pytest.fixture
def model():
    return AgronHyena(
        vocab_size=128,
        d_model=16,
        max_length=32,
        n_layers=2,
        d_ff=32,
        filter_hidden_dimension=8,
        filter_layers=2,
        dropout=0.0,
    )


def test_model_implements_sequence_encoder_interface(model):
    assert isinstance(model, SequenceEncoderInterface)


def test_output_dimension(model):
    assert model.output_dimension == 16


def test_encode_output_shape(model):
    token_ids = torch.randint(0, 128, (2, 12))

    output = model.encode(token_ids)

    assert output.shape == (2, 12, 16)
    assert torch.isfinite(output).all()


def test_forward_matches_encode(model):
    model.eval()
    token_ids = torch.randint(0, 128, (2, 10))

    with torch.no_grad():
        encoded = model.encode(token_ids)
        forwarded = model(token_ids)

    assert torch.allclose(encoded, forwarded)


@pytest.mark.parametrize("length", [1, 5, 16, 32])
def test_model_supports_variable_sequence_lengths(model, length):
    token_ids = torch.randint(0, 128, (2, length))

    output = model(token_ids)

    assert output.shape == (2, length, 16)


def test_model_supports_int32_token_ids(model):
    token_ids = torch.randint(0, 128, (2, 8), dtype=torch.int32)

    output = model(token_ids)

    assert output.shape == (2, 8, 16)


def test_model_rejects_wrong_input_rank(model):
    with pytest.raises(ValueError, match="shape"):
        model(torch.randint(0, 128, (2, 3, 4)))


def test_model_rejects_empty_batch(model):
    with pytest.raises(ValueError, match="Batch size"):
        model(torch.empty((0, 8), dtype=torch.long))


def test_model_rejects_empty_sequence(model):
    with pytest.raises(ValueError, match="Sequence length"):
        model(torch.empty((2, 0), dtype=torch.long))


def test_model_rejects_sequence_longer_than_maximum(model):
    with pytest.raises(ValueError, match="Sequence length"):
        model(torch.randint(0, 128, (2, 33)))


def test_model_rejects_floating_point_token_ids(model):
    with pytest.raises(TypeError, match="dtype"):
        model(torch.rand(2, 8))


@pytest.mark.parametrize(
    "invalid_token",
    [-1, 128],
)
def test_model_rejects_out_of_vocabulary_tokens(model, invalid_token):
    token_ids = torch.randint(0, 128, (2, 8))
    token_ids[0, 0] = invalid_token

    with pytest.raises(ValueError, match="vocabulary"):
        model(token_ids)


def test_model_supports_gradient_flow(model):
    token_ids = torch.randint(0, 128, (2, 12))

    output = model(token_ids)
    loss = output.square().mean()
    loss.backward()

    assert model.token_embeddings.weight.grad is not None

    parameters_with_gradients = [
        parameter
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert parameters_with_gradients
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in parameters_with_gradients
    )


def test_model_supports_batch_size_one(model):
    token_ids = torch.randint(0, 128, (1, 7))

    output = model(token_ids)

    assert output.shape == (1, 7, 16)


