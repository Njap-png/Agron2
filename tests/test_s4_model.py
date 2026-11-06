import pytest
import torch

from core.architectures.s4.model import AgronS4
from core.interfaces import SequenceEncoderInterface


@pytest.fixture
def model():
    return AgronS4(
        vocab_size=128,
        d_model=32,
        n_layers=2,
        state_dimension=8,
        expansion_factor=2,
        dropout=0.0,
    )


def test_model_implements_sequence_encoder_interface(model):
    assert isinstance(model, SequenceEncoderInterface)


def test_model_configuration(model):
    assert model.vocab_size == 128
    assert model.d_model == 32
    assert model.n_layers == 2
    assert model.output_dimension == 32
    assert len(model.layers) == 2


def test_encode_output_shape(model):
    token_ids = torch.randint(0, 128, (2, 12))

    output = model.encode(token_ids)

    assert output.shape == (2, 12, 32)


def test_forward_matches_encode(model):
    token_ids = torch.randint(0, 128, (2, 12))

    encoded = model.encode(token_ids)
    forwarded = model(token_ids)

    torch.testing.assert_close(encoded, forwarded)


def test_output_contains_finite_values(model):
    token_ids = torch.randint(0, 128, (2, 12))

    output = model(token_ids)

    assert torch.isfinite(output).all()


def test_model_is_causal(model):
    model.eval()

    token_ids = torch.randint(0, 128, (1, 12))
    modified = token_ids.clone()

    modified[:, 8:] = torch.randint(0, 128, (1, 4))

    original_output = model(token_ids)
    modified_output = model(modified)

    torch.testing.assert_close(
        original_output[:, :8, :],
        modified_output[:, :8, :],
        rtol=1e-5,
        atol=1e-6,
    )


def test_all_parameters_receive_finite_gradients(model):
    token_ids = torch.randint(0, 128, (2, 8))

    output = model(token_ids)
    output.square().mean().backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_token_embedding_receives_gradients(model):
    token_ids = torch.randint(0, 128, (2, 8))

    output = model(token_ids)
    output.square().mean().backward()

    gradient = model.token_embedding.weight.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient) > 0


def test_padding_index_is_supported():
    model = AgronS4(
        vocab_size=128,
        d_model=32,
        n_layers=1,
        state_dimension=8,
        padding_idx=0,
    )

    assert model.token_embedding.padding_idx == 0


@pytest.mark.parametrize(
    "vocab_size, d_model, n_layers",
    [
        (0, 32, 2),
        (-1, 32, 2),
        (128, 0, 2),
        (128, -1, 2),
        (128, 32, 0),
        (128, 32, -1),
    ],
)
def test_invalid_model_dimensions_are_rejected(
    vocab_size, d_model, n_layers
):
    with pytest.raises(ValueError):
        AgronS4(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
        )


@pytest.mark.parametrize("padding_idx", [-1, 128, 256])
def test_invalid_padding_index_is_rejected(padding_idx):
    with pytest.raises(ValueError, match="padding_idx"):
        AgronS4(
            vocab_size=128,
            d_model=32,
            n_layers=1,
            padding_idx=padding_idx,
        )


@pytest.mark.parametrize(
    "shape",
    [
        (8,),
        (2, 8, 4),
    ],
)
def test_invalid_token_rank_is_rejected(model, shape):
    token_ids = torch.randint(0, 128, shape)

    with pytest.raises(ValueError, match="shape"):
        model.encode(token_ids)


def test_empty_sequence_is_rejected(model):
    token_ids = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(ValueError, match="empty"):
        model.encode(token_ids)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.bool],
)
def test_invalid_token_dtype_is_rejected(model, dtype):
    token_ids = torch.ones((2, 8), dtype=dtype)

    with pytest.raises(TypeError, match="int32 or int64"):
        model.encode(token_ids)


@pytest.mark.parametrize(
    "invalid_token",
    [-1, 128],
)
def test_out_of_vocabulary_tokens_are_rejected(
    model, invalid_token
):
    token_ids = torch.zeros((2, 8), dtype=torch.long)
    token_ids[0, 0] = invalid_token

    with pytest.raises(ValueError, match="outside the vocabulary"):
        model.encode(token_ids)
