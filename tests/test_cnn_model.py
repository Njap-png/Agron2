import pytest
import torch

from core.architectures.cnn.model import AgronCNN
from core.interfaces import SequenceEncoderInterface


def test_model_implements_sequence_encoder_interface():
    model = AgronCNN(100, 32)
    assert isinstance(model, SequenceEncoderInterface)


def test_output_shape():
    model = AgronCNN(100, 32)
    output = model(torch.randint(0, 100, (2, 16)))
    assert output.shape == (2, 16, 32)


def test_output_dimension():
    model = AgronCNN(100, 48)
    assert model.output_dimension == 48


def test_encode_and_forward_match():
    model = AgronCNN(100, 32, dropout=0.0)
    model.eval()

    tokens = torch.randint(0, 100, (2, 12))

    assert torch.allclose(
        model.encode(tokens),
        model(tokens),
    )


def test_different_sequence_lengths():
    model = AgronCNN(100, 32)

    for length in (1, 5, 16, 32):
        output = model(torch.randint(0, 100, (2, length)))
        assert output.shape == (2, length, 32)


def test_causality():
    torch.manual_seed(42)

    model = AgronCNN(100, 32, dropout=0.0)
    model.eval()

    original = torch.randint(0, 100, (1, 12))
    modified = original.clone()
    modified[:, 8:] = torch.randint(0, 100, (1, 4))

    original_output = model(original)
    modified_output = model(modified)

    assert torch.allclose(
        original_output[:, :8],
        modified_output[:, :8],
        atol=1e-6,
    )


def test_gradient_flow():
    model = AgronCNN(100, 32)

    tokens = torch.randint(0, 100, (2, 12))
    output = model(tokens)

    output.mean().backward()

    assert model.token_embedding.embedding.weight.grad is not None

    for layer in model.layers:
        assert layer.convolution.weight.grad is not None


def test_invalid_input_rank():
    model = AgronCNN(100, 32)

    with pytest.raises(ValueError):
        model(torch.randint(0, 100, (10,)))


def test_empty_sequence():
    model = AgronCNN(100, 32)

    with pytest.raises(ValueError):
        model(torch.empty((2, 0), dtype=torch.long))


def test_invalid_token_dtype():
    model = AgronCNN(100, 32)

    with pytest.raises(TypeError):
        model(torch.randn(2, 10))


def test_out_of_range_tokens():
    model = AgronCNN(100, 32)

    with pytest.raises(ValueError):
        model(torch.tensor([[1, 100]]))


@pytest.mark.parametrize("n_layers", [0, -1, True])
def test_invalid_layer_count(n_layers):
    with pytest.raises(ValueError):
        AgronCNN(100, 32, n_layers=n_layers)


@pytest.mark.parametrize("kernel_size", [0, -1, True])
def test_invalid_kernel_size(kernel_size):
    with pytest.raises(ValueError):
        AgronCNN(100, 32, kernel_size=kernel_size)


@pytest.mark.parametrize("dilation_base", [0, -1, True])
def test_invalid_dilation_base(dilation_base):
    with pytest.raises(ValueError):
        AgronCNN(100, 32, dilation_base=dilation_base)


def test_invalid_activation():
    with pytest.raises(ValueError):
        AgronCNN(100, 32, activation="invalid")


def test_padding_index():
    model = AgronCNN(100, 32, padding_idx=0)
    assert torch.all(model.token_embedding.embedding.weight[0] == 0)
