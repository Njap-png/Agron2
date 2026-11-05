import pytest
import torch

from core.architectures.mamba.model import AgronMamba


def create_model(n_layers=2):
    return AgronMamba(
        vocab_size=100,
        d_model=16,
        n_layers=n_layers,
        state_dimension=4,
        expansion_factor=2,
        convolution_kernel=4,
        dt_rank=2,
        dropout=0.0,
    )


def test_model_output_shape():
    model = create_model()
    tokens = torch.randint(0, 100, (2, 8))

    output = model(tokens)

    assert output.shape == (2, 8, 16)
    assert torch.isfinite(output).all()


def test_model_output_dimension():
    model = create_model()

    assert model.output_dimension == 16


def test_model_forward_matches_encode():
    model = create_model()
    model.eval()
    tokens = torch.randint(0, 100, (2, 8))

    with torch.no_grad():
        forward_output = model(tokens)
        encoded_output = model.encode(tokens)

    torch.testing.assert_close(forward_output, encoded_output)


def test_model_supports_multiple_layers():
    model = create_model(n_layers=4)
    tokens = torch.randint(0, 100, (2, 8))

    assert len(model.layers) == 4
    assert model(tokens).shape == (2, 8, 16)


def test_model_supports_single_token_sequence():
    model = create_model()
    tokens = torch.randint(0, 100, (2, 1))

    output = model(tokens)

    assert output.shape == (2, 1, 16)


def test_model_propagates_gradients():
    model = create_model()
    tokens = torch.randint(0, 100, (2, 6))

    output = model(tokens)
    loss = output.square().mean()
    loss.backward()

    assert model.token_embedding.embedding.weight.grad is not None

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_model_supports_padding_idx():
    model = AgronMamba(
        vocab_size=100,
        d_model=16,
        n_layers=1,
        state_dimension=4,
        padding_idx=0,
    )

    assert model.token_embedding.embedding.padding_idx == 0


def test_model_rejects_invalid_vocab_size():
    with pytest.raises(ValueError, match="vocab_size must be positive"):
        AgronMamba(vocab_size=0, d_model=16)


def test_model_rejects_invalid_model_dimension():
    with pytest.raises(ValueError, match="d_model must be positive"):
        AgronMamba(vocab_size=100, d_model=0)


def test_model_rejects_invalid_layer_count():
    with pytest.raises(ValueError, match="n_layers must be positive"):
        AgronMamba(vocab_size=100, d_model=16, n_layers=0)


def test_model_rejects_wrong_token_rank():
    model = create_model()

    with pytest.raises(ValueError, match="token_ids must have shape"):
        model(torch.tensor([1, 2, 3]))


def test_model_rejects_empty_sequence():
    model = create_model()

    with pytest.raises(ValueError, match="Input sequence cannot be empty"):
        model(torch.empty(2, 0, dtype=torch.long))


def test_model_rejects_floating_point_token_ids():
    model = create_model()

    with pytest.raises(TypeError, match="int32 or int64"):
        model(torch.tensor([[1.0, 2.0]]))


def test_model_rejects_negative_token_ids():
    model = create_model()

    with pytest.raises(ValueError, match="outside the vocabulary"):
        model(torch.tensor([[-1, 2]]))


def test_model_rejects_out_of_range_token_ids():
    model = create_model()

    with pytest.raises(ValueError, match="outside the vocabulary"):
        model(torch.tensor([[1, 100]]))
