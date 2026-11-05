import pytest
import torch

from core.architectures.rwkv.model import AgronRWKV


def create_model(**kwargs):
    defaults = {
        "vocab_size": 128,
        "context_length": 32,
        "d_model": 32,
        "n_layers": 2,
        "dropout": 0.0,
    }
    defaults.update(kwargs)
    return AgronRWKV(**defaults)


def test_model_initializes():
    model = create_model()
    assert isinstance(model, AgronRWKV)


def test_output_shape():
    model = create_model()
    tokens = torch.randint(0, 128, (2, 12))
    output = model(tokens)
    assert output.shape == (2, 12, 128)


def test_encode_shape():
    model = create_model()
    tokens = torch.randint(0, 128, (2, 12))
    hidden = model.encode(tokens)
    assert hidden.shape == (2, 12, 32)


def test_output_dimension():
    model = create_model(d_model=48)
    assert model.output_dimension == 48


def test_return_hidden_states():
    model = create_model()
    tokens = torch.randint(0, 128, (2, 10))
    logits, hidden = model(tokens, return_hidden_states=True)
    assert logits.shape == (2, 10, 128)
    assert hidden.shape == (2, 10, 32)


def test_variable_sequence_lengths():
    model = create_model()
    for length in (1, 5, 16, 32):
        tokens = torch.randint(0, 128, (2, length))
        assert model(tokens).shape == (2, length, 128)


def test_causal_behavior():
    torch.manual_seed(42)
    model = create_model()
    model.eval()

    first = torch.tensor([[1, 2, 3, 4, 5]])
    second = torch.tensor([[1, 2, 3, 99, 100]])

    with torch.no_grad():
        output_first = model(first)
        output_second = model(second)

    assert torch.allclose(
        output_first[:, :3],
        output_second[:, :3],
        atol=1e-6,
        rtol=1e-5,
    )


def test_gradient_flow():
    model = create_model()
    tokens = torch.randint(0, 128, (2, 8))

    logits = model(tokens)
    loss = logits.square().mean()
    loss.backward()

    assert model.token_embeddings.weight.grad is not None
    assert model.blocks[0].time_mixing.time_decay.grad is not None
    assert model.blocks[0].channel_mixing.key.weight.grad is not None


def test_tied_embeddings():
    model = create_model(tie_embeddings=True)
    assert (
        model.output_projection.weight
        is model.token_embeddings.weight
    )


def test_untied_embeddings():
    model = create_model(tie_embeddings=False)
    assert (
        model.output_projection.weight
        is not model.token_embeddings.weight
    )


def test_padding_embedding_is_zero():
    model = create_model(padding_idx=0)
    assert torch.count_nonzero(
        model.token_embeddings.weight[0]
    ).item() == 0


def test_invalid_input_rank():
    model = create_model()
    with pytest.raises(ValueError):
        model(torch.randint(0, 128, (8,)))


def test_empty_batch_rejected():
    model = create_model()
    with pytest.raises(ValueError):
        model(torch.empty((0, 5), dtype=torch.long))


def test_empty_sequence_rejected():
    model = create_model()
    with pytest.raises(ValueError):
        model(torch.empty((2, 0), dtype=torch.long))


def test_context_length_enforced():
    model = create_model(context_length=8)
    tokens = torch.randint(0, 128, (1, 9))
    with pytest.raises(ValueError):
        model(tokens)


def test_invalid_token_dtype():
    model = create_model()
    tokens = torch.rand(2, 5)
    with pytest.raises(TypeError):
        model(tokens)


def test_negative_token_id_rejected():
    model = create_model()
    tokens = torch.tensor([[1, -1, 3]])
    with pytest.raises(ValueError):
        model(tokens)


def test_token_id_above_vocabulary_rejected():
    model = create_model()
    tokens = torch.tensor([[1, 128, 3]])
    with pytest.raises(ValueError):
        model(tokens)


def test_invalid_constructor_dimensions():
    with pytest.raises(ValueError):
        create_model(d_model=0)

    with pytest.raises(ValueError):
        create_model(n_layers=0)

    with pytest.raises(ValueError):
        create_model(vocab_size=0)


def test_invalid_dropout():
    with pytest.raises(ValueError):
        create_model(dropout=1.0)


def test_invalid_initial_decay():
    with pytest.raises(ValueError):
        create_model(initial_decay=1.0)


def test_invalid_padding_index():
    with pytest.raises(ValueError):
        create_model(padding_idx=128)


def test_parameter_count():
    model = create_model()
    expected = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    assert model.count_parameters() == expected
