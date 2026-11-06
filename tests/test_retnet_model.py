import pytest
import torch

from core.architectures.retnet.model import AgronRetNet
from core.interfaces import SequenceEncoderInterface


def create_model(**overrides):
    config = {
        "vocab_size": 128,
        "context_length": 32,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 64,
        "dropout": 0.0,
    }
    config.update(overrides)
    return AgronRetNet(**config)


def test_retnet_implements_sequence_encoder_interface():
    model = create_model()

    assert isinstance(model, SequenceEncoderInterface)
    assert model.architecture_name == "retnet"


def test_retnet_forward_output_shape():
    model = create_model()
    token_ids = torch.randint(0, 128, (2, 12))

    output = model(token_ids)

    assert output.shape == (2, 12, 128)


def test_retnet_encode_output_shape():
    model = create_model()
    token_ids = torch.randint(0, 128, (2, 12))

    hidden = model.encode(token_ids)

    assert hidden.shape == (2, 12, 32)
    assert model.output_dimension == 32


def test_retnet_returns_hidden_states_when_requested():
    model = create_model()
    token_ids = torch.randint(0, 128, (2, 12))

    logits, hidden = model(
        token_ids,
        return_hidden_states=True,
    )

    assert logits.shape == (2, 12, 128)
    assert hidden.shape == (2, 12, 32)


def test_retnet_output_is_finite():
    model = create_model()
    token_ids = torch.randint(0, 128, (2, 12))

    assert torch.isfinite(model(token_ids)).all()


def test_retnet_supports_tied_embeddings():
    model = create_model(tie_embeddings=True)

    assert (
        model.output_projection.weight
        is model.embeddings.token_embeddings.weight
    )


def test_retnet_supports_untied_embeddings():
    model = create_model(tie_embeddings=False)

    assert (
        model.output_projection.weight
        is not model.embeddings.token_embeddings.weight
    )


def test_retnet_supports_gradient_flow():
    model = create_model()
    token_ids = torch.randint(0, 128, (2, 12))

    logits = model(token_ids)
    loss = logits.square().mean()
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert gradients
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_retnet_rejects_wrong_input_rank():
    model = create_model()

    with pytest.raises(ValueError, match="shape"):
        model(torch.randint(0, 128, (12,)))


def test_retnet_rejects_empty_sequence():
    model = create_model()

    with pytest.raises(ValueError, match="empty"):
        model(torch.empty((2, 0), dtype=torch.long))


def test_retnet_rejects_excessive_context_length():
    model = create_model()

    with pytest.raises(ValueError, match="context length"):
        model(torch.randint(0, 128, (2, 33)))


def test_retnet_rejects_invalid_vocabulary_ids():
    model = create_model()

    with pytest.raises(ValueError, match="vocabulary range"):
        model(torch.tensor([[0, 1, 128]]))


def test_retnet_counts_trainable_parameters():
    model = create_model()

    expected = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert model.count_parameters() == expected


def test_retnet_rejects_invalid_head_dimensions():
    with pytest.raises(ValueError, match="divisible"):
        create_model(d_model=30, n_heads=4)


def test_retnet_rejects_invalid_dropout():
    with pytest.raises(ValueError, match="dropout"):
        create_model(dropout=1.0)
