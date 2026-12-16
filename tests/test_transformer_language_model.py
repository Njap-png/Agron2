import pytest
import torch

from core.architectures.transformer.architecture import TransformerArchitecture
from core.architectures.transformer.model import AgronTransformer


def create_model(**kwargs):
    return AgronTransformer(
        vocab_size=32,
        context_length=16,
        d_model=16,
        n_layers=2,
        n_heads=4,
        d_ff=32,
        dropout=0.0,
        **kwargs,
    )


def test_forward_returns_correct_language_model_logits_shape():
    model = create_model()
    token_ids = torch.randint(0, 32, (2, 8))

    logits = model(token_ids)

    assert logits.shape == (2, 8, 32)


def test_encode_returns_correct_hidden_state_shape():
    model = create_model()
    token_ids = torch.randint(0, 32, (2, 8))

    hidden_states = model.encode(token_ids)

    assert hidden_states.shape == (2, 8, 16)


def test_causal_model_predictions_do_not_depend_on_future_tokens():
    model = create_model()
    model.eval()

    original_tokens = torch.tensor([[2, 5, 7, 9, 11, 13, 15, 17]])
    modified_tokens = original_tokens.clone()
    modified_tokens[:, 5:] = torch.tensor([[21, 22, 23]])

    with torch.no_grad():
        original_logits = model(original_tokens)
        modified_logits = model(modified_tokens)

    torch.testing.assert_close(
        original_logits[:, :5, :],
        modified_logits[:, :5, :],
        rtol=1e-5,
        atol=1e-6,
    )


def test_tied_embeddings_share_the_same_parameter():
    model = create_model(tie_embeddings=True)

    assert (
        model.embeddings.token_embeddings.weight.data_ptr()
        == model.output_projection.weight.data_ptr()
    )


def test_untied_embeddings_use_separate_parameters():
    model = create_model(tie_embeddings=False)

    assert (
        model.embeddings.token_embeddings.weight.data_ptr()
        != model.output_projection.weight.data_ptr()
    )


def test_parameter_count_matches_unique_trainable_parameters():
    model = create_model()

    expected = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert model.count_parameters() == expected


def test_transformer_gradients_are_finite():
    model = create_model()
    token_ids = torch.randint(0, 32, (2, 8))

    logits = model(token_ids)
    loss = logits.square().mean()
    loss.backward()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert trainable_parameters
    assert all(parameter.grad is not None for parameter in trainable_parameters)
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in trainable_parameters
    )


def test_forward_rejects_one_dimensional_token_ids():
    model = create_model()
    token_ids = torch.randint(0, 32, (8,))

    with pytest.raises(ValueError):
        model(token_ids)


def test_forward_rejects_empty_sequences():
    model = create_model()
    token_ids = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(ValueError):
        model(token_ids)


def test_forward_rejects_sequences_longer_than_context():
    model = create_model()
    token_ids = torch.randint(0, 32, (2, 17))

    with pytest.raises(ValueError):
        model(token_ids)


def test_forward_rejects_token_ids_outside_vocabulary():
    model = create_model()
    token_ids = torch.tensor([[1, 2, 32]])

    with pytest.raises(ValueError, match='Token IDs must be within the vocabulary range'):
        model(token_ids)


def test_architecture_adapter_builds_transformer_from_config():
    config = {
        "vocab_size": 32,
        "context_length": 16,
        "d_model": 16,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 32,
        "dropout": 0.0,
        "tie_embeddings": True,
        "activation": "silu",
        "activation_checkpointing": False,
    }

    model = TransformerArchitecture().build_model(config)

    assert isinstance(model, AgronTransformer)
    assert model(torch.randint(0, 32, (2, 8))).shape == (2, 8, 32)

@pytest.mark.parametrize(
    "invalid_range",
    [0, -0.01, float("nan"), float("inf"), True, "0.02", None],
)
def test_initializer_range_rejects_invalid_values(invalid_range):
    with pytest.raises(ValueError, match="initializer_range"):
        create_model(initializer_range=invalid_range)


def test_initializer_range_defaults_to_point_zero_two():
    model = create_model()

    assert model.initializer_range == 0.02


def test_custom_initializer_range_is_applied_to_weights():
    model = create_model(
        initializer_range=0.25,
        tie_embeddings=False,
    )

    embedding_std = model.embeddings.token_embeddings.weight.std().item()
    linear_std = model.output_projection.weight.std().item()

    assert embedding_std == pytest.approx(0.25, rel=0.15)
    assert linear_std == pytest.approx(0.25, rel=0.15)


def test_architecture_adapter_passes_initializer_range():
    config = {
        "vocab_size": 32,
        "context_length": 16,
        "d_model": 16,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 32,
        "dropout": 0.0,
        "initializer_range": 0.15,
    }

    model = TransformerArchitecture().build_model(config)

    assert model.initializer_range == pytest.approx(0.15)


def test_architecture_adapter_rejects_boolean_dimensions():
    config = {
        "vocab_size": 32,
        "context_length": 16,
        "d_model": True,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 32,
    }

    with pytest.raises(ValueError, match="positive integer"):
        TransformerArchitecture().build_model(config)
@pytest.mark.parametrize(
    "dimension",
    [
        "vocab_size",
        "context_length",
        "d_model",
        "n_layers",
        "n_heads",
        "d_ff",
    ],
)
def test_direct_constructor_rejects_boolean_dimensions(dimension):
    config = {
        "vocab_size": 32,
        "context_length": 16,
        "d_model": 16,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 32,
        "dropout": 0.0,
    }
    config[dimension] = True

    with pytest.raises(ValueError, match="positive integer"):
        AgronTransformer(**config)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"dropout": float("nan")},
        {"dropout": float("inf")},
        {"dropout": True},
        {"layer_norm_eps": 0.0},
        {"layer_norm_eps": -1.0},
        {"layer_norm_eps": float("nan")},
        {"layer_norm_eps": True},
        {"tie_embeddings": 1},
        {"use_bias": "yes"},
        {"activation": ""},
        {"normalization": None},
    ],
)
def test_direct_constructor_rejects_invalid_optional_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        create_model(**kwargs)


@pytest.mark.parametrize(
    "token_ids, error_type",
    [
        (torch.ones((2, 4), dtype=torch.float32), TypeError),
        (torch.ones((2, 4), dtype=torch.bool), TypeError),
        (torch.empty((0, 4), dtype=torch.long), ValueError),
    ],
)
def test_forward_rejects_invalid_token_tensor_boundaries(token_ids, error_type):
    model = create_model()
    with pytest.raises(error_type):
        model(token_ids)



@pytest.mark.parametrize("activation", ["relu", "gelu", "silu"])
@pytest.mark.parametrize("normalization", ["layernorm", "rmsnorm"])
def test_supported_activation_and_normalization_have_finite_outputs_and_gradients(
    activation, normalization
):
    model = create_model(activation=activation, normalization=normalization)
    token_ids = torch.randint(0, 32, (2, 8))

    logits = model(token_ids)
    assert torch.isfinite(logits).all()

    logits.square().mean().backward()
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    assert gradients
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_tiny_optimizer_update_changes_parameters_with_finite_loss():
    model = create_model()
    token_ids = torch.randint(0, 32, (2, 8))
    targets = torch.randint(0, 32, (2, 8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.output_projection.weight.detach().clone()

    optimizer.zero_grad(set_to_none=True)
    logits = model(token_ids)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, model.vocab_size),
        targets.reshape(-1),
    )
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()

    after = model.output_projection.weight.detach()
    assert torch.isfinite(after).all()
    assert not torch.equal(before, after)
