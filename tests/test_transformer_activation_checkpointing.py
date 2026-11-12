from types import SimpleNamespace

import pytest
import torch

from core.architectures.transformer import model as transformer_model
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


def test_activation_checkpointing_is_disabled_by_default():
    model = create_model()

    assert model.activation_checkpointing is False


def test_activation_checkpointing_requires_boolean():
    with pytest.raises(TypeError, match="must be a boolean"):
        create_model(activation_checkpointing="true")


def test_checkpointing_runs_for_each_block_during_training(monkeypatch):
    original_checkpoint = transformer_model.checkpoint
    calls = []

    def tracking_checkpoint(function, *args, **kwargs):
        calls.append(kwargs.copy())
        return original_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(
        transformer_model,
        "checkpoint",
        tracking_checkpoint,
    )

    model = create_model(activation_checkpointing=True)
    model.train()

    token_ids = torch.randint(0, 32, (2, 8))
    logits = model(token_ids)

    assert logits.shape == (2, 8, 32)
    assert len(calls) == 2
    assert all(call["use_reentrant"] is False for call in calls)
    assert all(call["preserve_rng_state"] is True for call in calls)

    logits.mean().backward()

    assert all(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def test_checkpointing_is_not_used_during_evaluation(monkeypatch):
    def unexpected_checkpoint(*args, **kwargs):
        pytest.fail("Checkpointing must not run during evaluation.")

    monkeypatch.setattr(
        transformer_model,
        "checkpoint",
        unexpected_checkpoint,
    )

    model = create_model(activation_checkpointing=True)
    model.eval()

    token_ids = torch.randint(0, 32, (2, 8))

    with torch.no_grad():
        logits = model(token_ids)

    assert logits.shape == (2, 8, 32)


def test_checkpointing_is_not_used_when_gradients_are_disabled(monkeypatch):
    def unexpected_checkpoint(*args, **kwargs):
        pytest.fail("Checkpointing must not run without gradients.")

    monkeypatch.setattr(
        transformer_model,
        "checkpoint",
        unexpected_checkpoint,
    )

    model = create_model(activation_checkpointing=True)
    model.train()

    token_ids = torch.randint(0, 32, (2, 8))

    with torch.no_grad():
        logits = model(token_ids)

    assert logits.shape == (2, 8, 32)


def test_checkpointed_and_normal_models_have_matching_outputs_and_gradients():
    torch.manual_seed(1234)

    normal_model = create_model()
    checkpointed_model = create_model(activation_checkpointing=True)

    checkpointed_model.load_state_dict(normal_model.state_dict())

    normal_model.train()
    checkpointed_model.train()

    token_ids = torch.randint(0, 32, (2, 8))

    normal_logits = normal_model(token_ids)
    checkpointed_logits = checkpointed_model(token_ids)

    torch.testing.assert_close(
        checkpointed_logits,
        normal_logits,
        rtol=1e-5,
        atol=1e-6,
    )

    normal_logits.square().mean().backward()
    checkpointed_logits.square().mean().backward()

    for normal_parameter, checkpointed_parameter in zip(
        normal_model.parameters(),
        checkpointed_model.parameters(),
    ):
        assert normal_parameter.grad is not None
        assert checkpointed_parameter.grad is not None

        torch.testing.assert_close(
            checkpointed_parameter.grad,
            normal_parameter.grad,
            rtol=1e-5,
            atol=1e-6,
        )


def test_checkpointed_model_supports_optimizer_updates():
    model = create_model(activation_checkpointing=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()
    token_ids = torch.randint(0, 32, (2, 8))

    before = model.output_projection.weight.detach().clone()

    logits = model(token_ids)
    loss = logits.square().mean()
    loss.backward()
    optimizer.step()

    after = model.output_projection.weight.detach()

    assert not torch.equal(before, after)


def test_architecture_adapter_passes_checkpointing_setting():
    config = {
        "vocab_size": 32,
        "context_length": 16,
        "d_model": 16,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 32,
        "dropout": 0.0,
        "activation_checkpointing": True,
    }

    model = TransformerArchitecture().build_model(config)

    assert isinstance(model, AgronTransformer)
    assert model.activation_checkpointing is True


def test_architecture_adapter_defaults_checkpointing_to_disabled():
    config = {
        "vocab_size": 32,
        "context_length": 16,
        "d_model": 16,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 32,
        "dropout": 0.0,
    }

    model = TransformerArchitecture().build_model(config)

    assert model.activation_checkpointing is False
