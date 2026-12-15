import pytest
import torch
from torch import nn

from core.checkpointing import InferenceCheckpoint


MODEL_CONFIG = {"architecture": "tiny", "vocab_size": 11, "d_model": 4}
TOKENIZER = {"name": "test-tokenizer", "revision": "abc123"}


def test_inference_checkpoint_round_trip(tmp_path):
    source = nn.Linear(4, 11)
    restored = nn.Linear(4, 11)
    path = tmp_path / "model.pt"

    InferenceCheckpoint.save(path, source, MODEL_CONFIG, TOKENIZER)
    InferenceCheckpoint.load(path, restored, MODEL_CONFIG, TOKENIZER)

    for left, right in zip(source.parameters(), restored.parameters()):
        torch.testing.assert_close(left, right)


def test_inference_checkpoint_rejects_config_mismatch(tmp_path):
    model = nn.Linear(4, 11)
    path = tmp_path / "model.pt"
    InferenceCheckpoint.save(path, model, MODEL_CONFIG, TOKENIZER)

    with pytest.raises(ValueError, match="configuration does not match"):
        InferenceCheckpoint.load(
            path, nn.Linear(4, 11), {**MODEL_CONFIG, "d_model": 8}, TOKENIZER
        )


def test_inference_checkpoint_rejects_tokenizer_mismatch(tmp_path):
    model = nn.Linear(4, 11)
    path = tmp_path / "model.pt"
    InferenceCheckpoint.save(path, model, MODEL_CONFIG, TOKENIZER)

    with pytest.raises(ValueError, match="tokenizer does not match"):
        InferenceCheckpoint.load(
            path, nn.Linear(4, 11), MODEL_CONFIG, {**TOKENIZER, "revision": "other"}
        )


def test_inference_checkpoint_rejects_shape_mismatch(tmp_path):
    model = nn.Linear(4, 11)
    path = tmp_path / "model.pt"
    InferenceCheckpoint.save(path, model, MODEL_CONFIG, TOKENIZER)

    with pytest.raises(ValueError, match="tensor shape differs"):
        InferenceCheckpoint.load(
            path, nn.Linear(5, 11), MODEL_CONFIG, TOKENIZER
        )


def test_inference_checkpoint_rejects_non_json_metadata(tmp_path):
    with pytest.raises(ValueError, match="JSON-safe"):
        InferenceCheckpoint.save(
            tmp_path / "model.pt", nn.Linear(4, 11),
            {"architecture": object()}, TOKENIZER
        )


def test_inference_checkpoint_rejects_unsupported_version(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save(
        {
            "format_version": 999,
            "model_state": {"weight": torch.ones(1)},
            "model_config": MODEL_CONFIG,
            "tokenizer_metadata": TOKENIZER,
            "model_config_fingerprint": "x",
            "tokenizer_fingerprint": "y",
        },
        path,
    )
    with pytest.raises(ValueError, match="Unsupported"):
        InferenceCheckpoint.load(path, nn.Linear(4, 11), MODEL_CONFIG, TOKENIZER)


def _small_transformer(dropout=0.0):
    from core.architectures.transformer.model import AgronTransformer

    return AgronTransformer(
        vocab_size=11,
        context_length=8,
        d_model=4,
        n_layers=1,
        n_heads=1,
        d_ff=8,
        dropout=dropout,
    )


def test_inference_checkpoint_rejects_live_model_config_mismatch(tmp_path):
    source = _small_transformer(dropout=0.0)
    target = _small_transformer(dropout=0.2)
    path = tmp_path / "model.pt"
    metadata = {"name": "tokenizer", "revision": "v1"}
    InferenceCheckpoint.save(path, source, source.model_config, metadata)

    with pytest.raises(ValueError, match="Target model configuration"):
        InferenceCheckpoint.load(path, target, source.model_config, metadata)


def test_inference_checkpoint_rejects_config_not_matching_saved_model(tmp_path):
    model = _small_transformer(dropout=0.0)
    incompatible = {**model.model_config, "dropout": 0.2}
    with pytest.raises(ValueError, match="does not match the model"):
        InferenceCheckpoint.save(
            tmp_path / "model.pt", model, incompatible,
            {"name": "tokenizer", "revision": "v1"},
        )


def test_transformer_checkpoint_round_trip_preserves_logits(tmp_path):
    import torch

    source = _small_transformer()
    target = _small_transformer()
    source.eval()
    target.eval()
    metadata = {"name": "tokenizer", "revision": "v1"}
    tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
    path = tmp_path / "transformer.pt"

    with torch.no_grad():
        expected = source(tokens)
    InferenceCheckpoint.save(path, source, source.model_config, metadata)
    InferenceCheckpoint.load(path, target, source.model_config, metadata)
    with torch.no_grad():
        actual = target(tokens)

    torch.testing.assert_close(actual, expected)


def test_inference_checkpoint_detects_metadata_tampering(tmp_path):
    model = _small_transformer()
    path = tmp_path / "model.pt"
    metadata = {"name": "tokenizer", "revision": "v1"}
    InferenceCheckpoint.save(path, model, model.model_config, metadata)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["tokenizer_metadata"]["revision"] = "tampered"
    torch.save(payload, path)

    with pytest.raises(ValueError, match="tokenizer fingerprint is invalid"):
        InferenceCheckpoint.load(path, _small_transformer(), model.model_config, metadata)
