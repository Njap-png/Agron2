import pytest

from core.architectures.transformer.config import ModelConfig
from core.architectures.transformer.architecture import TransformerArchitecture
from core.architectures.transformer.model import AgronTransformer


def _mapping():
    return {
        "model_name": "Agron-2.0",
        "architecture": "decoder_transformer",
        "vocab_size": 32,
        "context_length": 16,
        "d_model": 16,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 32,
        "dropout": 0.0,
        "activation": "SiLU",
        "use_flash_attention": True,
        "training": {"batch_size": 2},
    }


def test_model_config_accepts_full_canonical_config_envelope():
    config = ModelConfig.from_mapping(_mapping())
    assert config.activation == "silu"
    assert config.vocab_size == 32


def test_model_config_is_immutable_and_serializable():
    config = ModelConfig.from_mapping(_mapping())
    with pytest.raises((AttributeError, TypeError)):
        config.vocab_size = 64
    assert config.to_dict()["normalization"] == "layernorm"


@pytest.mark.parametrize(
    "updates",
    [
        {"d_model": True},
        {"d_model": 15},
        {"dropout": 1.0},
        {"layer_norm_eps": float("nan")},
        {"activation": "unknown"},
        {"normalization": "batchnorm"},
        {"tie_embeddings": 1},
        {"typo_field": 2},
    ],
)
def test_model_config_rejects_invalid_values(updates):
    with pytest.raises((TypeError, ValueError)):
        ModelConfig.from_mapping({**_mapping(), **updates})


def test_architecture_builds_from_typed_config_and_full_json_mapping():
    architecture = TransformerArchitecture()
    from_mapping = architecture.build_model(_mapping())
    from_typed = architecture.build_model(ModelConfig.from_mapping(_mapping()))
    assert isinstance(from_mapping, AgronTransformer)
    assert from_mapping.model_config == from_typed.model_config


def test_model_exposes_a_defensive_copy_of_its_config():
    model = TransformerArchitecture().build_model(_mapping())
    config = model.model_config
    config["dropout"] = 0.9
    assert model.model_config["dropout"] == 0.0


def test_model_config_accepts_known_sibling_architecture_settings():
    mapping = {
        **_mapping(),
        "state_dimension": 4,
        "expansion_factor": 2,
        "convolution_kernel": 3,
        "dt_rank": 2,
        "num_experts": 4,
        "top_k": 2,
        "num_heads": 4,
        "kernel_size": 3,
        "dilation_base": 2,
        "layer_type": "s4",
    }
    config = ModelConfig.from_mapping(mapping)
    model = TransformerArchitecture().build_model(mapping)

    assert config.d_model == 16
    assert model.model_config == config.to_dict()
    assert "state_dimension" not in model.model_config


@pytest.mark.parametrize("fusion_method", ["learned", "attention", "both"])
def test_model_config_accepts_hybrid_fusion_setting(fusion_method):
    mapping = {**_mapping(), "fusion_method": fusion_method}
    config = ModelConfig.from_mapping(mapping)
    assert config.d_model == 16
