import json

import pytest
import torch
from torch import nn

from core.config import AgronConfig
from core.interfaces import ArchitectureInterface
from core.model import AgronModel
from core.registry import ArchitectureRegistry


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 4)

    def forward(self, token_ids):
        return self.layer(token_ids.float())


class DummyArchitecture(ArchitectureInterface):
    architecture_name = "dummy"

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise TypeError("Configuration must be a dictionary.")

        if config.get("vocab_size") != 4:
            raise ValueError("vocab_size must be 4.")

    def build_model(self, config):
        return DummyModel()


def create_registry():
    registry = ArchitectureRegistry()
    registry.register("dummy", DummyArchitecture)
    return registry


def create_config():
    return {
        "architecture": "dummy",
        "vocab_size": 4,
    }


def test_model_builds_from_dictionary():
    model = AgronModel(create_config(), registry=create_registry())

    assert model.architecture_name == "dummy"
    assert isinstance(model.underlying_model, DummyModel)


def test_model_builds_from_agron_config(tmp_path):
    settings = {
        "model_name": "Agron-Test",
        "architecture": "dummy",
        "vocab_size": 4,
        "context_length": 8,
        "d_model": 4,
        "n_layers": 1,
        "n_heads": 1,
        "d_ff": 8,
        "dropout": 0.1,
        "training": {"learning_rate": 0.001},
    }

    path = tmp_path / "config.json"
    path.write_text(json.dumps(settings), encoding="utf-8")

    config = AgronConfig(str(path))
    model = AgronModel(config, registry=create_registry())

    assert model.architecture_name == "dummy"
    assert model.config["vocab_size"] == 4


def test_explicit_architecture_overrides_config():
    config = create_config()
    config["architecture"] = "unknown"

    model = AgronModel(
        config,
        architecture="dummy",
        registry=create_registry(),
    )

    assert model.architecture_name == "dummy"


def test_architecture_name_is_normalized():
    model = AgronModel(
        create_config(),
        architecture=" DUMMY ",
        registry=create_registry(),
    )

    assert model.architecture_name == "dummy"


def test_forward_delegates_to_underlying_model():
    model = AgronModel(create_config(), registry=create_registry())
    token_ids = torch.randn(2, 3, 4)

    output = model(token_ids)
    expected = model.underlying_model(token_ids)

    assert output.shape == (2, 3, 4)
    assert torch.equal(output, expected)


def test_parameter_count_matches_underlying_model():
    model = AgronModel(create_config(), registry=create_registry())

    expected = sum(
        parameter.numel()
        for parameter in model.underlying_model.parameters()
        if parameter.requires_grad
    )

    assert model.count_parameters() == expected


def test_parameter_count_can_include_frozen_parameters():
    model = AgronModel(create_config(), registry=create_registry())

    first_parameter = next(model.underlying_model.parameters())
    first_parameter.requires_grad = False

    trainable = model.count_parameters()
    total = model.count_parameters(trainable_only=False)

    assert total > trainable


def test_model_parameters_are_registered_with_wrapper():
    model = AgronModel(create_config(), registry=create_registry())

    wrapper_parameters = list(model.parameters())
    underlying_parameters = list(
        model.underlying_model.parameters()
    )

    assert len(wrapper_parameters) == len(underlying_parameters)


def test_missing_architecture_is_rejected():
    with pytest.raises(ValueError, match="architecture"):
        AgronModel(
            {"vocab_size": 4},
            registry=create_registry(),
        )


def test_empty_architecture_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        AgronModel(
            create_config(),
            architecture="   ",
            registry=create_registry(),
        )


def test_unknown_architecture_is_rejected():
    with pytest.raises(KeyError, match="not found"):
        AgronModel(
            create_config(),
            architecture="unknown",
            registry=create_registry(),
        )


def test_invalid_configuration_is_rejected():
    config = create_config()
    config["vocab_size"] = 8

    with pytest.raises(ValueError, match="vocab_size"):
        AgronModel(config, registry=create_registry())


def test_invalid_config_type_is_rejected():
    with pytest.raises(TypeError, match="config"):
        AgronModel("invalid", registry=create_registry())


def test_invalid_registry_type_is_rejected():
    with pytest.raises(TypeError, match="registry"):
        AgronModel(create_config(), registry=object())


def test_get_architecture_name_returns_selected_name():
    model = AgronModel(create_config(), registry=create_registry())

    assert model.get_architecture_name() == "dummy"



def test_empty_explicit_architecture_is_rejected_even_when_config_has_default():
    with pytest.raises(ValueError, match="empty"):
        AgronModel(
            create_config(),
            architecture="",
            registry=create_registry(),
        )
