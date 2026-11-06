import math

from core.interfaces import ArchitectureInterface
from core.learning.sequence_autoencoder import SequenceAutoencoder
from core.learning.sequence_vae import SequenceVAE


def validate_sequence_autoencoder_config(config):
    """Validate shared sequence Autoencoder and VAE configuration."""

    if not isinstance(config, dict):
        raise ValueError("config must be a dictionary.")

    integer_fields = {
        "input_dim": config.get("input_dim"),
        "latent_dim": config.get("latent_dim"),
        "d_model": config.get("d_model", 128),
        "n_heads": config.get("n_heads", 4),
        "n_layers": config.get("n_layers", 2),
        "d_ff": config.get("d_ff", 512),
        "max_sequence_length": config.get("max_sequence_length", 512),
    }

    for name, value in integer_fields.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")

        if value <= 0:
            raise ValueError(f"{name} must be positive.")

    if integer_fields["d_model"] % integer_fields["n_heads"] != 0:
        raise ValueError("d_model must be divisible by n_heads.")

    dropout = config.get("dropout", 0.1)

    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
        raise ValueError("dropout must be a number.")

    if not math.isfinite(float(dropout)) or not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be finite and in the range [0, 1).")

    activation = config.get("activation", "gelu")

    if not isinstance(activation, str) or activation not in {
        "relu", "gelu", "silu"
    }:
        raise ValueError("activation must be relu, gelu, or silu.")

    normalization = config.get("normalization", "layernorm")

    if not isinstance(normalization, str) or normalization not in {
        "layernorm", "rmsnorm"
    }:
        raise ValueError("normalization must be layernorm or rmsnorm.")


class SequenceAutoencoderArchitecture(ArchitectureInterface):
    """Registry adapter for the sequence Autoencoder."""

    architecture_name = "sequence_autoencoder"

    def validate_config(self, config):
        validate_sequence_autoencoder_config(config)

    def build_model(self, config):
        self.validate_config(config)

        return SequenceAutoencoder(
            input_dim=config["input_dim"],
            latent_dim=config["latent_dim"],
            d_model=config.get("d_model", 128),
            n_heads=config.get("n_heads", 4),
            n_layers=config.get("n_layers", 2),
            d_ff=config.get("d_ff", 512),
            max_sequence_length=config.get("max_sequence_length", 512),
            dropout=config.get("dropout", 0.1),
            activation=config.get("activation", "gelu"),
            normalization=config.get("normalization", "layernorm"),
        )


class SequenceVAEArchitecture(ArchitectureInterface):
    """Registry adapter for the sequence Variational Autoencoder."""

    architecture_name = "sequence_vae"

    def validate_config(self, config):
        validate_sequence_autoencoder_config(config)

    def build_model(self, config):
        self.validate_config(config)

        return SequenceVAE(
            input_dim=config["input_dim"],
            latent_dim=config["latent_dim"],
            d_model=config.get("d_model", 128),
            n_heads=config.get("n_heads", 4),
            n_layers=config.get("n_layers", 2),
            d_ff=config.get("d_ff", 512),
            max_sequence_length=config.get("max_sequence_length", 512),
            dropout=config.get("dropout", 0.1),
            activation=config.get("activation", "gelu"),
            normalization=config.get("normalization", "layernorm"),
        )
