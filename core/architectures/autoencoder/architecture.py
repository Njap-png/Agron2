from core.interfaces import ArchitectureInterface
from core.learning.autoencoder import Autoencoder
from core.learning.vae import VariationalAutoencoder


def validate_autoencoder_config(config):
    """Validate shared Autoencoder and VAE configuration."""

    if not isinstance(config, dict):
        raise ValueError("config must be a dictionary.")

    dimensions = {
        "input_dim": config.get("input_dim"),
        "latent_dim": config.get("latent_dim"),
        "hidden_dim": config.get("hidden_dim", 128),
    }

    for name, value in dimensions.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")

        if value <= 0:
            raise ValueError(f"{name} must be positive.")

    if dimensions["latent_dim"] >= dimensions["input_dim"]:
        raise ValueError("latent_dim must be smaller than input_dim.")


class AutoencoderArchitecture(ArchitectureInterface):
    """Registry adapter for the standard Autoencoder."""

    architecture_name = "autoencoder"

    def validate_config(self, config):
        validate_autoencoder_config(config)

    def build_model(self, config):
        self.validate_config(config)

        return Autoencoder(
            input_dim=config["input_dim"],
            latent_dim=config["latent_dim"],
            hidden_dim=config.get("hidden_dim", 128),
        )


class VAEArchitecture(ArchitectureInterface):
    """Registry adapter for the Variational Autoencoder."""

    architecture_name = "vae"

    def validate_config(self, config):
        validate_autoencoder_config(config)

    def build_model(self, config):
        self.validate_config(config)

        return VariationalAutoencoder(
            input_dim=config["input_dim"],
            latent_dim=config["latent_dim"],
            hidden_dim=config.get("hidden_dim", 128),
        )
