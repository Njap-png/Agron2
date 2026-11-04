from core.interfaces import ArchitectureInterface
from core.architectures.recurrent.model import LSTMEncoder


class LSTMArchitecture(ArchitectureInterface):
    architecture_name = "lstm"

    def validate_config(self, config):
        for key in ("vocab_size", "d_model"):
            value = config.get(key)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer.")

    def build_model(self, config):
        self.validate_config(config)
        return LSTMEncoder(
            vocab_size=config.get("vocab_size"),
            d_model=config.get("d_model"),
            n_layers=config.get("recurrent_layers", config.get("n_layers", 4)),
            dropout=config.get("dropout", 0.1),
        )
