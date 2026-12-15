"""Typed and validated configuration for the primary decoder Transformer."""

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping


@dataclass(frozen=True)
class ModelConfig:
    """Immutable configuration contract for AgronTransformer."""

    vocab_size: int = 8192
    context_length: int = 512
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 1536
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    tie_embeddings: bool = True
    activation: str = "silu"
    normalization: str = "layernorm"
    use_bias: bool = True
    activation_checkpointing: bool = False
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "context_length",
            "d_model",
            "n_layers",
            "n_heads",
            "d_ff",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads.")

        for name in ("dropout", "layer_norm_eps", "initializer_range"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number.")
            if name == "dropout":
                if not 0 <= value < 1:
                    raise ValueError("dropout must be in [0, 1).")
            elif value <= 0:
                raise ValueError(f"{name} must be positive.")

        for name in ("tie_embeddings", "use_bias", "activation_checkpointing"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")

        if self.activation not in {"relu", "gelu", "silu"}:
            raise ValueError("activation must be one of: relu, gelu, silu.")
        if self.normalization not in {"layernorm", "rmsnorm"}:
            raise ValueError("normalization must be layernorm or rmsnorm.")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "ModelConfig":
        """Build from a JSON-like mapping, rejecting unknown/missing keys."""
        if not isinstance(values, Mapping):
            raise TypeError("Model configuration must be a mapping.")
        required = {
            "vocab_size",
            "context_length",
            "d_model",
            "n_layers",
            "n_heads",
            "d_ff",
        }
        missing = required.difference(values)
        if missing:
            raise ValueError(
                "Missing model configuration fields: " + ", ".join(sorted(missing))
            )
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values).difference(allowed)
        if unknown:
            raise ValueError(
                "Unknown model configuration fields: " + ", ".join(sorted(unknown))
            )
        return cls(**dict(values))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of all model settings."""
        return asdict(self)
