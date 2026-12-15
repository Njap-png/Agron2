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

        if not isinstance(self.activation, str):
            raise TypeError("activation must be a string.")
        if not isinstance(self.normalization, str):
            raise TypeError("normalization must be a string.")
        activation = self.activation.lower()
        normalization = self.normalization.lower()
        if activation not in {"relu", "gelu", "silu"}:
            raise ValueError("activation must be one of: relu, gelu, silu.")
        if normalization not in {"layernorm", "rmsnorm"}:
            raise ValueError("normalization must be layernorm or rmsnorm.")
        object.__setattr__(self, "activation", activation)
        object.__setattr__(self, "normalization", normalization)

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
        envelope_fields = {"model_name", "architecture", "use_flash_attention", "training"}
        # The coordinator passes one shared configuration mapping to every
        # registered architecture. Accept known non-Transformer settings in
        # that shared envelope, but never forward them into AgronTransformer.
        # Truly unknown keys remain errors so misspellings are still caught.
        shared_architecture_fields = {
            "convolution_kernel",
            "dilation_base",
            "dt_rank",
            "expansion_factor",
            "expert_hidden_dim",
            "fusion_method",
            "hidden_dim",
            "kernel_size",
            "layer_type",
            "num_experts",
            "num_heads",
            "padding_idx",
            "recurrent_layers",
            "state_dimension",
            "top_k",
        }
        unknown = set(values).difference(
            allowed | envelope_fields | shared_architecture_fields
        )
        if unknown:
            raise ValueError(
                "Unknown model configuration fields: " + ", ".join(sorted(unknown))
            )
        return cls(**{key: value for key, value in values.items() if key in allowed})

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of all model settings."""
        return asdict(self)
