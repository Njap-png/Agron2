from dataclasses import dataclass, field
import math


def _is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class GenerationConfig:
    """Validated configuration for autoregressive text generation."""

    max_new_tokens: int = 100
    min_new_tokens: int = 0

    do_sample: bool = False
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0

    typical_p: float = 1.0
    min_p: float = 0.0
    epsilon_cutoff: float = 0.0
    eta_cutoff: float = 0.0

    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0

    num_beams: int = 1
    length_penalty: float = 1.0
    early_stopping: bool = True

    eos_token_id: int | None = None
    pad_token_id: int | None = None
    suppress_tokens: tuple[int, ...] = field(default_factory=tuple)

    seed: int | None = None
    context_length: int | None = None

    def __post_init__(self):
        integer_fields = {
            "max_new_tokens": self.max_new_tokens,
            "min_new_tokens": self.min_new_tokens,
            "top_k": self.top_k,
            "no_repeat_ngram_size": self.no_repeat_ngram_size,
            "num_beams": self.num_beams,
        }

        for name, value in integer_fields.items():
            if not _is_integer(value):
                raise ValueError(f"{name} must be an integer.")

        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")

        if self.min_new_tokens < 0:
            raise ValueError("min_new_tokens cannot be negative.")

        if self.min_new_tokens > self.max_new_tokens:
            raise ValueError(
                "min_new_tokens cannot exceed max_new_tokens."
            )

        if self.top_k < 0:
            raise ValueError("top_k cannot be negative.")

        if self.no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size cannot be negative.")

        if self.num_beams < 1:
            raise ValueError("num_beams must be at least 1.")

        if self.num_beams > 1 and self.do_sample:
            raise ValueError(
                "Sampling and beam search cannot be enabled together "
                "in this initial implementation."
            )

        if not isinstance(self.do_sample, bool):
            raise ValueError("do_sample must be a boolean.")

        if not isinstance(self.early_stopping, bool):
            raise ValueError("early_stopping must be a boolean.")

        for name, value in (
            ("temperature", self.temperature),
            ("top_p", self.top_p),
            ("typical_p", self.typical_p),
            ("min_p", self.min_p),
            ("epsilon_cutoff", self.epsilon_cutoff),
            ("eta_cutoff", self.eta_cutoff),
            ("repetition_penalty", self.repetition_penalty),
            ("length_penalty", self.length_penalty),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number.")

            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.temperature <= 0:
            raise ValueError("temperature must be greater than zero.")

        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in the interval (0, 1].")

        if not 0 < self.typical_p <= 1:
            raise ValueError("typical_p must be in the interval (0, 1].")

        if not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in the interval [0, 1].")

        if not 0 <= self.epsilon_cutoff < 1:
            raise ValueError("epsilon_cutoff must be in the interval [0, 1).")

        if not 0 <= self.eta_cutoff < 1:
            raise ValueError("eta_cutoff must be in the interval [0, 1).")

        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be greater than zero.")

        if self.length_penalty < 0:
            raise ValueError("length_penalty cannot be negative.")

        for name, value in (
            ("eos_token_id", self.eos_token_id),
            ("pad_token_id", self.pad_token_id),
            ("seed", self.seed),
            ("context_length", self.context_length),
        ):
            if value is not None and not _is_integer(value):
                raise ValueError(f"{name} must be an integer or None.")

        if self.eos_token_id is not None and self.eos_token_id < 0:
            raise ValueError("eos_token_id cannot be negative.")

        if self.pad_token_id is not None and self.pad_token_id < 0:
            raise ValueError("pad_token_id cannot be negative.")

        if self.seed is not None and self.seed < 0:
            raise ValueError("seed cannot be negative.")

        if self.context_length is not None and self.context_length < 1:
            raise ValueError("context_length must be positive.")

        if not isinstance(self.suppress_tokens, (tuple, list)):
            raise ValueError("suppress_tokens must be a tuple or list.")

        normalized_tokens = tuple(self.suppress_tokens)

        if any(
            not _is_integer(token) or token < 0
            for token in normalized_tokens
        ):
            raise ValueError(
                "Every suppressed token ID must be a non-negative integer."
            )

        if len(set(normalized_tokens)) != len(normalized_tokens):
            raise ValueError("suppress_tokens cannot contain duplicates.")

        object.__setattr__(self, "suppress_tokens", normalized_tokens)
