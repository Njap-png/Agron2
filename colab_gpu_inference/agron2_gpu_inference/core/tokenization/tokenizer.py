import json
from pathlib import Path

import torch
from tokenizers import Tokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOKENIZER_PATH = (
    PROJECT_ROOT / "data" / "processed_expanded" / "agron_tokenizer.json"
)
DEFAULT_METADATA_PATH = (
    PROJECT_ROOT / "data" / "processed_expanded" / "tokenizer_metadata.json"
)
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.json"

SPECIAL_TOKENS = {
    "pad": "[PAD]",
    "unk": "[UNK]",
    "bos": "[BOS]",
    "eos": "[EOS]",
}


class AgronTokenizer:
    """Runtime interface for the trained Agron 2.0 Byte-Level BPE tokenizer."""

    def __init__(
        self,
        tokenizer_path=DEFAULT_TOKENIZER_PATH,
        metadata_path=DEFAULT_METADATA_PATH,
        config_path=DEFAULT_CONFIG_PATH,
    ):
        self.tokenizer_path = Path(tokenizer_path)
        self.metadata_path = Path(metadata_path)
        self.config_path = Path(config_path)

        for path in (
            self.tokenizer_path,
            self.metadata_path,
            self.config_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(f"Required tokenizer file not found: {path}")

        with self.metadata_path.open("r", encoding="utf-8-sig") as file:
            self.metadata = json.load(file)

        with self.config_path.open("r", encoding="utf-8-sig") as file:
            self.model_config = json.load(file)

        self._validate_metadata()

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self._validate_tokenizer()

    def _validate_metadata(self):
        """Validate tokenizer metadata against the model configuration."""
        if not isinstance(self.metadata, dict):
            raise ValueError("Tokenizer metadata must be a JSON object.")

        if self.metadata.get("tokenizer_type") != "Byte-Level BPE":
            raise ValueError("Unsupported tokenizer type in metadata.")

        vocab_size = self.metadata.get("vocab_size")
        configured_vocab_size = self.model_config.get("vocab_size")

        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or vocab_size <= 0
        ):
            raise ValueError("Tokenizer metadata has an invalid vocab_size.")

        if (
            isinstance(configured_vocab_size, bool)
            or not isinstance(configured_vocab_size, int)
            or configured_vocab_size <= 0
        ):
            raise ValueError("Model configuration has an invalid vocab_size.")

        if vocab_size != configured_vocab_size:
            raise ValueError(
                "Tokenizer vocabulary does not match the model configuration."
            )

        if self.metadata.get("configured_vocab_size") != configured_vocab_size:
            raise ValueError(
                "Tokenizer metadata's configured vocabulary size is inconsistent."
            )

        metadata_tokens = self.metadata.get("special_tokens")

        if not isinstance(metadata_tokens, dict):
            raise ValueError("Tokenizer metadata is missing special-token IDs.")

        expected_ids = {
            "[PAD]": 0,
            "[UNK]": 1,
            "[BOS]": 2,
            "[EOS]": 3,
        }

        if metadata_tokens != expected_ids:
            raise ValueError("Tokenizer metadata contains incorrect special-token IDs.")

        self.vocab_size = vocab_size
        self.context_length = self.model_config.get("context_length")

        if (
            isinstance(self.context_length, bool)
            or not isinstance(self.context_length, int)
            or self.context_length <= 0
        ):
            raise ValueError("Model configuration has an invalid context_length.")

        self.special_token_ids = dict(expected_ids)

        self.pad_token_id = expected_ids["[PAD]"]
        self.unk_token_id = expected_ids["[UNK]"]
        self.bos_token_id = expected_ids["[BOS]"]
        self.eos_token_id = expected_ids["[EOS]"]

    def _validate_tokenizer(self):
        """Ensure the loaded tokenizer matches the saved metadata."""
        actual_size = self.tokenizer.get_vocab_size()

        if actual_size != self.vocab_size:
            raise ValueError(
                f"Tokenizer has {actual_size} tokens; "
                f"metadata requires {self.vocab_size}."
            )

        for token, expected_id in self.special_token_ids.items():
            actual_id = self.tokenizer.token_to_id(token)

            if actual_id != expected_id:
                raise ValueError(
                    f"Incorrect ID for {token}: expected {expected_id}, "
                    f"received {actual_id}."
                )

    @staticmethod
    def _validate_text(text):
        if not isinstance(text, str):
            raise TypeError("Text input must be a string.")

    def _normalize_ids(self, token_ids):
        """Convert a one-dimensional token sequence to validated Python IDs."""
        if isinstance(token_ids, torch.Tensor):
            if token_ids.ndim != 1:
                raise ValueError("A single token sequence must be one-dimensional.")
            if token_ids.dtype == torch.bool or token_ids.is_floating_point():
                raise TypeError("Token IDs must use an integer tensor dtype.")
            token_ids = token_ids.detach().cpu().tolist()

        if not isinstance(token_ids, (list, tuple)):
            raise TypeError("Token IDs must be a list, tuple, or 1D tensor.")

        normalized = []

        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("Every token ID must be an integer.")

            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(
                    f"Token ID {token_id} is outside the vocabulary range."
                )

            normalized.append(token_id)

        return normalized

    def encode(
        self,
        text,
        *,
        add_special_tokens=True,
        return_tensors=None,
    ):
        """Encode one string into token IDs, optionally as a PyTorch tensor."""
        self._validate_text(text)

        if not isinstance(add_special_tokens, bool):
            raise TypeError("add_special_tokens must be a boolean.")

        if return_tensors not in (None, "pt"):
            raise ValueError("return_tensors must be None or 'pt'.")

        encoded = self.tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
        )
        token_ids = encoded.ids

        if len(token_ids) > self.context_length:
            raise ValueError(
                f"Encoded sequence has {len(token_ids)} tokens, exceeding "
                f"the model context length of {self.context_length}."
            )

        if return_tensors == "pt":
            return torch.tensor([token_ids], dtype=torch.long)

        return token_ids

    def encode_batch(
        self,
        texts,
        *,
        add_special_tokens=True,
        padding=True,
        return_tensors="pt",
    ):
        """Encode multiple strings and return IDs with attention masks."""
        if not isinstance(texts, (list, tuple)) or not texts:
            raise ValueError("texts must be a non-empty list or tuple.")

        if not isinstance(add_special_tokens, bool):
            raise TypeError("add_special_tokens must be a boolean.")

        if not isinstance(padding, bool):
            raise TypeError("padding must be a boolean.")

        if return_tensors not in (None, "pt"):
            raise ValueError("return_tensors must be None or 'pt'.")

        for text in texts:
            self._validate_text(text)

        encodings = self.tokenizer.encode_batch(
            list(texts),
            add_special_tokens=add_special_tokens,
        )
        sequences = [encoding.ids for encoding in encodings]

        for sequence in sequences:
            if len(sequence) > self.context_length:
                raise ValueError(
                    f"An encoded sequence exceeds the model context length "
                    f"of {self.context_length}."
                )

        if not padding and len({len(item) for item in sequences}) > 1:
            if return_tensors == "pt":
                raise ValueError(
                    "Unequal sequence lengths require padding for PyTorch tensors."
                )

        if padding:
            target_length = max(len(sequence) for sequence in sequences)
        else:
            target_length = None

        input_ids = []
        attention_mask = []

        for sequence in sequences:
            ids = list(sequence)
            mask = [1] * len(ids)

            if padding:
                pad_length = target_length - len(ids)
                ids.extend([self.pad_token_id] * pad_length)
                mask.extend([0] * pad_length)

            input_ids.append(ids)
            attention_mask.append(mask)

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    def decode(self, token_ids, *, skip_special_tokens=True):
        """Decode one token sequence into readable text."""
        if not isinstance(skip_special_tokens, bool):
            raise TypeError("skip_special_tokens must be a boolean.")

        normalized = self._normalize_ids(token_ids)

        return self.tokenizer.decode(
            normalized,
            skip_special_tokens=skip_special_tokens,
        )

    def decode_batch(self, sequences, *, skip_special_tokens=True):
        """Decode multiple token sequences."""
        if isinstance(sequences, torch.Tensor):
            if sequences.ndim != 2:
                raise ValueError("batch token IDs must have shape [batch, sequence].")
            sequences = sequences.detach().cpu().tolist()

        if not isinstance(sequences, (list, tuple)):
            raise TypeError("sequences must be a list, tuple, or 2D tensor.")

        if not isinstance(skip_special_tokens, bool):
            raise TypeError("skip_special_tokens must be a boolean.")

        normalized = [
            self._normalize_ids(sequence)
            for sequence in sequences
        ]

        return self.tokenizer.decode_batch(
            normalized,
            skip_special_tokens=skip_special_tokens,
        )

    def get_vocab_size(self):
        """Return the tokenizer vocabulary size."""
        return self.vocab_size
