import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from safetensors.torch import load_model

from core.architectures.transformer import TransformerArchitecture
from core.generation.config import GenerationConfig
from core.generation.engine import TextGenerator
from core.tokenization import AgronTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.json"
DEFAULT_CHECKPOINT_DIR = (
    PROJECT_ROOT / "checkpoints" / "agron2" / "initialization"
)


@dataclass
class TextGenerationResult:
    """Readable text and token-level details from a generation request."""

    text: str
    full_text: str
    token_ids: torch.Tensor
    generation_result: object

    @property
    def generated_tokens(self) -> int:
        return self.generation_result.num_generated_tokens

    @property
    def finished(self) -> list[bool]:
        return self.generation_result.finished.detach().cpu().tolist()


class AgronTextGenerator:
    """High-level text generation interface for a pretrained Agron2 model."""

    def __init__(self, model, tokenizer, device=None):
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model must be a PyTorch module.")

        required_tokenizer_attributes = (
            "vocab_size",
            "context_length",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "encode",
            "decode",
        )
        for attribute in required_tokenizer_attributes:
            if not hasattr(tokenizer, attribute):
                raise TypeError(
                    f"tokenizer is missing required attribute: {attribute}"
                )

        if model.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                "Model and tokenizer vocabulary sizes do not match."
            )

        if model.context_length != tokenizer.context_length:
            raise ValueError(
                "Model and tokenizer context lengths do not match."
            )

        if device is None:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            device = torch.device(device)

        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        self.device = device
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.engine = TextGenerator(self.model)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    @classmethod
    def from_pretrained(
        cls,
        config_path=DEFAULT_CONFIG_PATH,
        checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
        tokenizer_path=None,
        tokenizer_metadata_path=None,
        device=None,
    ):
        """Load and verify the Agron2 configuration, weights, and tokenizer."""
        config_path = Path(config_path).resolve()
        checkpoint_dir = Path(checkpoint_dir).resolve()

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Model configuration not found: {config_path}"
            )

        metadata_path = checkpoint_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint metadata not found: {metadata_path}"
            )

        with config_path.open("r", encoding="utf-8-sig") as file:
            config = json.load(file)

        with metadata_path.open("r", encoding="utf-8-sig") as file:
            metadata = json.load(file)

        if not isinstance(config, dict):
            raise ValueError("Model configuration must be a JSON object.")

        if not isinstance(metadata, dict):
            raise ValueError("Checkpoint metadata must be a JSON object.")

        if metadata.get("architecture") != "decoder_transformer":
            raise ValueError("Unsupported checkpoint architecture.")

        if metadata.get("model_config") != config:
            raise ValueError(
                "Checkpoint configuration does not match the current "
                "model configuration."
            )

        weights_info = metadata.get("weights")
        if not isinstance(weights_info, dict):
            raise ValueError("Checkpoint metadata has no valid weights entry.")

        weights_filename = weights_info.get("file")
        if (
            not isinstance(weights_filename, str)
            or not weights_filename
            or Path(weights_filename).name != weights_filename
        ):
            raise ValueError("Checkpoint weight filename is invalid.")

        if weights_info.get("format") != "safetensors":
            raise ValueError("Only SafeTensors checkpoints are supported.")

        weights_path = checkpoint_dir / weights_filename
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint weights not found: {weights_path}"
            )

        expected_hash = weights_info.get("sha256")
        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or cls._sha256(weights_path) != expected_hash
        ):
            raise ValueError("Checkpoint SHA-256 verification failed.")

        expected_size = weights_info.get("size_bytes")
        if (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or weights_path.stat().st_size != expected_size
        ):
            raise ValueError("Checkpoint file size verification failed.")

        tokenizer_arguments = {}
        if tokenizer_path is not None:
            tokenizer_arguments["tokenizer_path"] = tokenizer_path
        if tokenizer_metadata_path is not None:
            tokenizer_arguments["metadata_path"] = tokenizer_metadata_path
        tokenizer_arguments["config_path"] = config_path

        tokenizer = AgronTokenizer(**tokenizer_arguments)

        if tokenizer.vocab_size != config.get("vocab_size"):
            raise ValueError(
                "Tokenizer vocabulary does not match model configuration."
            )

        if tokenizer.context_length != config.get("context_length"):
            raise ValueError(
                "Tokenizer context length does not match model configuration."
            )

        model = TransformerArchitecture().build_model(config)

        expected_parameters = metadata.get("parameter_count")
        if model.count_parameters() != expected_parameters:
            raise ValueError(
                "Checkpoint parameter count does not match the model."
            )

        missing, unexpected = load_model(
            model,
            str(weights_path),
            strict=True,
            device="cpu",
        )

        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint keys do not match: missing={missing}, "
                f"unexpected={unexpected}"
            )

        return cls(model=model, tokenizer=tokenizer, device=device)

    def generate_text(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> TextGenerationResult:
        """Generate a readable continuation from one ordinary text prompt."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string.")

        if config is None:
            config = GenerationConfig()

        if not isinstance(config, GenerationConfig):
            raise TypeError("config must be a GenerationConfig instance.")

        # Add BOS explicitly, but do not add EOS to the end of the prompt.
        prompt_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=False,
        )
        input_ids_list = [self.tokenizer.bos_token_id, *prompt_ids]

        if len(input_ids_list) > self.tokenizer.context_length:
            raise ValueError(
                "Prompt exceeds the model context length after adding BOS."
            )

        input_ids = torch.tensor(
            [input_ids_list],
            dtype=torch.long,
            device=self.device,
        )

        # Supply tokenizer defaults only when the caller has not overridden
        # these settings.
        effective_config = replace(
            config,
            eos_token_id=(
                config.eos_token_id
                if config.eos_token_id is not None
                else self.tokenizer.eos_token_id
            ),
            pad_token_id=(
                config.pad_token_id
                if config.pad_token_id is not None
                else self.tokenizer.pad_token_id
            ),
            context_length=(
                config.context_length
                if config.context_length is not None
                else self.tokenizer.context_length
            ),
        )

        generation_result = self.engine.generate(
            input_ids,
            effective_config,
        )

        sequences = generation_result.sequences
        prompt_length = input_ids.shape[1]

        continuation_ids = sequences[0, prompt_length:]

        text = self.tokenizer.decode(
            continuation_ids,
            skip_special_tokens=True,
        )
        full_text = self.tokenizer.decode(
            sequences[0],
            skip_special_tokens=True,
        )

        return TextGenerationResult(
            text=text,
            full_text=full_text,
            token_ids=sequences.detach().cpu().clone(),
            generation_result=generation_result,
        )
