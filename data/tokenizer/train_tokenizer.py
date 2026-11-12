import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from tokenizers import (
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    processors,
    trainers,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.json"

OUTPUT_DIR = PROCESSED_DIR
TOKENIZER_PATH = OUTPUT_DIR / "agron_tokenizer.json"
METADATA_PATH = OUTPUT_DIR / "tokenizer_metadata.json"

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
]

DEFAULT_MIN_FREQUENCY = 2


def load_vocab_size(config_path=CONFIG_PATH):
    """Read and validate the vocabulary size from model_config.json."""
    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Model configuration not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if "vocab_size" not in config:
        raise ValueError("model_config.json is missing the vocab_size setting.")

    vocab_size = config["vocab_size"]

    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
        raise TypeError("model_config.json vocab_size must be an integer.")

    if vocab_size <= 0:
        raise ValueError("vocab_size must be greater than zero.")

    return vocab_size


def find_training_files(processed_dir=PROCESSED_DIR):
    """
    Find non-empty processed text files and exclude identical content.

    SHA-256 hashes prevent identical datasets from being counted twice.
    """
    processed_dir = Path(processed_dir)

    if not processed_dir.is_dir():
        raise FileNotFoundError(
            f"Processed data directory not found: {processed_dir}"
        )

    files = sorted(processed_dir.rglob("*.txt"))
    unique_files = []
    seen_hashes = set()

    for path in files:
        if not path.is_file() or path.stat().st_size == 0:
            continue

        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        if digest in seen_hashes:
            continue

        seen_hashes.add(digest)
        unique_files.append(path)

    if not unique_files:
        raise FileNotFoundError(
            f"No non-empty, unique .txt training files found in: "
            f"{processed_dir}"
        )

    return unique_files


def build_tokenizer(
    training_files,
    vocab_size,
    min_frequency=DEFAULT_MIN_FREQUENCY,
):
    """Build a Byte-Level BPE tokenizer from supplied text files."""
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
        raise TypeError("vocab_size must be an integer.")

    if vocab_size <= 0:
        raise ValueError("vocab_size must be greater than zero.")

    if isinstance(min_frequency, bool) or not isinstance(min_frequency, int):
        raise TypeError("min_frequency must be an integer.")

    if min_frequency <= 0:
        raise ValueError("min_frequency must be greater than zero.")

    training_files = [Path(path) for path in training_files]

    if not training_files:
        raise ValueError("At least one training file is required.")

    for path in training_files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Tokenizer training file not found: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(f"Tokenizer training file is empty: {path}")

    tokenizer = Tokenizer(
        models.BPE(unk_token="[UNK]")
    )

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train(
        files=[str(path.resolve()) for path in training_files],
        trainer=trainer,
    )

    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    if bos_id is None or eos_id is None:
        raise RuntimeError("BOS or EOS token is missing.")

    tokenizer.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]",
        pair="[BOS] $A [EOS] $B:1 [EOS]:1",
        special_tokens=[
            ("[BOS]", bos_id),
            ("[EOS]", eos_id),
        ],
    )

    return tokenizer


def verify_round_trip(tokenizer, text):
    """Return True when encoding and decoding preserve text exactly."""
    if not isinstance(tokenizer, Tokenizer):
        raise TypeError("tokenizer must be a tokenizers.Tokenizer instance.")

    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded.ids)

    return decoded == text


def _verify_tokenizer(tokenizer, expected_vocab_size):
    """Validate vocabulary, special-token IDs, and representative text."""
    actual_vocab_size = tokenizer.get_vocab_size()

    if actual_vocab_size != expected_vocab_size:
        raise ValueError(
            f"Tokenizer produced {actual_vocab_size} tokens, but the model "
            f"configuration requires {expected_vocab_size}. "
            "Expand the training corpus or select a vocabulary size "
            "supported by the corpus and update the model configuration."
        )

    for expected_id, token in enumerate(SPECIAL_TOKENS):
        actual_id = tokenizer.token_to_id(token)

        if actual_id != expected_id:
            raise RuntimeError(
                f"Incorrect ID for {token}: expected {expected_id}, "
                f"received {actual_id}."
            )

    samples = [
        "Hello! Agron 2.0 is learning English.",
        "def add(a, b):\n    return a + b",
        "const result = items.map(x => x * 2);",
        "E = mc^2; 2 + 2 = 4",
        "HTTPS uses TLS to protect network communication.",
        "Agron understands café, naïve, and Ελληνικά.",
    ]

    for sample in samples:
        if not verify_round_trip(tokenizer, sample):
            raise RuntimeError(
                f"Tokenizer round-trip verification failed: {sample!r}"
            )


def train_tokenizer(
    *,
    min_frequency=DEFAULT_MIN_FREQUENCY,
    config_path=CONFIG_PATH,
    processed_dir=PROCESSED_DIR,
    output_dir=OUTPUT_DIR,
):
    """
    Train and safely save the tokenizer using the configured model vocabulary.

    Existing final artifacts are not replaced unless the new tokenizer
    has passed vocabulary, special-token, and round-trip verification.
    """
    vocab_size = load_vocab_size(config_path)
    training_files = find_training_files(processed_dir)

    print("=" * 60)
    print("             AGRON 2.0 TOKENIZER TRAINING")
    print("=" * 60)

    print(f"\nRequested vocabulary size: {vocab_size:,}")
    print(f"Minimum token frequency:   {min_frequency}")
    print(f"Unique training files:     {len(training_files)}")

    for path in training_files:
        print(f"  - {path}")

    print("\nTraining Byte-Level BPE tokenizer...")

    tokenizer = build_tokenizer(
        training_files,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
    )

    actual_vocab_size = tokenizer.get_vocab_size()

    print(f"\nRequested vocabulary: {vocab_size:,}")
    print(f"Actual vocabulary:    {actual_vocab_size:,}")

    # Do not save a tokenizer that is incompatible with the model config.
    _verify_tokenizer(tokenizer, vocab_size)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = output_dir / "agron_tokenizer.json"
    metadata_path = output_dir / "tokenizer_metadata.json"

    special_token_ids = {
        token: tokenizer.token_to_id(token)
        for token in SPECIAL_TOKENS
    }

    metadata = {
        "model_name": "Agron-2.0",
        "tokenizer_type": "Byte-Level BPE",
        "vocab_size": actual_vocab_size,
        "configured_vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "special_tokens": special_token_ids,
        "training_files": [
            {
                "path": str(path.relative_to(PROJECT_ROOT))
                if path.is_relative_to(PROJECT_ROOT)
                else str(path),
                "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in training_files
        ],
        "tokenizer_file": tokenizer_path.name,
        "model_config_file": str(
            Path(config_path).relative_to(PROJECT_ROOT)
        ) if Path(config_path).is_relative_to(PROJECT_ROOT)
        else str(config_path),
    }

    temporary_paths = []

    try:
        # Write both artifacts to temporary files first.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".json",
            prefix=".agron_tokenizer_",
            dir=output_dir,
            delete=False,
        ) as temporary_file:
            temporary_tokenizer_path = Path(temporary_file.name)

        temporary_paths.append(temporary_tokenizer_path)

        tokenizer.save(str(temporary_tokenizer_path))

        # Validate the serialized tokenizer, not just the in-memory object.
        saved_tokenizer = Tokenizer.from_file(
            str(temporary_tokenizer_path)
        )
        _verify_tokenizer(saved_tokenizer, vocab_size)

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".json",
            prefix=".agron_metadata_",
            dir=output_dir,
            delete=False,
        ) as temporary_file:
            temporary_metadata_path = Path(temporary_file.name)
            json.dump(metadata, temporary_file, indent=4)
            temporary_file.write("\n")

        temporary_paths.append(temporary_metadata_path)

        # Back up existing artifacts before replacing either final file.
        backup_paths = []
        installed_tokenizer = False
        installed_metadata = False
        preserve_backups = False

        try:
            for final_path, prefix in (
                (tokenizer_path, ".agron_tokenizer_backup_"),
                (metadata_path, ".agron_metadata_backup_"),
            ):
                if final_path.exists():
                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        prefix=prefix,
                        dir=output_dir,
                        delete=False,
                    ) as backup_file:
                        backup_path = Path(backup_file.name)

                    backup_paths.append((final_path, backup_path))
                    shutil.copy2(final_path, backup_path)

            # Install the tokenizer first, then its matching metadata.
            os.replace(temporary_tokenizer_path, tokenizer_path)
            installed_tokenizer = True

            os.replace(temporary_metadata_path, metadata_path)
            installed_metadata = True

        except Exception as replacement_error:
            rollback_errors = []

            backup_lookup = {
                final_path: backup_path
                for final_path, backup_path in backup_paths
            }

            # Restore in reverse installation order.
            for final_path, installed in (
                (metadata_path, installed_metadata),
                (tokenizer_path, installed_tokenizer),
            ):
                if not installed:
                    continue

                backup_path = backup_lookup.get(final_path)

                try:
                    if backup_path is not None:
                        os.replace(backup_path, final_path)
                    else:
                        final_path.unlink(missing_ok=True)
                except Exception as rollback_error:
                    rollback_errors.append(
                        f"{final_path}: {rollback_error}"
                    )

            if rollback_errors:
                preserve_backups = True
                details = "; ".join(rollback_errors)
                recovery_files = [
                    str(backup_path)
                    for _, backup_path in backup_paths
                    if backup_path.exists()
                ]
                recovery_details = "; ".join(recovery_files) or "No backup files remain."
                raise RuntimeError(
                    "Tokenizer artifact replacement failed, and rollback "
                    f"was incomplete: {details}. Recovery backups: "
                    f"{recovery_details}"
                ) from replacement_error

            raise

        finally:
            if not preserve_backups:
                for _, backup_path in backup_paths:
                    if backup_path.exists():
                        backup_path.unlink()

    finally:
        for temporary_path in temporary_paths:
            if temporary_path.exists():
                temporary_path.unlink()

    print("\n========== VERIFICATION ==========")
    print("Vocabulary:", saved_tokenizer.get_vocab_size())
    print("Special tokens:", special_token_ids)
    print("Round-trip tests: 6 passed")

    print("\n========== SAVED FILES ==========")
    print(tokenizer_path)
    print(metadata_path)

    print("\nTOKENIZER TRAINING COMPLETE.")


if __name__ == "__main__":
    train_tokenizer()
