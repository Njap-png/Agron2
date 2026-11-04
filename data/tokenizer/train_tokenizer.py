import json
from pathlib import Path

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

TOKENIZER_PATH = OUTPUT_DIR / "agron_tokenizer.json"
METADATA_PATH = OUTPUT_DIR / "tokenizer_metadata.json"

VOCAB_SIZE = 8192

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
]


def find_training_files():
    """Find all non-empty text files inside data/raw."""
    files = sorted(RAW_DIR.rglob("*.txt"))

    valid_files = [
        path for path in files
        if path.is_file() and path.stat().st_size > 0
    ]

    if not valid_files:
        raise FileNotFoundError(
            f"No non-empty .txt training files found in: {RAW_DIR}\n"
            "Add text files to data/raw before training the tokenizer."
        )

    return valid_files


def train_tokenizer():
    print("=" * 55)
    print("          AGRON 2.0 TOKENIZER TRAINING")
    print("=" * 55)

    training_files = find_training_files()

    print(f"\nTraining files found: {len(training_files)}")

    for path in training_files:
        print(f"  - {path.relative_to(PROJECT_ROOT)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Create a new Byte-Level BPE tokenizer.
    tokenizer = Tokenizer(
        models.BPE(unk_token="[UNK]")
    )

    # Preserve text characters and use byte-level encoding.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = decoders.ByteLevel()

    # Train the tokenizer from our own text files.
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train(
        files=[str(path) for path in training_files],
        trainer=trainer,
    )

    # Add BOS and EOS around each encoded text.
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

    actual_vocab_size = tokenizer.get_vocab_size()

    print(f"\nRequested vocabulary: {VOCAB_SIZE}")
    print(f"Actual vocabulary:    {actual_vocab_size}")

    if actual_vocab_size != VOCAB_SIZE:
        raise RuntimeError(
            f"Tokenizer produced {actual_vocab_size} tokens, "
            f"but Agron requires exactly {VOCAB_SIZE}.\n"
            "The training corpus may be too small. Add more diverse "
            "text and run this script again."
        )

    # Verify every special token.
    special_token_ids = {}

    for token in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(token)

        if token_id is None:
            raise RuntimeError(f"Missing special token: {token}")

        special_token_ids[token] = token_id

    # Save tokenizer.
    tokenizer.save(str(TOKENIZER_PATH))

    # Save metadata.
    metadata = {
        "model_name": "Agron-2.0",
        "tokenizer_type": "Byte-Level BPE",
        "vocab_size": actual_vocab_size,
        "special_tokens": special_token_ids,
        "training_files": [
            str(path.relative_to(PROJECT_ROOT))
            for path in training_files
        ],
        "tokenizer_file": str(
            TOKENIZER_PATH.relative_to(PROJECT_ROOT)
        ),
    }

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    # Reload and test the saved tokenizer.
    test_tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    test_text = (
        "Hello! Agron 2.0 can learn English, mathematics, "
        "programming, and cybersecurity. "
        "print('Hello, world!')"
    )

    encoded = test_tokenizer.encode(test_text)
    decoded = test_tokenizer.decode(encoded.ids)

    print("\n========== TOKENIZER TEST ==========")
    print("Original text:", test_text)
    print("Token IDs:", encoded.ids)
    print("Decoded text:", decoded)
    print("Vocabulary size:", test_tokenizer.get_vocab_size())

    print("\n========== SAVED FILES ==========")
    print(TOKENIZER_PATH)
    print(METADATA_PATH)

    print("\nTOKENIZER TRAINING AND TESTING COMPLETE.")


if __name__ == "__main__":
    train_tokenizer()
