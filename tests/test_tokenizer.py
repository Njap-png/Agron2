import json

import pytest
from tokenizers import Tokenizer

from data.tokenizer.train_tokenizer import (
    SPECIAL_TOKENS,
    build_tokenizer,
    find_training_files,
    load_vocab_size,
    verify_round_trip,
)


def write_corpus(directory, files):
    directory.mkdir(parents=True, exist_ok=True)

    for name, content in files.items():
        (directory / name).write_text(content, encoding="utf-8")


def test_find_training_files_uses_processed_directory(tmp_path):
    processed = tmp_path / "processed"
    write_corpus(
        processed,
        {
            "english.txt": "Hello world",
            "python.txt": "def add(a, b): return a + b",
        },
    )

    files = find_training_files(processed)

    assert len(files) == 2
    assert all(path.parent == processed for path in files)


def test_find_training_files_excludes_empty_files(tmp_path):
    processed = tmp_path / "processed"
    write_corpus(
        processed,
        {
            "english.txt": "Hello world",
            "empty.txt": "",
        },
    )

    files = find_training_files(processed)

    assert [path.name for path in files] == ["english.txt"]


def test_find_training_files_removes_identical_content(tmp_path):
    processed = tmp_path / "processed"
    write_corpus(
        processed,
        {
            "python.txt": "def add(a, b): return a + b",
            "python_copy.txt": "def add(a, b): return a + b",
            "english.txt": "Hello world",
        },
    )

    files = find_training_files(processed)

    assert len(files) == 2
    assert len({path.read_bytes() for path in files}) == 2


def test_find_training_files_rejects_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_training_files(tmp_path / "missing")


def test_find_training_files_rejects_empty_corpus(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()

    with pytest.raises(FileNotFoundError):
        find_training_files(processed)


def test_load_vocab_size_reads_model_configuration(tmp_path):
    config_path = tmp_path / "model_config.json"
    config_path.write_text(
        json.dumps({"vocab_size": 16384}),
        encoding="utf-8",
    )

    assert load_vocab_size(config_path) == 16384


@pytest.mark.parametrize(
    "invalid_size",
    [0, -1, 2.5, "8192", None, True],
)
def test_load_vocab_size_rejects_invalid_values(tmp_path, invalid_size):
    config_path = tmp_path / "model_config.json"
    config_path.write_text(
        json.dumps({"vocab_size": invalid_size}),
        encoding="utf-8",
    )

    with pytest.raises((TypeError, ValueError)):
        load_vocab_size(config_path)


def test_load_vocab_size_rejects_missing_configuration(tmp_path):
    config_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_vocab_size(config_path)


def test_load_vocab_size_rejects_missing_vocab_size(tmp_path):
    config_path = tmp_path / "model_config.json"
    config_path.write_text(
        json.dumps({"model_name": "Agron-2.0"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_vocab_size(config_path)


def test_build_tokenizer_preserves_special_token_ids(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        ("Agron learns English programming mathematics. " * 100),
        encoding="utf-8",
    )

    tokenizer = build_tokenizer(
        [corpus],
        vocab_size=512,
        min_frequency=2,
    )

    assert isinstance(tokenizer, Tokenizer)

    for expected_id, token in enumerate(SPECIAL_TOKENS):
        assert tokenizer.token_to_id(token) == expected_id


def test_build_tokenizer_adds_bos_and_eos(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        ("Agron learns English programming mathematics. " * 100),
        encoding="utf-8",
    )

    tokenizer = build_tokenizer(
        [corpus],
        vocab_size=512,
        min_frequency=2,
    )

    encoded = tokenizer.encode("Hello Agron")

    assert encoded.ids[0] == tokenizer.token_to_id("[BOS]")
    assert encoded.ids[-1] == tokenizer.token_to_id("[EOS]")


@pytest.mark.parametrize(
    "sample",
    [
        "Hello! Agron 2.0 is learning English.",
        "def add(a, b):\n    return a + b",
        "const result = items.map(x => x * 2);",
        "E = mc^2; 2 + 2 = 4",
        "HTTPS uses TLS to protect network communication.",
        "Agron understands café, naïve, and Ελληνικά.",
    ],
)
def test_tokenizer_round_trip_preserves_text(tmp_path, sample):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        (sample + "\n") * 100,
        encoding="utf-8",
    )

    tokenizer = build_tokenizer(
        [corpus],
        vocab_size=512,
        min_frequency=2,
    )

    assert verify_round_trip(tokenizer, sample) is True


def test_verify_round_trip_rejects_non_tokenizer():
    with pytest.raises(TypeError):
        verify_round_trip(object(), "Hello Agron")


def test_build_tokenizer_rejects_empty_training_files(tmp_path):
    corpus = tmp_path / "empty.txt"
    corpus.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        build_tokenizer([corpus], vocab_size=512)


def test_build_tokenizer_rejects_invalid_vocabulary_size(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Agron language model " * 100, encoding="utf-8")

    with pytest.raises(ValueError):
        build_tokenizer([corpus], vocab_size=0)


def test_build_tokenizer_rejects_missing_training_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_tokenizer([tmp_path / "missing.txt"], vocab_size=512)


def test_train_tokenizer_saves_verified_artifacts(tmp_path):
    from data.tokenizer.train_tokenizer import train_tokenizer

    processed = tmp_path / "processed"
    output = tmp_path / "output"
    config = tmp_path / "model_config.json"

    write_corpus(
        processed,
        {
            "english.txt": ("Hello world Agron language model. " * 100),
            "python.txt": ("def add(a, b): return a + b\\n" * 100),
        },
    )

    config.write_text(
        json.dumps({"vocab_size": 300}),
        encoding="utf-8",
    )

    train_tokenizer(
        config_path=config,
        processed_dir=processed,
        output_dir=output,
    )

    tokenizer_path = output / "agron_tokenizer.json"
    metadata_path = output / "tokenizer_metadata.json"

    assert tokenizer_path.is_file()
    assert metadata_path.is_file()

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert tokenizer.get_vocab_size() == 300
    assert metadata["vocab_size"] == 300
    assert metadata["configured_vocab_size"] == 300
    assert len(metadata["training_files"]) == 2
    assert tokenizer.decode(tokenizer.encode("caf? ????????").ids) == "caf? ????????"


def test_train_tokenizer_rejects_unachievable_vocabulary_without_saving(
    tmp_path,
):
    from data.tokenizer.train_tokenizer import train_tokenizer

    processed = tmp_path / "processed"
    output = tmp_path / "output"
    config = tmp_path / "model_config.json"

    write_corpus(
        processed,
        {"english.txt": "Hello world. " * 10},
    )

    config.write_text(
        json.dumps({"vocab_size": 8192}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="model configuration requires"):
        train_tokenizer(
            config_path=config,
            processed_dir=processed,
            output_dir=output,
        )

    assert not (output / "agron_tokenizer.json").exists()
    assert not (output / "tokenizer_metadata.json").exists()


def test_train_tokenizer_preserves_existing_artifacts_on_verification_failure(
    tmp_path,
):
    from data.tokenizer.train_tokenizer import train_tokenizer

    processed = tmp_path / "processed"
    output = tmp_path / "output"
    config = tmp_path / "model_config.json"

    write_corpus(
        processed,
        {"english.txt": "Hello world. " * 10},
    )

    output.mkdir()
    tokenizer_path = output / "agron_tokenizer.json"
    metadata_path = output / "tokenizer_metadata.json"

    original_tokenizer = b"original tokenizer artifact"
    original_metadata = b"original metadata artifact"

    tokenizer_path.write_bytes(original_tokenizer)
    metadata_path.write_bytes(original_metadata)

    config.write_text(
        json.dumps({"vocab_size": 8192}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="model configuration requires"):
        train_tokenizer(
            config_path=config,
            processed_dir=processed,
            output_dir=output,
        )

    assert tokenizer_path.read_bytes() == original_tokenizer
    assert metadata_path.read_bytes() == original_metadata


def test_train_tokenizer_rolls_back_when_second_replacement_fails(
    tmp_path,
    monkeypatch,
):
    import data.tokenizer.train_tokenizer as tokenizer_module

    processed = tmp_path / "processed"
    output = tmp_path / "output"
    config = tmp_path / "model_config.json"

    write_corpus(
        processed,
        {
            "english.txt": "Hello world Agron language model. " * 100,
            "python.txt": "def add(a, b): return a + b\\n" * 100,
        },
    )

    config.write_text(
        json.dumps({"vocab_size": 300}),
        encoding="utf-8",
    )

    output.mkdir()
    tokenizer_path = output / "agron_tokenizer.json"
    metadata_path = output / "tokenizer_metadata.json"

    original_tokenizer = b"previous tokenizer"
    original_metadata = b"previous metadata"

    tokenizer_path.write_bytes(original_tokenizer)
    metadata_path.write_bytes(original_metadata)

    real_replace = tokenizer_module.os.replace
    replace_calls = 0

    def fail_second_replace(source, destination):
        nonlocal replace_calls
        replace_calls += 1

        if replace_calls == 2:
            raise OSError("Simulated metadata replacement failure.")

        return real_replace(source, destination)

    monkeypatch.setattr(tokenizer_module.os, "replace", fail_second_replace)

    with pytest.raises(OSError, match="Simulated metadata replacement failure"):
        tokenizer_module.train_tokenizer(
            config_path=config,
            processed_dir=processed,
            output_dir=output,
        )

    assert tokenizer_path.read_bytes() == original_tokenizer
    assert metadata_path.read_bytes() == original_metadata

def test_train_tokenizer_preserves_backups_when_rollback_fails(
    tmp_path,
    monkeypatch,
):
    import data.tokenizer.train_tokenizer as tokenizer_module

    processed = tmp_path / "processed"
    output = tmp_path / "output"
    config = tmp_path / "model_config.json"

    write_corpus(
        processed,
        {
            "english.txt": "Hello world Agron language model. " * 100,
            "python.txt": "def add(a, b): return a + b\\n" * 100,
        },
    )

    config.write_text(
        json.dumps({"vocab_size": 300}),
        encoding="utf-8",
    )

    output.mkdir()
    tokenizer_path = output / "agron_tokenizer.json"
    metadata_path = output / "tokenizer_metadata.json"

    original_tokenizer = b"previous tokenizer"
    original_metadata = b"previous metadata"

    tokenizer_path.write_bytes(original_tokenizer)
    metadata_path.write_bytes(original_metadata)

    real_replace = tokenizer_module.os.replace
    replace_calls = 0

    def fail_install_and_rollback(source, destination):
        nonlocal replace_calls
        replace_calls += 1

        if replace_calls in (2, 3):
            raise OSError("Simulated replacement and rollback failure.")

        return real_replace(source, destination)

    monkeypatch.setattr(
        tokenizer_module.os,
        "replace",
        fail_install_and_rollback,
    )

    with pytest.raises(
        RuntimeError,
        match="rollback was incomplete",
    ) as error:
        tokenizer_module.train_tokenizer(
            config_path=config,
            processed_dir=processed,
            output_dir=output,
        )

    tokenizer_backups = list(
        output.glob(".agron_tokenizer_backup_*")
    )
    metadata_backups = list(
        output.glob(".agron_metadata_backup_*")
    )

    assert tokenizer_backups
    assert metadata_backups
    assert any(
        backup.read_bytes() == original_tokenizer
        for backup in tokenizer_backups
    )
    assert any(
        backup.read_bytes() == original_metadata
        for backup in metadata_backups
    )
    assert all(
        str(backup) in str(error.value)
        for backup in tokenizer_backups + metadata_backups
    )
    assert metadata_path.read_bytes() == original_metadata

