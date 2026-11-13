import json

import pytest
import torch

from core.tokenization import AgronTokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return AgronTokenizer()


def test_loads_production_tokenizer(tokenizer):
    assert tokenizer.get_vocab_size() == 8192
    assert tokenizer.pad_token_id == 0
    assert tokenizer.unk_token_id == 1
    assert tokenizer.bos_token_id == 2
    assert tokenizer.eos_token_id == 3


@pytest.mark.parametrize(
    "text",
    [
        "Hello Agron 2.0!",
        "def add(a, b):\n    return a + b",
        "const result = items.map(x => x * 2);",
        "E = mc^2; 2 + 2 = 4",
        "HTTPS uses TLS to protect network communication.",
        "Unicode: café, naïve, Ελληνικά, 中文.",
        "",
    ],
)
def test_encode_decode_round_trip(tokenizer, text):
    token_ids = tokenizer.encode(text)

    assert token_ids[0] == tokenizer.bos_token_id
    assert token_ids[-1] == tokenizer.eos_token_id
    assert tokenizer.decode(token_ids) == text


def test_encoding_without_special_tokens(tokenizer):
    text = "Agron 2.0"
    token_ids = tokenizer.encode(text, add_special_tokens=False)

    assert tokenizer.bos_token_id not in token_ids
    assert tokenizer.eos_token_id not in token_ids
    assert tokenizer.decode(token_ids) == text


def test_encode_returns_pytorch_tensor(tokenizer):
    result = tokenizer.encode("Hello", return_tensors="pt")

    assert isinstance(result, torch.Tensor)
    assert result.dtype == torch.long
    assert result.ndim == 2
    assert result.shape[0] == 1


def test_encode_batch_returns_padded_tensors_and_masks(tokenizer):
    texts = ["Hello", "Hello Agron 2.0!"]
    result = tokenizer.encode_batch(texts)

    assert set(result) == {"input_ids", "attention_mask"}
    assert result["input_ids"].dtype == torch.long
    assert result["attention_mask"].dtype == torch.long
    assert result["input_ids"].shape == result["attention_mask"].shape
    assert result["input_ids"].shape[0] == 2

    for row, mask in zip(
        result["input_ids"],
        result["attention_mask"],
    ):
        valid_length = int(mask.sum().item())
        assert torch.all(mask[:valid_length] == 1)
        assert torch.all(mask[valid_length:] == 0)
        assert torch.all(
            row[valid_length:] == tokenizer.pad_token_id
        )


def test_batch_encoding_and_decoding_preserve_text(tokenizer):
    texts = ["Hello", "Python programming", "E = mc^2"]

    encoded = tokenizer.encode_batch(texts)
    decoded = tokenizer.decode_batch(encoded["input_ids"])

    assert decoded == texts


def test_batch_encoding_without_padding_returns_lists(tokenizer):
    texts = ["Hello", "A longer Agron 2.0 sentence."]
    result = tokenizer.encode_batch(
        texts,
        padding=False,
        return_tensors=None,
    )

    assert isinstance(result["input_ids"], list)
    assert isinstance(result["attention_mask"], list)
    assert len(result["input_ids"]) == 2
    assert len(result["input_ids"][0]) != len(result["input_ids"][1])


def test_batch_encoding_rejects_unequal_tensor_sequences_without_padding(
    tokenizer,
):
    with pytest.raises(ValueError, match="Unequal sequence lengths"):
        tokenizer.encode_batch(
            ["Hello", "A longer sentence"],
            padding=False,
        )


def test_decode_accepts_one_dimensional_tensor(tokenizer):
    original = "Agron tokenizer test"
    token_ids = tokenizer.encode(original)
    tensor = torch.tensor(token_ids, dtype=torch.long)

    assert tokenizer.decode(tensor) == original


def test_decode_batch_accepts_two_dimensional_tensor(tokenizer):
    texts = ["Hello", "Agron 2.0"]
    encoded = tokenizer.encode_batch(texts)

    assert tokenizer.decode_batch(encoded["input_ids"]) == texts


@pytest.mark.parametrize("value", [None, 42, ["not", "text"]])
def test_encode_rejects_non_string_input(tokenizer, value):
    with pytest.raises(TypeError, match="string"):
        tokenizer.encode(value)


@pytest.mark.parametrize("value", [1, "yes", None])
def test_encode_rejects_invalid_special_token_option(tokenizer, value):
    with pytest.raises(TypeError, match="add_special_tokens"):
        tokenizer.encode("Hello", add_special_tokens=value)


@pytest.mark.parametrize("value", ["numpy", "list", True])
def test_encode_rejects_unsupported_tensor_format(tokenizer, value):
    with pytest.raises(ValueError, match="return_tensors"):
        tokenizer.encode("Hello", return_tensors=value)


@pytest.mark.parametrize(
    "token_ids, error",
    [
        ([-1], ValueError),
        ([8192], ValueError),
        ([True], TypeError),
        ([1.5], TypeError),
        ("123", TypeError),
    ],
)
def test_decode_rejects_invalid_token_ids(tokenizer, token_ids, error):
    with pytest.raises(error):
        tokenizer.decode(token_ids)


def test_decode_rejects_two_dimensional_single_sequence(tokenizer):
    with pytest.raises(ValueError, match="one-dimensional"):
        tokenizer.decode(torch.tensor([[2, 3]]))


def test_decode_batch_rejects_one_dimensional_tensor(tokenizer):
    with pytest.raises(ValueError, match="batch token IDs"):
        tokenizer.decode_batch(torch.tensor([2, 3]))


def test_encode_rejects_sequences_exceeding_context_length(tokenizer):
    text = "hello " * tokenizer.context_length

    with pytest.raises(ValueError, match="context length"):
        tokenizer.encode(text)


def test_encode_batch_rejects_sequences_exceeding_context_length(tokenizer):
    text = "hello " * tokenizer.context_length

    with pytest.raises(ValueError, match="context length"):
        tokenizer.encode_batch([text])


def test_encode_batch_rejects_empty_batch(tokenizer):
    with pytest.raises(ValueError, match="non-empty"):
        tokenizer.encode_batch([])


def test_encode_batch_rejects_non_string_items(tokenizer):
    with pytest.raises(TypeError, match="string"):
        tokenizer.encode_batch(["Hello", 123])


def test_constructor_rejects_missing_tokenizer_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        AgronTokenizer(
            tokenizer_path=tmp_path / "missing.json",
        )


def test_constructor_rejects_mismatched_model_vocabulary(
    tokenizer,
    tmp_path,
):
    config = dict(tokenizer.model_config)
    config["vocab_size"] = tokenizer.vocab_size - 1

    config_path = tmp_path / "model_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match"):
        AgronTokenizer(
            tokenizer_path=tokenizer.tokenizer_path,
            metadata_path=tokenizer.metadata_path,
            config_path=config_path,
        )


def test_constructor_rejects_invalid_special_token_metadata(
    tokenizer,
    tmp_path,
):
    metadata = dict(tokenizer.metadata)
    metadata["special_tokens"] = dict(metadata["special_tokens"])
    metadata["special_tokens"]["[BOS]"] = 99

    metadata_path = tmp_path / "tokenizer_metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="special-token IDs"):
        AgronTokenizer(
            tokenizer_path=tokenizer.tokenizer_path,
            metadata_path=metadata_path,
            config_path=tokenizer.config_path,
        )
