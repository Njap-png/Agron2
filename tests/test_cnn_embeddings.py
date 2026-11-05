import pytest
import torch

from core.architectures.cnn.embeddings import CNNTokenEmbedding


def test_embedding_output_shape():
    embedding = CNNTokenEmbedding(100, 32)
    output = embedding(torch.randint(0, 100, (2, 10)))
    assert output.shape == (2, 10, 32)


def test_embedding_uses_scaling():
    embedding = CNNTokenEmbedding(100, 32)
    token_ids = torch.tensor([[1, 2, 3]])
    output = embedding(token_ids)

    expected = embedding.embedding(token_ids) * (32 ** 0.5)
    assert torch.allclose(output, expected)


def test_padding_index():
    embedding = CNNTokenEmbedding(100, 32, padding_idx=0)
    assert torch.all(embedding.embedding.weight[0] == 0)


@pytest.mark.parametrize("vocab_size", [0, -1, True])
def test_invalid_vocab_size(vocab_size):
    with pytest.raises(ValueError):
        CNNTokenEmbedding(vocab_size, 32)


@pytest.mark.parametrize("d_model", [0, -1, True])
def test_invalid_model_dimension(d_model):
    with pytest.raises(ValueError):
        CNNTokenEmbedding(100, d_model)


@pytest.mark.parametrize("padding_idx", [-1, 100, True])
def test_invalid_padding_index(padding_idx):
    with pytest.raises(ValueError):
        CNNTokenEmbedding(100, 32, padding_idx=padding_idx)


def test_invalid_input_rank():
    embedding = CNNTokenEmbedding(100, 32)

    with pytest.raises(ValueError):
        embedding(torch.randint(0, 100, (10,)))


def test_empty_sequence():
    embedding = CNNTokenEmbedding(100, 32)

    with pytest.raises(ValueError):
        embedding(torch.empty((2, 0), dtype=torch.long))


def test_invalid_token_dtype():
    embedding = CNNTokenEmbedding(100, 32)

    with pytest.raises(TypeError):
        embedding(torch.randn(2, 10))


def test_out_of_range_tokens():
    embedding = CNNTokenEmbedding(100, 32)

    with pytest.raises(ValueError):
        embedding(torch.tensor([[1, 100]]))
