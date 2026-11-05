import pytest
import torch

from core.architectures.mamba.embeddings import MambaTokenEmbedding


def test_embedding_output_shape():
    module = MambaTokenEmbedding(vocab_size=100, d_model=16)
    tokens = torch.randint(0, 100, (2, 8))

    output = module(tokens)

    assert output.shape == (2, 8, 16)


def test_embedding_uses_model_dimension_scaling():
    module = MambaTokenEmbedding(vocab_size=100, d_model=16)
    tokens = torch.tensor([[1, 2, 3]])

    output = module(tokens)
    expected = module.embedding(tokens) * (16 ** 0.5)

    torch.testing.assert_close(output, expected)


def test_embedding_supports_int32_token_ids():
    module = MambaTokenEmbedding(vocab_size=100, d_model=16)
    tokens = torch.tensor([[1, 2, 3]], dtype=torch.int32)

    output = module(tokens)

    assert output.shape == (1, 3, 16)


def test_embedding_padding_idx():
    module = MambaTokenEmbedding(
        vocab_size=100,
        d_model=16,
        padding_idx=0,
    )

    tokens = torch.tensor([[0, 1, 2]])
    output = module(tokens)

    assert torch.count_nonzero(output[:, 0, :]) == 0


def test_embedding_rejects_invalid_vocab_size():
    with pytest.raises(ValueError, match="vocab_size must be positive"):
        MambaTokenEmbedding(vocab_size=0, d_model=16)


def test_embedding_rejects_invalid_model_dimension():
    with pytest.raises(ValueError, match="d_model must be positive"):
        MambaTokenEmbedding(vocab_size=100, d_model=0)


def test_embedding_rejects_invalid_padding_index():
    with pytest.raises(ValueError, match="padding_idx"):
        MambaTokenEmbedding(
            vocab_size=100,
            d_model=16,
            padding_idx=100,
        )


def test_embedding_rejects_wrong_token_rank():
    module = MambaTokenEmbedding(vocab_size=100, d_model=16)

    with pytest.raises(ValueError, match="token_ids must have shape"):
        module(torch.tensor([1, 2, 3]))


def test_embedding_rejects_empty_sequence():
    module = MambaTokenEmbedding(vocab_size=100, d_model=16)

    with pytest.raises(ValueError, match="Input sequence cannot be empty"):
        module(torch.empty(2, 0, dtype=torch.long))


def test_embedding_rejects_floating_point_token_ids():
    module = MambaTokenEmbedding(vocab_size=100, d_model=16)

    with pytest.raises(TypeError, match="int32 or int64"):
        module(torch.tensor([[1.0, 2.0]]))


def test_embedding_rejects_negative_token_ids():
    module = MambaTokenEmbedding(vocab_size=100, d_model=16)

    with pytest.raises(ValueError, match="outside the vocabulary"):
        module(torch.tensor([[-1, 2]]))


def test_embedding_rejects_out_of_range_token_ids():
    module = MambaTokenEmbedding(vocab_size=100, d_model=16)

    with pytest.raises(ValueError, match="outside the vocabulary"):
        module(torch.tensor([[1, 100]]))


def test_embedding_propagates_gradients():
    module = MambaTokenEmbedding(vocab_size=100, d_model=16)
    tokens = torch.tensor([[1, 2, 3]])

    output = module(tokens)
    output.sum().backward()

    assert module.embedding.weight.grad is not None
    assert torch.isfinite(module.embedding.weight.grad).all()
