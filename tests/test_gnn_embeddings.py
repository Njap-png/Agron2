import pytest
import torch

from core.architectures.gnn.embeddings import GNNNodeEmbedding


def test_embedding_output_shape():
    embedding = GNNNodeEmbedding(100, 32)
    node_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])

    output = embedding(node_ids)

    assert output.shape == (2, 3, 32)


def test_embedding_scaling():
    embedding = GNNNodeEmbedding(20, 16)

    output = embedding(torch.tensor([1]))

    expected = embedding.embedding(torch.tensor([1])) * 4.0

    assert torch.allclose(output, expected)


@pytest.mark.parametrize(
    "num_embeddings, embedding_dimension",
    [
        (0, 16),
        (-1, 16),
        (20, 0),
        (20, -4),
        (True, 16),
        (20, True),
    ],
)
def test_invalid_dimensions(num_embeddings, embedding_dimension):
    with pytest.raises(ValueError):
        GNNNodeEmbedding(num_embeddings, embedding_dimension)


def test_invalid_padding_index():
    with pytest.raises(ValueError):
        GNNNodeEmbedding(10, 16, padding_idx=10)


def test_non_integer_padding_index():
    with pytest.raises(TypeError):
        GNNNodeEmbedding(10, 16, padding_idx=1.5)


def test_invalid_input_type():
    embedding = GNNNodeEmbedding(20, 16)

    with pytest.raises(TypeError):
        embedding([[1, 2, 3]])


def test_invalid_input_rank():
    embedding = GNNNodeEmbedding(20, 16)

    with pytest.raises(ValueError):
        embedding(torch.tensor(1))


def test_empty_input():
    embedding = GNNNodeEmbedding(20, 16)

    with pytest.raises(ValueError):
        embedding(torch.empty((0, 3), dtype=torch.long))


def test_invalid_input_dtype():
    embedding = GNNNodeEmbedding(20, 16)

    with pytest.raises(TypeError):
        embedding(torch.tensor([1.0, 2.0]))


@pytest.mark.parametrize(
    "node_ids",
    [
        torch.tensor([-1, 2]),
        torch.tensor([1, 20]),
    ],
)
def test_out_of_range_node_ids(node_ids):
    embedding = GNNNodeEmbedding(20, 16)

    with pytest.raises(ValueError):
        embedding(node_ids)


def test_gradient_flow():
    embedding = GNNNodeEmbedding(20, 16)
    node_ids = torch.tensor([[1, 2, 3]])

    output = embedding(node_ids)
    output.sum().backward()

    assert embedding.embedding.weight.grad is not None
    assert torch.count_nonzero(
        embedding.embedding.weight.grad
    ).item() > 0


def test_padding_embedding():
    embedding = GNNNodeEmbedding(20, 16, padding_idx=0)

    output = embedding(torch.tensor([0, 1]))

    assert torch.count_nonzero(output[0]).item() == 0


def test_repeated_node_ids():
    embedding = GNNNodeEmbedding(20, 16)
    node_ids = torch.tensor([3, 3, 3])

    output = embedding(node_ids)

    assert torch.equal(output[0], output[1])
    assert torch.equal(output[1], output[2])
