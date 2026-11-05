import pytest
import torch

from core.architectures.gnn.convolution import GraphConvolution


def test_output_shape():
    layer = GraphConvolution(8, 16)
    features = torch.randn(5, 8)
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]])

    output = layer(features, edges)

    assert output.shape == (5, 16)


def test_self_loops_preserve_isolated_nodes():
    layer = GraphConvolution(4, 4, bias=False)
    features = torch.randn(3, 4)
    edges = torch.empty((2, 0), dtype=torch.long)

    output = layer(features, edges)

    expected = layer.linear(features)

    assert torch.allclose(output, expected)


def test_neighbor_mean_aggregation():
    layer = GraphConvolution(1, 1, bias=False)

    with torch.no_grad():
        layer.linear.weight.fill_(1.0)

    features = torch.tensor([[2.0], [4.0], [8.0]])
    edges = torch.tensor([[0], [1]])

    output = layer(features, edges)

    assert torch.allclose(output[0], torch.tensor([2.0]))
    assert torch.allclose(output[1], torch.tensor([3.0]))
    assert torch.allclose(output[2], torch.tensor([8.0]))


def test_multiple_neighbors_are_averaged():
    layer = GraphConvolution(1, 1, bias=False)

    with torch.no_grad():
        layer.linear.weight.fill_(1.0)

    features = torch.tensor([[2.0], [4.0], [6.0]])
    edges = torch.tensor([[0, 1], [2, 2]])

    output = layer(features, edges)

    assert torch.allclose(output[2], torch.tensor([4.0]))


def test_directed_edges():
    layer = GraphConvolution(1, 1, bias=False)

    with torch.no_grad():
        layer.linear.weight.fill_(1.0)

    features = torch.tensor([[2.0], [6.0]])
    edges = torch.tensor([[0], [1]])

    output = layer(features, edges)

    assert torch.allclose(output[0], torch.tensor([2.0]))
    assert torch.allclose(output[1], torch.tensor([4.0]))


def test_empty_edge_index():
    layer = GraphConvolution(4, 8)
    features = torch.randn(3, 4)
    edges = torch.empty((2, 0), dtype=torch.long)

    output = layer(features, edges)

    assert output.shape == (3, 8)
    assert torch.isfinite(output).all()


def test_gradient_flow():
    layer = GraphConvolution(4, 8)
    features = torch.randn(3, 4, requires_grad=True)
    edges = torch.tensor([[0, 1], [1, 2]])

    output = layer(features, edges)
    output.sum().backward()

    assert features.grad is not None
    assert layer.linear.weight.grad is not None
    assert torch.count_nonzero(layer.linear.weight.grad).item() > 0


@pytest.mark.parametrize(
    "input_dimension, output_dimension",
    [
        (0, 8),
        (-1, 8),
        (8, 0),
        (8, -1),
    ],
)
def test_invalid_dimensions(input_dimension, output_dimension):
    with pytest.raises(ValueError):
        GraphConvolution(input_dimension, output_dimension)


@pytest.mark.parametrize(
    "input_dimension, output_dimension",
    [
        (True, 8),
        (8, True),
        (8.5, 8),
        (8, 8.5),
    ],
)
def test_non_integer_dimensions(input_dimension, output_dimension):
    with pytest.raises(TypeError):
        GraphConvolution(input_dimension, output_dimension)


def test_invalid_bias_type():
    with pytest.raises(TypeError):
        GraphConvolution(4, 8, bias=1)


def test_invalid_node_features_type():
    layer = GraphConvolution(4, 8)
    edges = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(TypeError):
        layer([[1.0, 2.0, 3.0, 4.0]], edges)


def test_invalid_edge_index_type():
    layer = GraphConvolution(4, 8)
    features = torch.randn(3, 4)

    with pytest.raises(TypeError):
        layer(features, [[0], [1]])


def test_invalid_node_features_rank():
    layer = GraphConvolution(4, 8)
    edges = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(ValueError):
        layer(torch.randn(4), edges)


def test_empty_node_features():
    layer = GraphConvolution(4, 8)
    edges = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(ValueError):
        layer(torch.empty((0, 4)), edges)


def test_invalid_feature_dimension():
    layer = GraphConvolution(4, 8)
    features = torch.randn(3, 5)
    edges = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(ValueError):
        layer(features, edges)


def test_integer_node_features():
    layer = GraphConvolution(4, 8)
    features = torch.ones((3, 4), dtype=torch.long)
    edges = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(TypeError):
        layer(features, edges)


@pytest.mark.parametrize(
    "edges",
    [
        torch.tensor([0, 1]),
        torch.tensor([[0, 1, 2]]),
        torch.tensor([[0], [1], [2]]),
    ],
)
def test_invalid_edge_index_shape(edges):
    layer = GraphConvolution(4, 8)
    features = torch.randn(3, 4)

    with pytest.raises(ValueError):
        layer(features, edges)


def test_invalid_edge_index_dtype():
    layer = GraphConvolution(4, 8)
    features = torch.randn(3, 4)
    edges = torch.tensor([[0.0], [1.0]])

    with pytest.raises(TypeError):
        layer(features, edges)


@pytest.mark.parametrize(
    "edges",
    [
        torch.tensor([[-1], [1]]),
        torch.tensor([[0], [3]]),
    ],
)
def test_out_of_range_edges(edges):
    layer = GraphConvolution(4, 8)
    features = torch.randn(3, 4)

    with pytest.raises(ValueError):
        layer(features, edges)


def test_duplicate_edges_are_counted():
    layer = GraphConvolution(1, 1, bias=False)

    with torch.no_grad():
        layer.linear.weight.fill_(1.0)

    features = torch.tensor([[2.0], [8.0]])
    edges = torch.tensor([[0, 0], [1, 1]])

    output = layer(features, edges)

    assert torch.allclose(output[1], torch.tensor([4.0]))


def test_bias_is_applied():
    layer = GraphConvolution(2, 2, bias=True)

    with torch.no_grad():
        layer.linear.weight.zero_()
        layer.linear.bias.fill_(3.0)

    features = torch.randn(2, 2)
    edges = torch.empty((2, 0), dtype=torch.long)

    output = layer(features, edges)

    assert torch.allclose(output, torch.full((2, 2), 3.0))
