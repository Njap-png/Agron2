import pytest
import torch

from core.architectures.gnn.attention import GraphAttention


def test_multi_head_output_shape():
    layer = GraphAttention(8, 16, num_heads=4)
    features = torch.randn(5, 8)
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]])

    output = layer(features, edges)

    assert output.shape == (5, 64)


def test_attention_head_averaging_shape():
    layer = GraphAttention(8, 16, num_heads=4, concat=False)
    features = torch.randn(5, 8)
    edges = torch.tensor([[0, 1], [1, 2]])

    output = layer(features, edges)

    assert output.shape == (5, 16)


def test_single_attention_head():
    layer = GraphAttention(8, 16, num_heads=1)
    features = torch.randn(3, 8)
    edges = torch.tensor([[0], [1]])

    output = layer(features, edges)

    assert output.shape == (3, 16)


def test_empty_graph_edges():
    layer = GraphAttention(8, 16)
    features = torch.randn(4, 8)
    edges = torch.empty((2, 0), dtype=torch.long)

    output = layer(features, edges)

    assert output.shape == (4, 64)
    assert torch.isfinite(output).all()


def test_isolated_nodes():
    layer = GraphAttention(8, 16)
    features = torch.randn(3, 8)
    edges = torch.empty((2, 0), dtype=torch.long)

    output = layer(features, edges)

    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output).item() > 0


def test_output_is_finite():
    layer = GraphAttention(8, 16, num_heads=4)
    features = torch.randn(10, 8)
    edges = torch.randint(0, 10, (2, 30))

    output = layer(features, edges)

    assert torch.isfinite(output).all()


def test_gradient_flow():
    layer = GraphAttention(8, 16, num_heads=4)
    features = torch.randn(5, 8, requires_grad=True)
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]])

    output = layer(features, edges)
    output.sum().backward()

    assert features.grad is not None
    assert layer.projection.weight.grad is not None
    assert layer.attention_source.grad is not None
    assert layer.attention_target.grad is not None

    assert torch.count_nonzero(
        layer.attention_source.grad
    ).item() > 0

    assert torch.count_nonzero(
        layer.attention_target.grad
    ).item() > 0


def test_attention_without_bias():
    layer = GraphAttention(4, 4, num_heads=2, bias=False)

    assert layer.bias is None


def test_attention_with_bias():
    layer = GraphAttention(4, 4, num_heads=2, bias=True)

    assert layer.bias is not None


def test_invalid_dimensions():
    for dimensions in [
        (0, 8, 2),
        (8, 0, 2),
        (8, 8, 0),
        (-1, 8, 2),
        (8, -1, 2),
        (8, 8, -1),
    ]:
        with pytest.raises(ValueError):
            GraphAttention(*dimensions)


def test_non_integer_dimensions():
    for dimensions in [
        (True, 8, 2),
        (8, True, 2),
        (8, 8, True),
        (8.5, 8, 2),
    ]:
        with pytest.raises(TypeError):
            GraphAttention(*dimensions)


@pytest.mark.parametrize("dropout", [-0.1, 1.0, 1.5])
def test_invalid_dropout_range(dropout):
    with pytest.raises(ValueError):
        GraphAttention(8, 8, dropout=dropout)


def test_invalid_dropout_type():
    with pytest.raises(TypeError):
        GraphAttention(8, 8, dropout="0.1")


def test_invalid_negative_slope():
    with pytest.raises(ValueError):
        GraphAttention(8, 8, negative_slope=-0.1)


def test_invalid_concat_type():
    with pytest.raises(TypeError):
        GraphAttention(8, 8, concat=1)


def test_invalid_bias_type():
    with pytest.raises(TypeError):
        GraphAttention(8, 8, bias=1)


def test_invalid_node_features_type():
    layer = GraphAttention(4, 8)
    edges = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(TypeError):
        layer([[1.0, 2.0, 3.0, 4.0]], edges)


def test_invalid_edge_index_type():
    layer = GraphAttention(4, 8)
    features = torch.randn(3, 4)

    with pytest.raises(TypeError):
        layer(features, [[0], [1]])


def test_invalid_node_features_rank():
    layer = GraphAttention(4, 8)
    edges = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(ValueError):
        layer(torch.randn(4), edges)


def test_empty_node_features():
    layer = GraphAttention(4, 8)
    edges = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(ValueError):
        layer(torch.empty((0, 4)), edges)


def test_invalid_feature_dimension():
    layer = GraphAttention(4, 8)
    features = torch.randn(3, 5)
    edges = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(ValueError):
        layer(features, edges)


def test_integer_node_features():
    layer = GraphAttention(4, 8)
    features = torch.ones((3, 4), dtype=torch.long)
    edges = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(TypeError):
        layer(features, edges)


def test_invalid_edge_index_shape():
    layer = GraphAttention(4, 8)
    features = torch.randn(3, 4)

    with pytest.raises(ValueError):
        layer(features, torch.tensor([0, 1]))


def test_invalid_edge_index_dtype():
    layer = GraphAttention(4, 8)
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
    layer = GraphAttention(4, 8)
    features = torch.randn(3, 4)

    with pytest.raises(ValueError):
        layer(features, edges)


def test_duplicate_edges():
    layer = GraphAttention(4, 8)
    features = torch.randn(3, 4)
    edges = torch.tensor([[0, 0], [1, 1]])

    output = layer(features, edges)

    assert output.shape == (3, 32)
    assert torch.isfinite(output).all()


def test_deterministic_evaluation():
    layer = GraphAttention(4, 8, dropout=0.5)
    layer.eval()

    features = torch.randn(3, 4)
    edges = torch.tensor([[0, 1], [1, 2]])

    first = layer(features, edges)
    second = layer(features, edges)

    assert torch.allclose(first, second)


def test_dropout_training():
    layer = GraphAttention(4, 8, dropout=0.5)
    layer.train()

    features = torch.randn(5, 4)
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])

    output = layer(features, edges)

    assert output.shape == (5, 32)
    assert torch.isfinite(output).all()


def test_attention_parameters_are_trainable():
    layer = GraphAttention(4, 8)

    parameters = dict(layer.named_parameters())

    assert "attention_source" in parameters
    assert "attention_target" in parameters
    assert parameters["attention_source"].requires_grad
    assert parameters["attention_target"].requires_grad


def test_output_dimension_with_concatenation():
    layer = GraphAttention(8, 12, num_heads=3)

    assert layer.num_heads * layer.output_dimension == 36


def test_output_dimension_with_averaging():
    layer = GraphAttention(8, 12, num_heads=3, concat=False)

    assert layer.output_dimension == 12
