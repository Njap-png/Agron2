import pytest
import torch

from core.architectures.gnn.pooling import GraphPooling


def test_mean_pooling():
    pooling = GraphPooling("mean")
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    output = pooling(features)

    assert torch.allclose(output, torch.tensor([[2.0, 3.0]]))


def test_sum_pooling():
    pooling = GraphPooling("sum")
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    output = pooling(features)

    assert torch.allclose(output, torch.tensor([[4.0, 6.0]]))


def test_max_pooling():
    pooling = GraphPooling("max")
    features = torch.tensor([[1.0, 5.0], [3.0, 4.0]])

    output = pooling(features)

    assert torch.allclose(output, torch.tensor([[3.0, 5.0]]))


def test_single_node():
    for method in GraphPooling.SUPPORTED_METHODS:
        pooling = GraphPooling(method)
        features = torch.tensor([[2.0, 4.0]])

        output = pooling(features)

        assert torch.allclose(output, features)


def test_multiple_graph_mean_pooling():
    pooling = GraphPooling("mean")
    features = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
        [7.0, 8.0],
    ])
    batch = torch.tensor([0, 0, 1, 1])

    output = pooling(features, batch)

    expected = torch.tensor([
        [2.0, 3.0],
        [6.0, 7.0],
    ])

    assert torch.allclose(output, expected)


def test_multiple_graph_sum_pooling():
    pooling = GraphPooling("sum")
    features = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
        [7.0, 8.0],
    ])
    batch = torch.tensor([0, 0, 1, 1])

    output = pooling(features, batch)

    expected = torch.tensor([
        [4.0, 6.0],
        [12.0, 14.0],
    ])

    assert torch.allclose(output, expected)


def test_multiple_graph_max_pooling():
    pooling = GraphPooling("max")
    features = torch.tensor([
        [1.0, 5.0],
        [3.0, 4.0],
        [5.0, 2.0],
        [7.0, 8.0],
    ])
    batch = torch.tensor([0, 0, 1, 1])

    output = pooling(features, batch)

    expected = torch.tensor([
        [3.0, 5.0],
        [7.0, 8.0],
    ])

    assert torch.allclose(output, expected)


def test_explicit_num_graphs():
    pooling = GraphPooling("mean")
    features = torch.tensor([[2.0, 4.0], [6.0, 8.0]])
    batch = torch.tensor([0, 2])

    output = pooling(features, batch, num_graphs=3)

    expected = torch.tensor([
        [2.0, 4.0],
        [0.0, 0.0],
        [6.0, 8.0],
    ])

    assert torch.allclose(output, expected)


def test_empty_graph_slots_with_max_pooling():
    pooling = GraphPooling("max")
    features = torch.tensor([[2.0, 4.0], [6.0, 8.0]])
    batch = torch.tensor([0, 2])

    output = pooling(features, batch, num_graphs=3)

    expected = torch.tensor([
        [2.0, 4.0],
        [0.0, 0.0],
        [6.0, 8.0],
    ])

    assert torch.allclose(output, expected)


@pytest.mark.parametrize("method", ["mean", "sum", "max"])
def test_output_shape(method):
    pooling = GraphPooling(method)
    features = torch.randn(6, 8)
    batch = torch.tensor([0, 0, 1, 1, 2, 2])

    output = pooling(features, batch)

    assert output.shape == (3, 8)


def test_gradient_flow():
    pooling = GraphPooling("mean")
    features = torch.randn(4, 8, requires_grad=True)
    batch = torch.tensor([0, 0, 1, 1])

    output = pooling(features, batch)
    output.sum().backward()

    assert features.grad is not None
    assert torch.count_nonzero(features.grad).item() > 0


def test_max_pooling_gradient_flow():
    pooling = GraphPooling("max")
    features = torch.tensor(
        [[1.0, 5.0], [3.0, 4.0]],
        requires_grad=True,
    )

    output = pooling(features)
    output.sum().backward()

    assert features.grad is not None
    assert torch.count_nonzero(features.grad).item() > 0


def test_invalid_method():
    with pytest.raises(ValueError):
        GraphPooling("invalid")


def test_non_string_method():
    with pytest.raises(TypeError):
        GraphPooling(123)


def test_invalid_features_type():
    pooling = GraphPooling()

    with pytest.raises(TypeError):
        pooling([[1.0, 2.0]])


def test_invalid_features_rank():
    pooling = GraphPooling()

    with pytest.raises(ValueError):
        pooling(torch.randn(4))


def test_empty_features():
    pooling = GraphPooling()

    with pytest.raises(ValueError):
        pooling(torch.empty((0, 4)))


def test_zero_feature_dimension():
    pooling = GraphPooling()

    with pytest.raises(ValueError):
        pooling(torch.empty((3, 0)))


def test_integer_features():
    pooling = GraphPooling()

    with pytest.raises(TypeError):
        pooling(torch.ones((3, 4), dtype=torch.long))


def test_invalid_batch_type():
    pooling = GraphPooling()
    features = torch.randn(3, 4)

    with pytest.raises(TypeError):
        pooling(features, [0, 0, 1])


def test_invalid_batch_shape():
    pooling = GraphPooling()
    features = torch.randn(3, 4)
    batch = torch.tensor([0, 1])

    with pytest.raises(ValueError):
        pooling(features, batch)


def test_invalid_batch_dtype():
    pooling = GraphPooling()
    features = torch.randn(3, 4)
    batch = torch.tensor([0.0, 1.0, 1.0])

    with pytest.raises(TypeError):
        pooling(features, batch)


def test_negative_graph_index():
    pooling = GraphPooling()
    features = torch.randn(3, 4)
    batch = torch.tensor([0, -1, 1])

    with pytest.raises(ValueError):
        pooling(features, batch)


def test_invalid_num_graphs_type():
    pooling = GraphPooling()
    features = torch.randn(3, 4)
    batch = torch.tensor([0, 0, 1])

    with pytest.raises(TypeError):
        pooling(features, batch, num_graphs=2.5)


def test_invalid_num_graphs_value():
    pooling = GraphPooling()
    features = torch.randn(3, 4)
    batch = torch.tensor([0, 0, 1])

    with pytest.raises(ValueError):
        pooling(features, batch, num_graphs=0)


def test_batch_index_exceeds_num_graphs():
    pooling = GraphPooling()
    features = torch.randn(3, 4)
    batch = torch.tensor([0, 1, 2])

    with pytest.raises(ValueError):
        pooling(features, batch, num_graphs=2)


def test_num_graphs_without_batch():
    pooling = GraphPooling()
    features = torch.randn(3, 4)

    with pytest.raises(ValueError):
        pooling(features, num_graphs=2)


def test_invalid_num_graphs_without_batch_type():
    pooling = GraphPooling()
    features = torch.randn(3, 4)

    with pytest.raises(TypeError):
        pooling(features, num_graphs=1.5)


def test_all_pooling_methods_are_available():
    assert GraphPooling.SUPPORTED_METHODS == ("mean", "max", "sum")


def test_pooling_output_is_finite():
    features = torch.randn(10, 16)
    batch = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])

    for method in GraphPooling.SUPPORTED_METHODS:
        output = GraphPooling(method)(features, batch)

        assert torch.isfinite(output).all()
