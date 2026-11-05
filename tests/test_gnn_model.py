import pytest
import torch

from core.architectures.gnn.model import AgronGNN


@pytest.fixture
def attention_model():
    return AgronGNN(
        vocab_size=100,
        d_model=32,
        n_layers=2,
        layer_type="attention",
        num_heads=4,
        dropout=0.0,
    )


@pytest.fixture
def convolution_model():
    return AgronGNN(
        vocab_size=100,
        d_model=32,
        n_layers=2,
        layer_type="convolution",
        dropout=0.0,
    )


@pytest.mark.parametrize("layer_type", ["attention", "convolution"])
def test_sequence_encoding_shape(layer_type):
    model = AgronGNN(
        vocab_size=100,
        d_model=32,
        n_layers=2,
        layer_type=layer_type,
        num_heads=4,
        dropout=0.0,
    )

    token_ids = torch.randint(0, 100, (2, 8))
    output = model.encode(token_ids)

    assert output.shape == (2, 8, 32)


def test_output_dimension(attention_model):
    assert attention_model.output_dimension == 32


def test_forward_matches_encode(attention_model):
    token_ids = torch.randint(0, 100, (2, 6))

    assert torch.allclose(
        attention_model(token_ids),
        attention_model.encode(token_ids),
    )


@pytest.mark.parametrize("layer_type", ["attention", "convolution"])
def test_explicit_graph_encoding(layer_type):
    model = AgronGNN(
        vocab_size=100,
        d_model=32,
        n_layers=2,
        layer_type=layer_type,
        num_heads=4,
        dropout=0.0,
    )

    node_features = torch.randn(5, 32)
    edge_index = torch.tensor(
        [[0, 1, 2, 3], [1, 2, 3, 4]],
        dtype=torch.long,
    )

    output = model.encode_graph(node_features, edge_index)

    assert output.shape == (5, 32)
    assert torch.isfinite(output).all()


def test_forward_supports_explicit_graph(attention_model):
    node_features = torch.randn(4, 32)
    edge_index = torch.tensor([[0, 1], [1, 2]])

    output = attention_model(node_features, edge_index)

    assert output.shape == (4, 32)


def test_empty_graph_edges_are_supported(attention_model):
    node_features = torch.randn(3, 32)
    edge_index = torch.empty((2, 0), dtype=torch.long)

    output = attention_model.encode_graph(node_features, edge_index)

    assert output.shape == (3, 32)
    assert torch.isfinite(output).all()


def test_sequence_edges_are_bidirectional_without_batch_connections(
    attention_model,
):
    edges = attention_model._build_sequence_edges(
        batch_size=2,
        sequence_length=3,
        device=torch.device("cpu"),
    )

    expected = torch.tensor(
        [
            [0, 1, 3, 4, 1, 2, 4, 5],
            [1, 2, 4, 5, 0, 1, 3, 4],
        ],
        dtype=torch.long,
    )

    assert torch.equal(edges, expected)


def test_sequence_length_one_creates_no_edges(attention_model):
    edges = attention_model._build_sequence_edges(
        batch_size=2,
        sequence_length=1,
        device=torch.device("cpu"),
    )

    assert edges.shape == (2, 0)


def test_sequence_length_one_encoding(attention_model):
    token_ids = torch.tensor([[5], [10]])

    output = attention_model.encode(token_ids)

    assert output.shape == (2, 1, 32)
    assert torch.isfinite(output).all()


def test_sequences_in_batch_are_independent(attention_model):
    attention_model.eval()

    first = torch.tensor([[1, 2, 3], [4, 5, 6]])
    second = torch.tensor([[1, 2, 3], [70, 80, 90]])

    with torch.no_grad():
        first_output = attention_model.encode(first)
        second_output = attention_model.encode(second)

    assert torch.allclose(
        first_output[0],
        second_output[0],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"vocab_size": 0}, ValueError),
        ({"d_model": 0}, ValueError),
        ({"n_layers": 0}, ValueError),
        ({"num_heads": 0}, ValueError),
        ({"vocab_size": True}, TypeError),
        ({"d_model": 16.5}, TypeError),
        ({"n_layers": True}, TypeError),
        ({"num_heads": "4"}, TypeError),
        ({"layer_type": "unknown"}, ValueError),
        ({"layer_type": 10}, TypeError),
        ({"dropout": -0.1}, ValueError),
        ({"dropout": 1.0}, ValueError),
        ({"dropout": True}, TypeError),
        ({"padding_idx": -1}, ValueError),
        ({"padding_idx": 100}, ValueError),
        ({"padding_idx": True}, TypeError),
        ({"d_model": 30, "num_heads": 4}, ValueError),
    ],
)
def test_invalid_configuration(kwargs, error):
    config = {
        "vocab_size": 100,
        "d_model": 32,
        "n_layers": 2,
        "layer_type": "attention",
        "num_heads": 4,
        "dropout": 0.0,
    }
    config.update(kwargs)

    with pytest.raises(error):
        AgronGNN(**config)


def test_invalid_token_input_rank(attention_model):
    with pytest.raises(ValueError):
        attention_model.encode(torch.tensor([1, 2, 3]))


def test_empty_token_batch(attention_model):
    with pytest.raises(ValueError):
        attention_model.encode(torch.empty((0, 3), dtype=torch.long))


def test_empty_token_sequence(attention_model):
    with pytest.raises(ValueError):
        attention_model.encode(torch.empty((2, 0), dtype=torch.long))


def test_invalid_token_dtype(attention_model):
    with pytest.raises(TypeError):
        attention_model.encode(torch.randn(2, 3))


def test_token_outside_vocabulary(attention_model):
    with pytest.raises(ValueError):
        attention_model.encode(torch.tensor([[1, 100]]))


def test_invalid_graph_node_dimension(attention_model):
    with pytest.raises(ValueError):
        attention_model.encode_graph(
            torch.randn(3, 16),
            torch.empty((2, 0), dtype=torch.long),
        )


def test_empty_graph_nodes(attention_model):
    with pytest.raises(ValueError):
        attention_model.encode_graph(
            torch.empty((0, 32)),
            torch.empty((2, 0), dtype=torch.long),
        )


def test_invalid_graph_node_dtype(attention_model):
    with pytest.raises(TypeError):
        attention_model.encode_graph(
            torch.ones((3, 32), dtype=torch.long),
            torch.empty((2, 0), dtype=torch.long),
        )


def test_invalid_edge_index_shape(attention_model):
    with pytest.raises(ValueError):
        attention_model.encode_graph(
            torch.randn(3, 32),
            torch.tensor([0, 1, 2]),
        )


def test_invalid_edge_index_dtype(attention_model):
    with pytest.raises(TypeError):
        attention_model.encode_graph(
            torch.randn(3, 32),
            torch.tensor([[0.0], [1.0]]),
        )


def test_edge_index_outside_graph(attention_model):
    with pytest.raises(ValueError):
        attention_model.encode_graph(
            torch.randn(3, 32),
            torch.tensor([[0], [3]]),
        )


def test_backward_propagates_gradients(attention_model):
    token_ids = torch.randint(0, 100, (2, 6))

    output = attention_model(token_ids)
    loss = output.square().mean()
    loss.backward()

    assert attention_model.token_embedding.embedding.weight.grad is not None

    for layer in attention_model.layers:
        parameters_with_gradients = [
            parameter
            for parameter in layer.parameters()
            if parameter.requires_grad
        ]

        assert parameters_with_gradients
        assert all(
            parameter.grad is not None
            for parameter in parameters_with_gradients
        )
        assert all(
            torch.isfinite(parameter.grad).all()
            for parameter in parameters_with_gradients
        )


def test_convolution_backward_propagates_gradients(convolution_model):
    token_ids = torch.randint(0, 100, (2, 6))

    output = convolution_model(token_ids)
    output.square().mean().backward()

    for layer in convolution_model.layers:
        assert layer.linear.weight.grad is not None
        assert torch.isfinite(layer.linear.weight.grad).all()


def test_eval_mode_is_deterministic(attention_model):
    attention_model.eval()
    token_ids = torch.randint(0, 100, (2, 6))

    with torch.no_grad():
        first = attention_model(token_ids)
        second = attention_model(token_ids)

    assert torch.allclose(first, second)


def test_model_contains_expected_number_of_layers(attention_model):
    assert len(attention_model.layers) == 2
    assert len(attention_model.norms) == 2
