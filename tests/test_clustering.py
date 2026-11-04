import pytest
import torch

from core.learning.clustering import KMeansClustering


@pytest.fixture
def sample_data():
    return torch.tensor([
        [1.0, 1.0],
        [1.2, 0.8],
        [0.8, 1.2],
        [8.0, 8.0],
        [8.2, 7.8],
        [7.8, 8.2],
    ])


def test_clusters_similar_points(sample_data):
    model = KMeansClustering(n_clusters=2, random_state=42)
    labels = model.fit_predict(sample_data)

    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4] == labels[5]
    assert labels[0] != labels[3]


def test_cluster_centers(sample_data):
    model = KMeansClustering(n_clusters=2, random_state=42)
    model.fit(sample_data)

    centers = model.cluster_centers_

    assert centers.shape == (2, 2)
    assert torch.allclose(
        centers.sort(dim=0).values,
        torch.tensor([[1.0, 1.0], [8.0, 8.0]]),
        atol=0.2,
    )


def test_inertia_is_calculated(sample_data):
    model = KMeansClustering(n_clusters=2, random_state=42)
    model.fit(sample_data)

    assert model.inertia_ is not None
    assert model.inertia_ >= 0
    assert model.inertia_ < 1.0


def test_prediction_on_new_data(sample_data):
    model = KMeansClustering(n_clusters=2, random_state=42)
    model.fit(sample_data)

    predictions = model.predict(torch.tensor([
        [1.1, 1.1],
        [8.1, 8.1],
    ]))

    assert predictions.shape == (2,)
    assert predictions[0] != predictions[1]


def test_prediction_requires_fitted_model(sample_data):
    model = KMeansClustering(n_clusters=2)

    with pytest.raises(RuntimeError):
        model.predict(sample_data)


def test_reproducible_initialization(sample_data):
    first = KMeansClustering(n_clusters=2, random_state=42)
    second = KMeansClustering(n_clusters=2, random_state=42)

    first.fit(sample_data)
    second.fit(sample_data)

    assert torch.allclose(
        first.cluster_centers_,
        second.cluster_centers_,
    )


def test_invalid_cluster_count():
    with pytest.raises(ValueError):
        KMeansClustering(n_clusters=0)


def test_non_integer_cluster_count():
    with pytest.raises(TypeError):
        KMeansClustering(n_clusters=2.5)


def test_too_few_samples(sample_data):
    model = KMeansClustering(n_clusters=7)

    with pytest.raises(ValueError):
        model.fit(sample_data)


def test_invalid_input_dimensions():
    model = KMeansClustering(n_clusters=2)

    with pytest.raises(ValueError):
        model.fit(torch.tensor([1.0, 2.0]))


def test_integer_data_is_rejected():
    model = KMeansClustering(n_clusters=2)

    with pytest.raises(TypeError):
        model.fit(torch.tensor([
            [1, 2],
            [3, 4],
        ]))


def test_non_finite_data_is_rejected():
    model = KMeansClustering(n_clusters=2)

    with pytest.raises(ValueError):
        model.fit(torch.tensor([
            [1.0, 2.0],
            [float("nan"), 4.0],
        ]))


def test_empty_cluster_recovery():
    data = torch.tensor([
        [1.0, 1.0],
        [1.0, 1.0],
        [1.0, 1.0],
        [1.0, 1.0],
    ])

    model = KMeansClustering(
        n_clusters=3,
        random_state=42,
    )

    labels = model.fit_predict(data)

    assert labels.shape == (4,)
    assert torch.isfinite(model.cluster_centers_).all()


def test_fit_returns_model(sample_data):
    model = KMeansClustering(n_clusters=2)

    result = model.fit(sample_data)

    assert result is model


def test_iteration_limit(sample_data):
    model = KMeansClustering(
        n_clusters=2,
        max_iterations=1,
        random_state=42,
    )

    model.fit(sample_data)

    assert model.n_iterations_ == 1
