import pytest
import torch
from torch import nn

from core.learning.anomaly_detection import ReconstructionAnomalyDetector


class IdentityAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.layer.weight.copy_(torch.eye(2))

    def forward(self, x):
        return self.layer(x)


class ZeroAutoencoder(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


def test_detector_learns_automatic_threshold():
    detector = ReconstructionAnomalyDetector(ZeroAutoencoder())
    normal = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])

    detector.fit(normal)

    expected = torch.quantile(
        torch.tensor([0.5, 2.0, 4.5]),
        0.95,
    ).item()

    assert detector.threshold == pytest.approx(expected)


def test_detector_classifies_samples_using_threshold():
    detector = ReconstructionAnomalyDetector(ZeroAutoencoder())
    normal = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.9, 0.0]])

    detector.fit(normal)

    samples = torch.tensor([
        [1.0, 0.0],
        [0.95, 0.0],
        [20.0, 20.0],
    ])

    predictions = detector.predict(samples)

    assert predictions.tolist() == [False, False, True]


def test_detector_requires_fit_before_prediction():
    detector = ReconstructionAnomalyDetector(ZeroAutoencoder())

    with pytest.raises(RuntimeError):
        detector.predict(torch.tensor([[1.0, 1.0]]))


def test_detector_rejects_invalid_percentile():
    with pytest.raises(ValueError):
        ReconstructionAnomalyDetector(ZeroAutoencoder(), percentile=100)

    with pytest.raises(ValueError):
        ReconstructionAnomalyDetector(ZeroAutoencoder(), percentile=0)


def test_detector_rejects_non_numeric_percentile():
    with pytest.raises(TypeError):
        ReconstructionAnomalyDetector(ZeroAutoencoder(), percentile="95")


def test_detector_rejects_non_module_autoencoder():
    with pytest.raises(TypeError):
        ReconstructionAnomalyDetector(object())


def test_detector_rejects_wrong_input_shape():
    detector = ReconstructionAnomalyDetector(ZeroAutoencoder())

    with pytest.raises(ValueError):
        detector.score_samples(torch.tensor([1.0, 2.0]))


def test_detector_rejects_integer_input():
    detector = ReconstructionAnomalyDetector(ZeroAutoencoder())

    with pytest.raises(TypeError):
        detector.score_samples(torch.tensor([[1, 2]]))


def test_detector_rejects_non_finite_input():
    detector = ReconstructionAnomalyDetector(ZeroAutoencoder())

    with pytest.raises(ValueError):
        detector.score_samples(torch.tensor([[float("nan"), 1.0]]))


def test_detector_requires_two_reference_samples():
    detector = ReconstructionAnomalyDetector(ZeroAutoencoder())

    with pytest.raises(ValueError):
        detector.fit(torch.tensor([[1.0, 1.0]]))


def test_detector_preserves_training_state():
    model = IdentityAutoencoder()
    detector = ReconstructionAnomalyDetector(model)

    model.train()
    detector.score_samples(torch.tensor([[1.0, 2.0]]))
    assert model.training is True

    model.eval()
    detector.score_samples(torch.tensor([[1.0, 2.0]]))
    assert model.training is False


def test_detector_fit_predict():
    detector = ReconstructionAnomalyDetector(ZeroAutoencoder())

    normal = torch.tensor([
        [1.0, 1.0],
        [1.1, 1.0],
        [0.9, 1.0],
    ])

    samples = torch.tensor([
        [1.0, 1.0],
        [15.0, 15.0],
    ])

    predictions = detector.fit_predict(normal, samples)

    assert predictions.tolist() == [False, True]


def test_identity_autoencoder_has_zero_reconstruction_error():
    detector = ReconstructionAnomalyDetector(IdentityAutoencoder())

    data = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0],
    ])

    scores = detector.score_samples(data)

    assert torch.allclose(scores, torch.zeros_like(scores))
