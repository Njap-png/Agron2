import pytest
import torch
from torch import nn

from core.learning.continual.evaluation import ContinualEvaluator


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1)

    def forward(self, inputs):
        return self.linear(inputs)


def make_batch(size=2):
    return {
        "inputs": torch.ones(size, 2),
        "targets": torch.ones(size, 1),
    }


class TestContinualTaskEvaluation:
    def test_evaluate_task_returns_metrics(self):
        model = TinyModel()

        def evaluate(model, batch):
            predictions = model(batch["inputs"])
            loss = nn.functional.mse_loss(
                predictions, batch["targets"]
            )
            return {"loss": loss.item(), "accuracy": 0.75}

        result = ContinualEvaluator.evaluate_task(
            model, [make_batch()], evaluate
        )

        assert result["loss"] >= 0
        assert result["accuracy"] == pytest.approx(0.75)
        assert result["samples"] == 2.0

    def test_evaluation_weights_metrics_by_batch_size(self):
        model = TinyModel()
        calls = iter([1.0, 3.0])

        def evaluate(model, batch):
            return {"score": next(calls)}

        result = ContinualEvaluator.evaluate_task(
            model,
            [make_batch(2), make_batch(4)],
            evaluate,
        )

        assert result["score"] == pytest.approx(
            (1.0 * 2 + 3.0 * 4) / 6
        )
        assert result["samples"] == 6.0

    def test_evaluation_preserves_parameters(self):
        model = TinyModel()
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        ContinualEvaluator.evaluate_task(
            model,
            [make_batch()],
            lambda model, batch: {"score": 1.0},
        )

        for name, parameter in model.named_parameters():
            assert torch.equal(parameter, before[name])

    def test_evaluation_restores_training_mode(self):
        model = TinyModel()
        model.train()

        ContinualEvaluator.evaluate_task(
            model, [make_batch()],
            lambda model, batch: {"score": 1.0},
        )

        assert model.training is True

    def test_evaluation_restores_evaluation_mode(self):
        model = TinyModel()
        model.eval()

        ContinualEvaluator.evaluate_task(
            model, [make_batch()],
            lambda model, batch: {"score": 1.0},
        )

        assert model.training is False

    def test_evaluation_rejects_invalid_model(self):
        with pytest.raises(TypeError, match="model"):
            ContinualEvaluator.evaluate_task(
                None, [], lambda model, batch: {"score": 1.0}
            )

    def test_evaluation_rejects_invalid_callback(self):
        with pytest.raises(TypeError, match="evaluation_fn"):
            ContinualEvaluator.evaluate_task(
                TinyModel(), [make_batch()], None
            )

    def test_evaluation_rejects_invalid_batch(self):
        with pytest.raises(TypeError, match="mapping"):
            ContinualEvaluator.evaluate_task(
                TinyModel(), [None],
                lambda model, batch: {"score": 1.0},
            )

    def test_evaluation_rejects_empty_batches(self):
        with pytest.raises(ValueError, match="empty collection"):
            ContinualEvaluator.evaluate_task(
                TinyModel(), [],
                lambda model, batch: {"score": 1.0},
            )

    def test_evaluation_rejects_invalid_metrics(self):
        with pytest.raises(TypeError, match="real numbers"):
            ContinualEvaluator.evaluate_task(
                TinyModel(), [make_batch()],
                lambda model, batch: {"score": "invalid"},
            )

    def test_evaluation_rejects_non_finite_metrics(self):
        with pytest.raises(ValueError, match="finite"):
            ContinualEvaluator.evaluate_task(
                TinyModel(), [make_batch()],
                lambda model, batch: {"score": float("nan")},
            )

    def test_evaluation_rejects_inconsistent_metric_names(self):
        calls = iter([
            {"loss": 1.0},
            {"accuracy": 0.9},
        ])

        with pytest.raises(ValueError, match="same metric names"):
            ContinualEvaluator.evaluate_task(
                TinyModel(),
                [make_batch(), make_batch()],
                lambda model, batch: next(calls),
            )


class TestContinualForgetting:
    def test_calculates_accuracy_forgetting(self):
        history = {
            "task_a": [0.90, 0.85, 0.80],
            "task_b": [0.75, 0.88],
        }

        result = ContinualEvaluator.calculate_forgetting(history)

        assert result["task_a"] == pytest.approx(0.10)
        assert result["task_b"] == pytest.approx(-0.13)

    def test_calculates_loss_forgetting(self):
        history = {
            "task_a": [0.30, 0.40, 0.50],
            "task_b": [0.60, 0.35],
        }

        result = ContinualEvaluator.calculate_forgetting(
            history, higher_is_better=False
        )

        assert result["task_a"] == pytest.approx(0.20)
        assert result["task_b"] == pytest.approx(-0.25)

    def test_perfect_retention_has_zero_forgetting(self):
        result = ContinualEvaluator.calculate_forgetting({
            "task_a": [0.90, 0.90, 0.90],
        })

        assert result["task_a"] == 0.0

    def test_empty_history_is_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            ContinualEvaluator.calculate_forgetting({})

    def test_non_mapping_history_is_rejected(self):
        with pytest.raises(TypeError, match="mapping"):
            ContinualEvaluator.calculate_forgetting([])

    def test_single_score_is_rejected(self):
        with pytest.raises(ValueError, match="at least two"):
            ContinualEvaluator.calculate_forgetting({
                "task_a": [0.9],
            })

    def test_non_finite_history_is_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            ContinualEvaluator.calculate_forgetting({
                "task_a": [0.9, float("nan")],
            })

    def test_invalid_metric_direction_is_rejected(self):
        with pytest.raises(TypeError, match="higher_is_better"):
            ContinualEvaluator.calculate_forgetting(
                {"task_a": [0.9, 0.8]},
                higher_is_better=1,
            )
