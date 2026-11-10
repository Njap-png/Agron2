import pytest
import torch
from torch import nn

from core.learning.continual.ewc import ElasticWeightConsolidation
from core.learning.continual.trainer import ContinualLearningTrainer


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1)

    def forward(self, inputs):
        return self.linear(inputs)


def make_batch():
    return {
        "inputs": torch.tensor(
            [[1.0, 2.0], [3.0, 4.0]],
            dtype=torch.float32,
        ),
        "targets": torch.tensor(
            [[1.0], [2.0]],
            dtype=torch.float32,
        ),
    }


def task_loss(model, batch):
    predictions = model(batch["inputs"])
    return nn.functional.mse_loss(predictions, batch["targets"])


def make_fisher(model, value=1.0):
    return {
        name: torch.full_like(parameter, value)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


class TestContinualLearningTrainer:
    def test_training_without_consolidated_knowledge(self):
        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        trainer = ContinualLearningTrainer()
        ewc = ElasticWeightConsolidation()

        metrics = trainer.train_step(
            model, make_batch(), optimizer, task_loss, ewc
        )

        assert metrics["task_loss"] > 0
        assert metrics["ewc_penalty"] == 0.0
        assert metrics["total_loss"] == pytest.approx(metrics["task_loss"])
        assert metrics["samples"] == 2.0

    def test_training_with_consolidated_knowledge(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation(strength=10.0)
        ewc.consolidate(model, make_fisher(model))

        with torch.no_grad():
            model.linear.weight.add_(1.0)

        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        trainer = ContinualLearningTrainer()

        metrics = trainer.train_step(
            model, make_batch(), optimizer, task_loss, ewc
        )

        assert metrics["ewc_penalty"] > 0
        assert metrics["total_loss"] > metrics["task_loss"]

    def test_training_updates_model_parameters(self):
        model = TinyModel()
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        trainer = ContinualLearningTrainer()

        trainer.train_step(
            model,
            make_batch(),
            optimizer,
            task_loss,
            ElasticWeightConsolidation(),
        )

        assert any(
            not torch.equal(parameter, before[name])
            for name, parameter in model.named_parameters()
        )

    def test_training_restores_training_mode(self):
        model = TinyModel()
        model.train()
        trainer = ContinualLearningTrainer()

        trainer.train_step(
            model, make_batch(),
            torch.optim.SGD(model.parameters(), lr=0.01),
            task_loss,
            ElasticWeightConsolidation(),
        )

        assert model.training is True

    def test_training_restores_evaluation_mode(self):
        model = TinyModel()
        model.eval()
        trainer = ContinualLearningTrainer()

        trainer.train_step(
            model, make_batch(),
            torch.optim.SGD(model.parameters(), lr=0.01),
            task_loss,
            ElasticWeightConsolidation(),
        )

        assert model.training is False

    def test_invalid_model_is_rejected(self):
        trainer = ContinualLearningTrainer()

        with pytest.raises(TypeError, match="model"):
            trainer.train_step(
                None, make_batch(), None, task_loss,
                ElasticWeightConsolidation(),
            )

    def test_invalid_optimizer_is_rejected(self):
        trainer = ContinualLearningTrainer()

        with pytest.raises(TypeError, match="optimizer"):
            trainer.train_step(
                TinyModel(), make_batch(), None, task_loss,
                ElasticWeightConsolidation(),
            )

    def test_invalid_batch_is_rejected(self):
        trainer = ContinualLearningTrainer()

        with pytest.raises(TypeError, match="batch"):
            trainer.train_step(
                TinyModel(), [], torch.optim.SGD(TinyModel().parameters(), lr=0.01),
                task_loss, ElasticWeightConsolidation(),
            )

    def test_missing_batch_tensors_are_rejected(self):
        model = TinyModel()
        trainer = ContinualLearningTrainer()

        with pytest.raises(ValueError, match="non-empty tensor"):
            trainer.train_step(
                model, {"metadata": "empty"},
                torch.optim.SGD(model.parameters(), lr=0.01),
                task_loss, ElasticWeightConsolidation(),
            )

    def test_empty_batch_is_rejected(self):
        model = TinyModel()
        trainer = ContinualLearningTrainer()

        with pytest.raises(ValueError, match="empty"):
            trainer.train_step(
                model,
                {"inputs": torch.empty(0, 2)},
                torch.optim.SGD(model.parameters(), lr=0.01),
                task_loss,
                ElasticWeightConsolidation(),
            )

    def test_non_callable_loss_is_rejected(self):
        model = TinyModel()
        trainer = ContinualLearningTrainer()

        with pytest.raises(TypeError, match="loss_fn"):
            trainer.train_step(
                model, make_batch(),
                torch.optim.SGD(model.parameters(), lr=0.01),
                None, ElasticWeightConsolidation(),
            )

    def test_invalid_ewc_object_is_rejected(self):
        model = TinyModel()
        trainer = ContinualLearningTrainer()

        with pytest.raises(TypeError, match="ewc"):
            trainer.train_step(
                model, make_batch(),
                torch.optim.SGD(model.parameters(), lr=0.01),
                task_loss, None,
            )

    def test_optimizer_without_model_parameters_is_rejected(self):
        model = TinyModel()
        other_model = TinyModel()
        trainer = ContinualLearningTrainer()

        with pytest.raises(ValueError, match="optimizer"):
            trainer.train_step(
                model, make_batch(),
                torch.optim.SGD(other_model.parameters(), lr=0.01),
                task_loss, ElasticWeightConsolidation(),
            )

    def test_non_scalar_task_loss_is_rejected(self):
        model = TinyModel()
        trainer = ContinualLearningTrainer()

        def invalid_loss(model, batch):
            return model(batch["inputs"])

        with pytest.raises(ValueError, match="scalar"):
            trainer.train_step(
                model, make_batch(),
                torch.optim.SGD(model.parameters(), lr=0.01),
                invalid_loss, ElasticWeightConsolidation(),
            )

    def test_non_finite_task_loss_is_rejected(self):
        model = TinyModel()
        trainer = ContinualLearningTrainer()

        def invalid_loss(model, batch):
            return model(batch["inputs"]).sum() * float("nan")

        with pytest.raises(FloatingPointError, match="finite"):
            trainer.train_step(
                model, make_batch(),
                torch.optim.SGD(model.parameters(), lr=0.01),
                invalid_loss, ElasticWeightConsolidation(),
            )

    def test_task_loss_without_gradients_is_rejected(self):
        model = TinyModel()
        trainer = ContinualLearningTrainer()

        def invalid_loss(model, batch):
            return torch.tensor(1.0)

        with pytest.raises(ValueError, match="gradient"):
            trainer.train_step(
                model, make_batch(),
                torch.optim.SGD(model.parameters(), lr=0.01),
                invalid_loss, ElasticWeightConsolidation(),
            )

    def test_model_mode_is_restored_after_loss_failure(self):
        model = TinyModel()
        model.eval()
        trainer = ContinualLearningTrainer()

        def invalid_loss(model, batch):
            raise RuntimeError("intentional test failure")

        with pytest.raises(RuntimeError, match="intentional"):
            trainer.train_step(
                model, make_batch(),
                torch.optim.SGD(model.parameters(), lr=0.01),
                invalid_loss, ElasticWeightConsolidation(),
            )

        assert model.training is False
