import copy

import pytest
import torch
from torch import nn

from core.learning.continual.ewc import ElasticWeightConsolidation


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1, bias=False)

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


def mse_loss(model, batch):
    predictions = model(batch["inputs"])
    return nn.functional.mse_loss(predictions, batch["targets"])


def make_fisher(model, value=1.0):
    return {
        name: torch.full_like(parameter, value)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


class TestEWCInitialization:
    def test_default_configuration(self):
        ewc = ElasticWeightConsolidation()

        assert ewc.strength == 1000.0
        assert ewc.gamma == 1.0
        assert ewc.num_tasks == 0

    def test_custom_configuration(self):
        ewc = ElasticWeightConsolidation(strength=25.0, gamma=0.5)

        assert ewc.strength == 25.0
        assert ewc.gamma == 0.5

    @pytest.mark.parametrize("strength", [-1, float("inf"), float("nan")])
    def test_invalid_strength(self, strength):
        with pytest.raises(ValueError):
            ElasticWeightConsolidation(strength=strength)

    @pytest.mark.parametrize("gamma", [-0.1, 1.1, float("inf"), float("nan")])
    def test_invalid_gamma(self, gamma):
        with pytest.raises(ValueError):
            ElasticWeightConsolidation(gamma=gamma)

    @pytest.mark.parametrize("value", [True, "100", None])
    def test_invalid_numeric_types(self, value):
        with pytest.raises(TypeError):
            ElasticWeightConsolidation(strength=value)


class TestFisherEstimation:
    def test_estimates_fisher_for_trainable_parameters(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        fisher = ewc.estimate_fisher(
            model,
            [make_batch()],
            mse_loss,
        )

        assert set(fisher) == {"linear.weight"}
        assert fisher["linear.weight"].shape == model.linear.weight.shape
        assert torch.isfinite(fisher["linear.weight"]).all()
        assert (fisher["linear.weight"] >= 0).all()

    def test_fisher_is_cpu_tensor(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        fisher = ewc.estimate_fisher(model, [make_batch()], mse_loss)

        assert fisher["linear.weight"].device.type == "cpu"

    def test_fisher_estimation_does_not_change_parameters(self):
        model = TinyModel()
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        ewc = ElasticWeightConsolidation()
        ewc.estimate_fisher(model, [make_batch()], mse_loss)

        for name, parameter in model.named_parameters():
            assert torch.equal(parameter, before[name])

    def test_fisher_estimation_preserves_existing_gradients(self):
        model = TinyModel()

        for parameter in model.parameters():
            parameter.grad = torch.full_like(parameter, 3.0)

        before = {
            name: parameter.grad.clone()
            for name, parameter in model.named_parameters()
        }

        ewc = ElasticWeightConsolidation()
        ewc.estimate_fisher(model, [make_batch()], mse_loss)

        for name, parameter in model.named_parameters():
            assert torch.equal(parameter.grad, before[name])

    def test_fisher_estimation_restores_training_mode(self):
        model = TinyModel()
        model.train()

        ewc = ElasticWeightConsolidation()
        ewc.estimate_fisher(model, [make_batch()], mse_loss)

        assert model.training is True

    def test_fisher_estimation_restores_evaluation_mode(self):
        model = TinyModel()
        model.eval()

        ewc = ElasticWeightConsolidation()
        ewc.estimate_fisher(model, [make_batch()], mse_loss)

        assert model.training is False

    def test_multiple_batches_are_supported(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        fisher = ewc.estimate_fisher(
            model,
            [make_batch(), make_batch()],
            mse_loss,
        )

        assert torch.isfinite(fisher["linear.weight"]).all()

    def test_empty_batches_are_rejected(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        with pytest.raises(ValueError, match="empty dataset"):
            ewc.estimate_fisher(model, [], mse_loss)

    def test_non_mapping_batch_is_rejected(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        with pytest.raises(TypeError, match="mapping"):
            ewc.estimate_fisher(model, [torch.ones(2, 2)], mse_loss)

    def test_non_callable_loss_is_rejected(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        with pytest.raises(TypeError, match="callable"):
            ewc.estimate_fisher(model, [make_batch()], None)

    def test_non_scalar_loss_is_rejected(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        def invalid_loss(model, batch):
            return model(batch["inputs"])

        with pytest.raises(ValueError, match="scalar"):
            ewc.estimate_fisher(model, [make_batch()], invalid_loss)

    def test_non_finite_loss_is_rejected(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        def invalid_loss(model, batch):
            return model(batch["inputs"]).sum() * float("nan")

        with pytest.raises(ValueError, match="finite"):
            ewc.estimate_fisher(model, [make_batch()], invalid_loss)

    def test_loss_without_gradients_is_rejected(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        def invalid_loss(model, batch):
            return torch.tensor(1.0)

        with pytest.raises(ValueError, match="gradient"):
            ewc.estimate_fisher(model, [make_batch()], invalid_loss)


class TestEWCConsolidationAndPenalty:
    def test_penalty_is_zero_before_consolidation(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        penalty = ewc.penalty(model)

        assert penalty.ndim == 0
        assert penalty.item() == 0.0

    def test_penalty_is_zero_at_consolidated_parameters(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation(strength=10.0)

        ewc.consolidate(model, make_fisher(model))

        assert ewc.penalty(model).item() == 0.0

    def test_penalty_increases_when_parameters_change(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation(strength=10.0)

        ewc.consolidate(model, make_fisher(model))

        with torch.no_grad():
            model.linear.weight.add_(1.0)

        assert ewc.penalty(model).item() > 0.0

    def test_penalty_is_differentiable(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation(strength=10.0)

        ewc.consolidate(model, make_fisher(model))

        with torch.no_grad():
            model.linear.weight.add_(1.0)

        penalty = ewc.penalty(model)
        penalty.backward()

        assert model.linear.weight.grad is not None
        assert torch.isfinite(model.linear.weight.grad).all()

    def test_zero_strength_produces_zero_penalty(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation(strength=0.0)

        ewc.consolidate(model, make_fisher(model))

        with torch.no_grad():
            model.linear.weight.add_(1.0)

        assert ewc.penalty(model).item() == 0.0

    def test_consolidation_increments_task_count(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        ewc.consolidate(model, make_fisher(model))
        ewc.consolidate(model, make_fisher(model))

        assert ewc.num_tasks == 2

    def test_fisher_importance_accumulates_with_gamma(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation(gamma=0.5)

        first = make_fisher(model, value=2.0)
        second = make_fisher(model, value=4.0)

        ewc.consolidate(model, first)
        ewc.consolidate(model, second)

        expected = torch.full_like(model.linear.weight, 5.0)
        assert torch.equal(ewc._fisher["linear.weight"], expected)

    def test_invalid_fisher_names_are_rejected(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        with pytest.raises(ValueError, match="names"):
            ewc.consolidate(model, {"unexpected": torch.ones(1)})

    def test_invalid_fisher_shape_is_rejected(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        with pytest.raises(ValueError, match="shape"):
            ewc.consolidate(
                model,
                {"linear.weight": torch.ones(1)},
            )

    def test_negative_fisher_is_rejected(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        with pytest.raises(ValueError, match="negative"):
            ewc.consolidate(model, make_fisher(model, value=-1.0))

    def test_non_finite_fisher_is_rejected(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()

        with pytest.raises(ValueError, match="finite"):
            ewc.consolidate(model, make_fisher(model, value=float("nan")))


class TestEWCState:
    def test_state_dict_contains_expected_keys(self):
        ewc = ElasticWeightConsolidation()

        assert set(ewc.state_dict()) == {
            "strength",
            "gamma",
            "num_tasks",
            "fisher",
            "parameters",
            "shapes",
        }

    def test_state_round_trip(self):
        model = TinyModel()
        original = ElasticWeightConsolidation(strength=20.0, gamma=0.8)
        original.consolidate(model, make_fisher(model))

        restored = ElasticWeightConsolidation()
        restored.load_state_dict(original.state_dict())

        assert restored.strength == original.strength
        assert restored.gamma == original.gamma
        assert restored.num_tasks == original.num_tasks
        assert torch.equal(
            restored._fisher["linear.weight"],
            original._fisher["linear.weight"],
        )
        assert torch.equal(
            restored._parameters["linear.weight"],
            original._parameters["linear.weight"],
        )

    def test_state_tensors_are_independent_copies(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation()
        ewc.consolidate(model, make_fisher(model))

        state = ewc.state_dict()
        state["fisher"]["linear.weight"].zero_()

        assert torch.count_nonzero(ewc._fisher["linear.weight"]) > 0

    def test_load_restores_penalty(self):
        model = TinyModel()
        original = ElasticWeightConsolidation(strength=10.0)
        original.consolidate(model, make_fisher(model))

        with torch.no_grad():
            model.linear.weight.add_(1.0)

        expected = original.penalty(model).item()

        restored = ElasticWeightConsolidation()
        restored.load_state_dict(original.state_dict())

        assert restored.penalty(model).item() == pytest.approx(expected)

    def test_invalid_state_does_not_partially_mutate_object(self):
        model = TinyModel()
        ewc = ElasticWeightConsolidation(strength=10.0)
        ewc.consolidate(model, make_fisher(model))

        before = copy.deepcopy(ewc.state_dict())
        invalid = copy.deepcopy(before)
        invalid["fisher"]["linear.weight"].fill_(-1.0)

        with pytest.raises(ValueError, match="negative"):
            ewc.load_state_dict(invalid)

        after = ewc.state_dict()

        assert after["strength"] == before["strength"]
        assert after["gamma"] == before["gamma"]
        assert after["num_tasks"] == before["num_tasks"]
        assert torch.equal(
            after["fisher"]["linear.weight"],
            before["fisher"]["linear.weight"],
        )

    def test_missing_state_key_is_rejected(self):
        ewc = ElasticWeightConsolidation()
        state = ewc.state_dict()
        del state["gamma"]

        with pytest.raises(ValueError, match="keys"):
            ewc.load_state_dict(state)

    def test_inconsistent_task_count_is_rejected(self):
        ewc = ElasticWeightConsolidation()
        state = ewc.state_dict()
        state["num_tasks"] = 1

        with pytest.raises(ValueError, match="inconsistent"):
            ewc.load_state_dict(state)
