import pytest
import torch
from torch import nn

from core.learning.supervised import SupervisedLearning
from core.interfaces import ModelOutput


class TinyLanguageModel(nn.Module):
    """Small test model that predicts vocabulary logits."""

    def __init__(self, vocab_size=16, hidden_size=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids):
        hidden = self.embedding(input_ids)
        return self.output(hidden)


class DictionaryOutputModel(TinyLanguageModel):
    def forward(self, input_ids):
        return {"logits": super().forward(input_ids)}


class ModelOutputTestModel(TinyLanguageModel):
    def forward(self, input_ids):
        logits = super().forward(input_ids)
        return ModelOutput(logits=logits)


@pytest.fixture
def model():
    torch.manual_seed(42)
    return TinyLanguageModel()


@pytest.fixture
def batch():
    return {
        "input_ids": torch.tensor([
            [1, 2, 3, 4, 5],
            [2, 3, 4, 5, 6],
        ]),
        "labels": torch.tensor([
            [1, 2, 3, 4, 5],
            [2, 3, 4, 5, 6],
        ]),
    }


@pytest.fixture
def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=0.01)


def test_supervised_learning_name():
    algorithm = SupervisedLearning()
    assert algorithm.learning_algorithm_name == "supervised"


def test_successful_next_token_training_step(model, batch, optimizer):
    algorithm = SupervisedLearning()

    result = algorithm.train_step(model, batch, optimizer)

    assert result["loss"] > 0
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert result["tokens"] == 8.0


def test_model_parameters_are_updated(model, batch, optimizer):
    algorithm = SupervisedLearning()

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    algorithm.train_step(model, batch, optimizer)

    changed = any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )

    assert changed


def test_gradients_are_calculated(model, batch, optimizer):
    algorithm = SupervisedLearning()

    algorithm.train_step(model, batch, optimizer)

    assert any(
        parameter.grad is not None
        for parameter in model.parameters()
    )


def test_dictionary_model_output(batch):
    model = DictionaryOutputModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    result = SupervisedLearning().train_step(
        model, batch, optimizer
    )

    assert result["loss"] > 0


def test_model_output_container(batch):
    model = ModelOutputTestModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    result = SupervisedLearning().train_step(
        model, batch, optimizer
    )

    assert result["loss"] > 0


def test_ignored_target_tokens_are_excluded(model, optimizer):
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "labels": torch.tensor([[1, 2, -100, 4]]),
    }

    result = SupervisedLearning().train_step(
        model, batch, optimizer
    )

    assert result["tokens"] == 2.0


def test_missing_batch_fields_are_rejected(model, optimizer):
    with pytest.raises(ValueError):
        SupervisedLearning().train_step(
            model,
            {"input_ids": torch.tensor([[1, 2]])},
            optimizer,
        )


def test_mismatched_shapes_are_rejected(model, optimizer):
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "labels": torch.tensor([[1, 2]]),
    }

    with pytest.raises(ValueError):
        SupervisedLearning().train_step(model, batch, optimizer)


def test_non_integer_input_is_rejected(model, optimizer):
    batch = {
        "input_ids": torch.tensor([[1.0, 2.0, 3.0]]),
        "labels": torch.tensor([[1, 2, 3]]),
    }

    with pytest.raises(TypeError):
        SupervisedLearning().train_step(model, batch, optimizer)


def test_all_ignored_targets_are_rejected(model, optimizer):
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "labels": torch.tensor([[-100, -100, -100]]),
    }

    with pytest.raises(ValueError):
        SupervisedLearning().train_step(model, batch, optimizer)


def test_invalid_model_is_rejected(batch):
    optimizer = torch.optim.SGD(
        [nn.Parameter(torch.tensor(1.0))],
        lr=0.01,
    )

    with pytest.raises(TypeError):
        SupervisedLearning().train_step(
            object(), batch, optimizer
        )


def test_invalid_optimizer_is_rejected(model, batch):
    with pytest.raises(TypeError):
        SupervisedLearning().train_step(
            model, batch, object()
        )


def test_invalid_model_output_shape(batch):
    class InvalidModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, input_ids):
            return torch.ones(
                input_ids.shape[0],
                input_ids.shape[1],
            )

    model = InvalidModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    with pytest.raises(ValueError):
        SupervisedLearning().train_step(
            model, batch, optimizer
        )
