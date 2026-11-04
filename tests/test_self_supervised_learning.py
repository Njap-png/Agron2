import pytest
import torch
from torch import nn

from core.learning.self_supervised import SelfSupervisedLearning
from core.learning_initialization import initialize_builtin_learning_algorithms


class TinyLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(20, 16)
        self.output = nn.Linear(16, 20)

    def forward(self, input_ids):
        return self.output(self.embedding(input_ids))


def make_batch():
    return {
        "input_ids": torch.tensor([
            [1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10],
        ])
    }


def test_learning_algorithm_name():
    algorithm = SelfSupervisedLearning()
    assert algorithm.learning_algorithm_name == "self_supervised"


def test_successful_self_supervised_training_step():
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    metrics = SelfSupervisedLearning().train_step(
        model, make_batch(), optimizer
    )

    assert metrics["loss"] > 0
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert metrics["tokens"] == 8.0


def test_model_parameters_are_updated():
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    before = model.output.weight.detach().clone()

    SelfSupervisedLearning().train_step(
        model, make_batch(), optimizer
    )

    assert not torch.equal(before, model.output.weight)


def test_separate_labels_are_not_required():
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    metrics = SelfSupervisedLearning().train_step(
        model,
        {"input_ids": torch.tensor([[1, 2, 3]])},
        optimizer,
    )

    assert metrics["tokens"] == 2.0


def test_missing_input_ids_are_rejected():
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    with pytest.raises(ValueError, match="input_ids"):
        SelfSupervisedLearning().train_step(
            model, {}, optimizer
        )


def test_non_dictionary_batch_is_rejected():
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    with pytest.raises(TypeError, match="batch"):
        SelfSupervisedLearning().train_step(
            model, torch.tensor([[1, 2, 3]]), optimizer
        )


def test_invalid_model_is_rejected():
    optimizer = torch.optim.AdamW(
        TinyLanguageModel().parameters(), lr=0.01
    )

    with pytest.raises(TypeError, match="model"):
        SelfSupervisedLearning().train_step(
            object(), make_batch(), optimizer
        )


def test_short_sequences_are_rejected():
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    with pytest.raises(ValueError, match="two tokens"):
        SelfSupervisedLearning().train_step(
            model,
            {"input_ids": torch.tensor([[1]])},
            optimizer,
        )


def test_self_supervised_algorithm_is_registered():
    registry = initialize_builtin_learning_algorithms()

    assert registry.is_registered("self_supervised")
    assert "self_supervised" in registry.list_algorithms()
