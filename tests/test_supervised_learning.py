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



def test_gradient_clipping_configuration_accepts_positive_limit():
    algorithm = SupervisedLearning(gradient_clip=1.0)
    assert algorithm.gradient_clip == 1.0


def test_gradient_clipping_can_be_disabled():
    algorithm = SupervisedLearning(gradient_clip=None)
    assert algorithm.gradient_clip is None


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_gradient_clipping_limit_is_rejected(value):
    with pytest.raises(ValueError):
        SupervisedLearning(gradient_clip=value)


def test_non_numeric_gradient_clipping_limit_is_rejected():
    with pytest.raises(TypeError):
        SupervisedLearning(gradient_clip="1.0")



def test_gradient_clipping_limits_actual_gradient_norm(model, batch, optimizer):
    limit = 1e-4
    algorithm = SupervisedLearning(gradient_clip=limit)

    result = algorithm.train_step(model, batch, optimizer)

    gradients = [
        parameter.grad.detach()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    actual_norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(gradient) for gradient in gradients])
    )

    assert result["gradient_norm"] > limit
    assert actual_norm <= limit * 1.001


def test_disabled_gradient_clipping_reports_actual_norm(model, batch, optimizer):
    algorithm = SupervisedLearning(gradient_clip=None)

    result = algorithm.train_step(model, batch, optimizer)

    gradients = [
        parameter.grad.detach()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    actual_norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(gradient) for gradient in gradients])
    )

    assert result["gradient_norm"] == pytest.approx(actual_norm.item(), rel=1e-5)



def test_extremely_large_gradient_clipping_limit_is_rejected():
    with pytest.raises(ValueError, match="finite and positive"):
        SupervisedLearning(gradient_clip=10**1000)


def test_gradient_accumulation_configuration():
    assert SupervisedLearning().gradient_accumulation_steps == 1
    assert SupervisedLearning(
        gradient_accumulation_steps=4
    ).gradient_accumulation_steps == 4


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_gradient_accumulation_steps_are_rejected(value):
    with pytest.raises(ValueError):
        SupervisedLearning(gradient_accumulation_steps=value)


@pytest.mark.parametrize("value", [True, 2.5, "4"])
def test_non_integer_gradient_accumulation_steps_are_rejected(value):
    with pytest.raises(TypeError):
        SupervisedLearning(gradient_accumulation_steps=value)


def test_gradient_accumulation_waits_for_configured_micro_batches(
    model, batch
):
    algorithm = SupervisedLearning(gradient_accumulation_steps=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    first = algorithm.train_step(model, batch, optimizer)

    assert first["optimizer_step"] == 0.0
    assert first["accumulated_micro_batches"] == 1.0
    assert first["accumulated_tokens"] == 8.0
    assert all(
        torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )

    second = algorithm.train_step(model, batch, optimizer)

    assert second["optimizer_step"] == 1.0
    assert second["accumulated_micro_batches"] == 0.0
    assert second["accumulated_tokens"] == 0.0
    assert second["gradient_norm"] > 0
    assert any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )


def test_flush_accumulation_updates_partial_window(model, batch):
    algorithm = SupervisedLearning(gradient_accumulation_steps=3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    result = algorithm.train_step(model, batch, optimizer)

    assert result["optimizer_step"] == 0.0

    flushed = algorithm.flush_accumulation()

    assert flushed is not None
    assert flushed["optimizer_step"] == 1.0
    assert flushed["accumulated_micro_batches"] == 1.0
    assert flushed["accumulated_tokens"] == 8.0
    assert flushed["gradient_norm"] > 0
    assert any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )
    assert algorithm.flush_accumulation() is None


def test_flush_accumulation_without_pending_gradients_returns_none():
    algorithm = SupervisedLearning(gradient_accumulation_steps=2)
    assert algorithm.flush_accumulation() is None


def test_accumulation_matches_combined_batch_token_weighted_update():
    torch.manual_seed(123)
    combined_model = TinyLanguageModel()
    accumulated_model = TinyLanguageModel()
    accumulated_model.load_state_dict(combined_model.state_dict())

    batch_one = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "labels": torch.tensor([[1, 2, 3, 4]]),
    }
    batch_two = {
        "input_ids": torch.tensor([[4, 5, 6, 7]]),
        "labels": torch.tensor([[4, 5, -100, -100]]),
    }

    combined_batch = {
        "input_ids": torch.cat(
            [batch_one["input_ids"], batch_two["input_ids"]],
            dim=0,
        ),
        "labels": torch.cat(
            [batch_one["labels"], batch_two["labels"]],
            dim=0,
        ),
    }

    combined_optimizer = torch.optim.SGD(
        combined_model.parameters(), lr=0.05
    )
    accumulated_optimizer = torch.optim.SGD(
        accumulated_model.parameters(), lr=0.05
    )

    SupervisedLearning().train_step(
        combined_model,
        combined_batch,
        combined_optimizer,
    )

    algorithm = SupervisedLearning(gradient_accumulation_steps=2)
    first = algorithm.train_step(
        accumulated_model,
        batch_one,
        accumulated_optimizer,
    )
    second = algorithm.train_step(
        accumulated_model,
        batch_two,
        accumulated_optimizer,
    )

    assert first["optimizer_step"] == 0.0
    assert second["optimizer_step"] == 1.0

    for combined_parameter, accumulated_parameter in zip(
        combined_model.parameters(),
        accumulated_model.parameters(),
    ):
        assert torch.allclose(
            combined_parameter,
            accumulated_parameter,
            atol=1e-7,
            rtol=1e-6,
        )


def test_accumulation_rejects_different_model_while_window_is_pending(
    model, batch
):
    algorithm = SupervisedLearning(gradient_accumulation_steps=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    other_model = TinyLanguageModel()

    algorithm.train_step(model, batch, optimizer)

    with pytest.raises(RuntimeError, match="Cannot change models"):
        algorithm.train_step(other_model, batch, optimizer)


def test_accumulation_rejects_different_optimizer_while_window_is_pending(
    model, batch
):
    algorithm = SupervisedLearning(gradient_accumulation_steps=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    other_optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    algorithm.train_step(model, batch, optimizer)

    with pytest.raises(RuntimeError, match="Cannot change optimizers"):
        algorithm.train_step(model, batch, other_optimizer)


def test_gradient_clipping_is_applied_after_accumulation(model, batch):
    limit = 1e-4
    algorithm = SupervisedLearning(
        gradient_clip=limit,
        gradient_accumulation_steps=2,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    first = algorithm.train_step(model, batch, optimizer)
    assert first["optimizer_step"] == 0.0
    assert first["gradient_norm"] == 0.0

    second = algorithm.train_step(model, batch, optimizer)

    gradients = [
        parameter.grad.detach()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    actual_norm = torch.linalg.vector_norm(
        torch.stack([
            torch.linalg.vector_norm(gradient)
            for gradient in gradients
        ])
    )

    assert second["optimizer_step"] == 1.0
    assert second["gradient_norm"] > limit
    assert actual_norm <= limit * 1.001

def test_backward_failure_clears_pending_accumulation(
    model, batch, optimizer, monkeypatch
):
    algorithm = SupervisedLearning(gradient_accumulation_steps=2)

    first = algorithm.train_step(model, batch, optimizer)
    assert first["optimizer_step"] == 0.0

    original_backward = torch.Tensor.backward
    backward_calls = 0

    def failing_backward(tensor, *args, **kwargs):
        nonlocal backward_calls
        backward_calls += 1

        if backward_calls == 1:
            raise RuntimeError("Simulated backward failure.")

        return original_backward(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "backward", failing_backward)

    with pytest.raises(RuntimeError, match="Simulated backward failure"):
        algorithm.train_step(model, batch, optimizer)

    monkeypatch.undo()

    assert algorithm._accumulation_micro_batches == 0
    assert algorithm._accumulation_tokens == 0
    assert algorithm._accumulation_model is None
    assert algorithm._accumulation_optimizer is None
    assert all(parameter.grad is None for parameter in model.parameters())

    recovered = algorithm.train_step(model, batch, optimizer)
    assert recovered["optimizer_step"] == 0.0
    assert recovered["accumulated_micro_batches"] == 1.0


def test_optimizer_step_failure_clears_accumulation(
    model, batch, optimizer, monkeypatch
):
    algorithm = SupervisedLearning(gradient_accumulation_steps=2)

    first = algorithm.train_step(model, batch, optimizer)
    assert first["optimizer_step"] == 0.0

    def failing_step(*args, **kwargs):
        raise RuntimeError("Simulated optimizer failure.")

    monkeypatch.setattr(optimizer, "step", failing_step)

    with pytest.raises(RuntimeError, match="Simulated optimizer failure"):
        algorithm.train_step(model, batch, optimizer)

    monkeypatch.undo()

    assert algorithm._accumulation_micro_batches == 0
    assert algorithm._accumulation_tokens == 0
    assert algorithm._accumulation_model is None
    assert algorithm._accumulation_optimizer is None
    assert all(parameter.grad is None for parameter in model.parameters())

    recovered = algorithm.train_step(model, batch, optimizer)
    assert recovered["optimizer_step"] == 0.0
    assert recovered["accumulated_micro_batches"] == 1.0

# Mixed-precision training tests


def test_mixed_precision_defaults_to_fp32():
    algorithm = SupervisedLearning()

    assert algorithm.mixed_precision == "none"
    assert algorithm._grad_scaler is None


def test_mixed_precision_rejects_invalid_configuration():
    with pytest.raises(TypeError, match="must be a string"):
        SupervisedLearning(mixed_precision=123)

    with pytest.raises(ValueError, match="must be"):
        SupervisedLearning(mixed_precision="fp32")


def test_fp16_mixed_precision_rejects_cpu():
    algorithm = SupervisedLearning(mixed_precision="fp16")

    with pytest.raises(ValueError, match="requires a CUDA device"):
        algorithm._validate_mixed_precision_device(torch.device("cpu"))


def test_bf16_cpu_training_updates_parameters(batch):
    torch.manual_seed(42)
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    algorithm = SupervisedLearning(mixed_precision="bf16")

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    result = algorithm.train_step(model, batch, optimizer)

    changed = any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, model.parameters())
    )

    assert result["loss"] > 0
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert torch.isfinite(torch.tensor(result["gradient_norm"]))
    assert result["optimizer_step"] == 1.0
    assert result["optimizer_step_skipped"] == 0.0
    assert changed


def test_bf16_cpu_gradient_accumulation_and_clipping(batch):
    torch.manual_seed(42)
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    algorithm = SupervisedLearning(
        mixed_precision="bf16",
        gradient_accumulation_steps=2,
        gradient_clip=1.0,
    )

    first = algorithm.train_step(model, batch, optimizer)

    assert first["optimizer_step"] == 0.0
    assert first["accumulated_micro_batches"] == 1.0

    second = algorithm.train_step(model, batch, optimizer)

    assert second["optimizer_step"] == 1.0
    assert second["optimizer_step_skipped"] == 0.0
    assert torch.isfinite(torch.tensor(second["gradient_norm"]))
    assert algorithm._accumulation_micro_batches == 0
    assert algorithm._accumulation_tokens == 0


def test_bf16_cpu_flushes_incomplete_accumulation(batch):
    torch.manual_seed(42)
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    algorithm = SupervisedLearning(
        mixed_precision="bf16",
        gradient_accumulation_steps=3,
    )

    algorithm.train_step(model, batch, optimizer)

    result = algorithm.flush_accumulation()

    assert result is not None
    assert result["optimizer_step"] == 1.0
    assert result["optimizer_step_skipped"] == 0.0
    assert result["accumulated_micro_batches"] == 1.0
    assert result["accumulated_tokens"] == 8.0
    assert torch.isfinite(torch.tensor(result["gradient_norm"]))
    assert algorithm._accumulation_micro_batches == 0
    assert algorithm._accumulation_tokens == 0



# Mixed-precision failure-path regression tests

# Mixed-precision failure-path regression tests


def test_fp16_overflow_skips_update_and_clears_gradients():
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    algorithm = SupervisedLearning(mixed_precision="fp16")

    class FakeGradScaler:
        def __init__(self):
            self.step_calls = 0
            self.update_calls = 0

        def unscale_(self, optimizer):
            pass

        def step(self, optimizer):
            self.step_calls += 1

        def update(self):
            self.update_calls += 1

    scaler = FakeGradScaler()
    algorithm._get_grad_scaler = lambda: scaler

    for parameter in model.parameters():
        parameter.grad = torch.full_like(
            parameter,
            float("inf"),
        )

    algorithm._accumulation_micro_batches = 1
    algorithm._accumulation_tokens = 4
    algorithm._accumulation_model = model
    algorithm._accumulation_optimizer = optimizer

    gradient_norm, optimizer_updated = (
        algorithm._apply_accumulated_gradients(model, optimizer)
    )

    assert optimizer_updated is False
    assert gradient_norm == float("inf")
    assert scaler.step_calls == 1
    assert scaler.update_calls == 1
    assert all(parameter.grad is None for parameter in model.parameters())
    assert algorithm._accumulation_micro_batches == 0
    assert algorithm._accumulation_tokens == 0


def test_fp16_scaler_update_exception_is_not_retried():
    model = TinyLanguageModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    algorithm = SupervisedLearning(mixed_precision="fp16")

    class FakeGradScaler:
        def __init__(self):
            self.update_calls = 0

        def unscale_(self, optimizer):
            pass

        def get_scale(self):
            return 1024.0

        def step(self, optimizer):
            optimizer.step()

        def update(self):
            self.update_calls += 1
            raise RuntimeError("Simulated GradScaler update failure.")

    scaler = FakeGradScaler()
    algorithm._get_grad_scaler = lambda: scaler

    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)

    algorithm._accumulation_micro_batches = 1
    algorithm._accumulation_tokens = 4
    algorithm._accumulation_model = model
    algorithm._accumulation_optimizer = optimizer

    with pytest.raises(RuntimeError, match="Simulated GradScaler update failure"):
        algorithm._apply_accumulated_gradients(model, optimizer)

    assert scaler.update_calls == 1
    assert all(parameter.grad is None for parameter in model.parameters())
    assert algorithm._accumulation_micro_batches == 0
    assert algorithm._accumulation_tokens == 0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is unavailable.",
)
def test_fp16_cuda_training_updates_parameters(batch):
    torch.manual_seed(42)

    model = TinyLanguageModel().cuda()
    cuda_batch = {
        key: value.cuda()
        for key, value in batch.items()
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    algorithm = SupervisedLearning(mixed_precision="fp16")

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    result = algorithm.train_step(model, cuda_batch, optimizer)

    changed = any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, model.parameters())
    )

    assert result["loss"] > 0
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert torch.isfinite(torch.tensor(result["gradient_norm"]))
    assert result["optimizer_step"] == 1.0
    assert result["optimizer_step_skipped"] == 0.0
    assert changed


@pytest.mark.parametrize(
    "failure_kind",
    ["forward", "logits", "loss"],
)
def test_forward_and_loss_failures_clear_accumulation(
    model, batch, optimizer, monkeypatch, failure_kind
):
    algorithm = SupervisedLearning(gradient_accumulation_steps=2)
    original_forward = model.forward
    failure_calls = 0

    def failing_forward(input_ids):
        nonlocal failure_calls
        failure_calls += 1

        if failure_calls == 1:
            if failure_kind == "forward":
                raise RuntimeError("Simulated forward failure.")

            valid_logits = original_forward(input_ids)

            if failure_kind == "logits":
                return valid_logits[:, :-1, :]

            return valid_logits

        return original_forward(input_ids)

    monkeypatch.setattr(model, "forward", failing_forward)

    failing_batch = batch

    if failure_kind == "loss":
        failing_batch = {
            "input_ids": batch["input_ids"].clone(),
            "labels": batch["labels"].clone(),
        }
        vocab_size = original_forward(
            failing_batch["input_ids"]
        ).shape[-1]
        failing_batch["labels"][0, 1] = vocab_size

    with pytest.raises(
        (RuntimeError, ValueError, IndexError),
    ):
        algorithm.train_step(model, failing_batch, optimizer)

    assert algorithm._accumulation_micro_batches == 0
    assert algorithm._accumulation_tokens == 0
    assert algorithm._accumulation_model is None
    assert algorithm._accumulation_optimizer is None
    assert all(
        parameter.grad is None
        for parameter in model.parameters()
    )

    # A failed batch must not prevent a clean subsequent training attempt.
    recovered = algorithm.train_step(model, batch, optimizer)

    assert recovered["optimizer_step"] == 0.0
    assert recovered["accumulated_micro_batches"] == 1.0
    assert recovered["accumulated_tokens"] > 0
