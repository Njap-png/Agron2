import pytest
import torch
from torch.utils.data import DataLoader

from core.learning.imitation.demonstrations import DemonstrationDataset


def test_dataset_stores_observations_and_actions():
    dataset = DemonstrationDataset(
        observations=[[1, 2], [3, 4]],
        actions=[0, 1],
        action_dim=2,
    )

    assert len(dataset) == 2
    assert dataset.observations.dtype == torch.float32
    assert dataset.actions.dtype == torch.long
    assert dataset.observations.device.type == "cpu"
    assert dataset.actions.device.type == "cpu"
    assert dataset.action_dim == 2


def test_dataset_returns_one_demonstration():
    dataset = DemonstrationDataset([[1.0, 2.0]], [1], action_dim=2)

    example = dataset[0]

    assert set(example) == {"observations", "actions"}
    assert torch.equal(example["observations"], torch.tensor([1.0, 2.0]))
    assert example["actions"].item() == 1


def test_dataset_supports_dataloader_batches():
    dataset = DemonstrationDataset(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        [0, 1, 0],
        action_dim=2,
    )

    batch = next(iter(DataLoader(dataset, batch_size=2)))

    assert batch["observations"].shape == (2, 2)
    assert batch["actions"].shape == (2,)
    assert batch["observations"].dtype == torch.float32
    assert batch["actions"].dtype == torch.long


def test_dataset_accepts_tensor_inputs():
    dataset = DemonstrationDataset(
        torch.tensor([[1, 2], [3, 4]]),
        torch.tensor([0, 1]),
        action_dim=2,
    )

    assert len(dataset) == 2


def test_dataset_does_not_modify_original_tensors():
    observations = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    actions = torch.tensor([0, 1])

    dataset = DemonstrationDataset(observations, actions, action_dim=2)

    dataset.observations[0, 0] = 99.0
    dataset.actions[0] = 1

    assert observations[0, 0].item() == 1.0
    assert actions[0].item() == 0


def test_dataset_rejects_invalid_action_dimension_type():
    with pytest.raises(TypeError):
        DemonstrationDataset([[1.0]], [0], action_dim=True)


def test_dataset_rejects_non_positive_action_dimension():
    with pytest.raises(ValueError):
        DemonstrationDataset([[1.0]], [0], action_dim=0)


def test_dataset_rejects_non_numeric_observations():
    with pytest.raises(TypeError):
        DemonstrationDataset([["invalid"]], [0])


def test_dataset_rejects_boolean_observations():
    with pytest.raises(TypeError):
        DemonstrationDataset([[True, False]], [0])


def test_dataset_rejects_complex_observations():
    with pytest.raises(TypeError):
        DemonstrationDataset([[1 + 2j]], [0])


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_dataset_rejects_non_finite_observations(invalid_value):
    with pytest.raises(ValueError):
        DemonstrationDataset([[1.0, invalid_value]], [0])


def test_dataset_rejects_one_dimensional_observations():
    with pytest.raises(ValueError):
        DemonstrationDataset([1.0, 2.0], [0, 1])


def test_dataset_rejects_empty_dataset():
    with pytest.raises(ValueError):
        DemonstrationDataset([], [])


def test_dataset_rejects_zero_observation_dimension():
    with pytest.raises(ValueError):
        DemonstrationDataset([[]], [0])


def test_dataset_rejects_mismatched_sample_counts():
    with pytest.raises(ValueError):
        DemonstrationDataset([[1.0], [2.0]], [0])


def test_dataset_rejects_non_integer_actions():
    with pytest.raises(TypeError):
        DemonstrationDataset([[1.0]], [0.5])


def test_dataset_rejects_boolean_actions():
    with pytest.raises(TypeError):
        DemonstrationDataset([[1.0]], [True])


def test_dataset_rejects_multidimensional_actions():
    with pytest.raises(ValueError):
        DemonstrationDataset([[1.0], [2.0]], [[0], [1]])


def test_dataset_rejects_negative_actions():
    with pytest.raises(ValueError):
        DemonstrationDataset([[1.0]], [-1])


def test_dataset_rejects_actions_outside_configured_range():
    with pytest.raises(ValueError):
        DemonstrationDataset([[1.0]], [2], action_dim=2)


def test_dataset_accepts_action_range_without_action_dim():
    dataset = DemonstrationDataset([[1.0], [2.0]], [0, 5])

    assert dataset.action_dim is None
    assert dataset.actions.tolist() == [0, 5]