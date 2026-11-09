import pytest
import torch

from core.interfaces import BaseLearningAlgorithmInterface
from core.learning.reinforcement.ppo import PPO


def make_ppo(**kwargs):
    defaults = {
        "observation_dim": 4,
        "action_dim": 2,
        "update_epochs": 2,
        "minibatch_size": 4,
        "seed": 42,
    }
    defaults.update(kwargs)
    return PPO(**defaults)


def test_ppo_inherits_base_learning_interface():
    assert issubclass(PPO, BaseLearningAlgorithmInterface)


def test_ppo_has_correct_algorithm_name():
    assert PPO.learning_algorithm_name == "ppo"


def test_ppo_initializes_unconfigured():
    ppo = PPO()

    assert not ppo.is_configured
    assert ppo.network is None
    assert ppo.optimizer is None


def test_ppo_configures_network():
    ppo = make_ppo()

    assert ppo.is_configured
    assert ppo.observation_dim == 4
    assert ppo.action_dim == 2
    assert ppo.network is not None
    assert ppo.optimizer is not None


def test_ppo_rejects_partial_dimensions():
    with pytest.raises(ValueError):
        PPO(observation_dim=4)


def test_ppo_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        PPO(observation_dim=0, action_dim=2)


def test_ppo_rejects_duplicate_configuration():
    ppo = make_ppo()

    with pytest.raises(RuntimeError):
        ppo.configure(4, 2)


def test_ppo_rejects_invalid_learning_rate():
    with pytest.raises(ValueError):
        PPO(learning_rate=0)


def test_ppo_rejects_invalid_gamma():
    with pytest.raises(ValueError):
        PPO(gamma=1.1)


def test_ppo_rejects_invalid_clip_epsilon():
    with pytest.raises(ValueError):
        PPO(clip_epsilon=0)


def test_ppo_rejects_invalid_value_coefficient():
    with pytest.raises(ValueError):
        PPO(value_coef=-1)


def test_ppo_rejects_invalid_entropy_coefficient():
    with pytest.raises(ValueError):
        PPO(entropy_coef=-1)


def test_ppo_rejects_invalid_update_epochs():
    with pytest.raises(ValueError):
        PPO(update_epochs=0)


def test_ppo_rejects_invalid_minibatch_size():
    with pytest.raises(ValueError):
        PPO(minibatch_size=0)


def test_ppo_rejects_invalid_gradient_clip():
    with pytest.raises(ValueError):
        PPO(gradient_clip=0)


def test_ppo_rejects_invalid_continuous_flag():
    with pytest.raises(TypeError):
        PPO(continuous=1)


def test_ppo_rejects_invalid_seed():
    with pytest.raises(TypeError):
        PPO(seed=1.5)


def test_ppo_rejects_unavailable_cuda():
    if not torch.cuda.is_available():
        with pytest.raises(ValueError):
            PPO(device="cuda")


def test_ppo_action_selection_requires_configuration():
    ppo = PPO()

    with pytest.raises(RuntimeError):
        ppo.select_action([0.0, 0.0])


def test_ppo_selects_discrete_action():
    ppo = make_ppo()

    action, log_probability, value = ppo.select_action(
        [0.1, 0.2, 0.3, 0.4]
    )

    assert isinstance(action, int)
    assert 0 <= action < 2
    assert isinstance(log_probability, float)
    assert isinstance(value, float)


def test_ppo_selects_deterministic_discrete_action():
    ppo = make_ppo()

    first = ppo.select_action(
        [0.1, 0.2, 0.3, 0.4],
        deterministic=True,
    )
    second = ppo.select_action(
        [0.1, 0.2, 0.3, 0.4],
        deterministic=True,
    )

    assert first == second


def test_ppo_selects_continuous_action():
    ppo = make_ppo(continuous=True, action_dim=3)

    action, log_probability, value = ppo.select_action(
        [0.1, 0.2, 0.3, 0.4]
    )

    assert isinstance(action, list)
    assert len(action) == 3
    assert all(isinstance(item, float) for item in action)
    assert isinstance(log_probability, float)
    assert isinstance(value, float)


def test_ppo_selects_deterministic_continuous_action():
    ppo = make_ppo(continuous=True, action_dim=2)

    first = ppo.select_action(
        [0.1, 0.2, 0.3, 0.4],
        deterministic=True,
    )
    second = ppo.select_action(
        [0.1, 0.2, 0.3, 0.4],
        deterministic=True,
    )

    assert first == second


def test_ppo_rejects_invalid_deterministic_flag():
    ppo = make_ppo()

    with pytest.raises(TypeError):
        ppo.select_action(
            [0.1, 0.2, 0.3, 0.4],
            deterministic=1,
        )


def test_ppo_rejects_wrong_observation_shape():
    ppo = make_ppo()

    with pytest.raises(ValueError):
        ppo.select_action([0.1, 0.2])


def test_ppo_rejects_non_finite_observation():
    ppo = make_ppo()

    with pytest.raises(ValueError):
        ppo.select_action([0.1, float("nan"), 0.3, 0.4])


def test_ppo_remember_stores_transition():
    ppo = make_ppo()

    action, log_probability, value = ppo.select_action(
        [0.1, 0.2, 0.3, 0.4]
    )

    ppo.remember(
        observation=[0.1, 0.2, 0.3, 0.4],
        action=action,
        reward=1.0,
        log_probability=log_probability,
        value=value,
        next_observation=[0.2, 0.3, 0.4, 0.5],
    )

    assert len(ppo.rollout_buffer) == 1


def test_ppo_remember_supports_continuous_actions():
    ppo = make_ppo(continuous=True, action_dim=2)

    action, log_probability, value = ppo.select_action(
        [0.1, 0.2, 0.3, 0.4]
    )

    ppo.remember(
        observation=[0.1, 0.2, 0.3, 0.4],
        action=action,
        reward=1.0,
        log_probability=log_probability,
        value=value,
        next_observation=[0.2, 0.3, 0.4, 0.5],
    )

    assert len(ppo.rollout_buffer) == 1


def test_ppo_remember_preserves_termination():
    ppo = make_ppo()

    action, log_probability, value = ppo.select_action(
        [0.1, 0.2, 0.3, 0.4]
    )

    ppo.remember(
        [0.1, 0.2, 0.3, 0.4],
        action,
        1.0,
        log_probability,
        value,
        [0.2, 0.3, 0.4, 0.5],
        terminated=True,
    )

    assert ppo.rollout_buffer.terminated == [True]


def test_ppo_remember_preserves_truncation():
    ppo = make_ppo()

    action, log_probability, value = ppo.select_action(
        [0.1, 0.2, 0.3, 0.4]
    )

    ppo.remember(
        [0.1, 0.2, 0.3, 0.4],
        action,
        1.0,
        log_probability,
        value,
        [0.2, 0.3, 0.4, 0.5],
        truncated=True,
    )

    assert ppo.rollout_buffer.truncated == [True]


def test_ppo_update_returns_none_without_experience():
    ppo = make_ppo()

    assert ppo.update() is None


def test_ppo_train_step_alias_returns_none_without_experience():
    ppo = make_ppo()

    assert ppo.train_step() is None


def test_ppo_reset_rollout_clears_experience():
    ppo = make_ppo()

    action, log_probability, value = ppo.select_action(
        [0.1, 0.2, 0.3, 0.4]
    )

    ppo.remember(
        [0.1, 0.2, 0.3, 0.4],
        action,
        1.0,
        log_probability,
        value,
        [0.2, 0.3, 0.4, 0.5],
    )

    ppo.reset_rollout()

    assert len(ppo.rollout_buffer) == 0

def collect_rollout(ppo, count=8):
    """Collect a small rollout using the PPO policy."""

    for index in range(count):
        observation = [
            float(index) / count,
            0.2,
            0.3,
            0.4,
        ]

        next_observation = [
            float(index + 1) / count,
            0.2,
            0.3,
            0.4,
        ]

        action, log_probability, value = ppo.select_action(observation)

        ppo.remember(
            observation=observation,
            action=action,
            reward=1.0 if index % 2 == 0 else -0.2,
            log_probability=log_probability,
            value=value,
            next_observation=next_observation,
            terminated=index == count - 1,
        )


def test_ppo_performs_discrete_training_update():
    ppo = make_ppo()
    collect_rollout(ppo)

    metrics = ppo.update()

    assert metrics is not None
    assert metrics["updates"] == 1.0
    assert metrics["minibatches"] == 4.0
    assert len(ppo.rollout_buffer) == 0


def test_ppo_performs_continuous_training_update():
    ppo = make_ppo(continuous=True, action_dim=2)
    collect_rollout(ppo)

    metrics = ppo.update()

    assert metrics is not None
    assert metrics["updates"] == 1.0
    assert len(ppo.rollout_buffer) == 0


def test_ppo_training_metrics_are_finite():
    ppo = make_ppo()
    collect_rollout(ppo)

    metrics = ppo.update()

    assert metrics is not None

    for name, value in metrics.items():
        assert torch.isfinite(torch.tensor(value)), name


def test_ppo_training_changes_network_parameters():
    ppo = make_ppo()

    before = [
        parameter.detach().clone()
        for parameter in ppo.network.parameters()
    ]

    collect_rollout(ppo)
    ppo.update()

    after = list(ppo.network.parameters())

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )


def test_ppo_training_changes_continuous_actor_parameters():
    ppo = make_ppo(continuous=True, action_dim=2)

    before = [
        parameter.detach().clone()
        for parameter in ppo.network.actor.parameters()
    ]

    collect_rollout(ppo)
    ppo.update()

    after = list(ppo.network.actor.parameters())

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )


def test_ppo_training_changes_critic_parameters():
    ppo = make_ppo()

    before = [
        parameter.detach().clone()
        for parameter in ppo.network.critic.parameters()
    ]

    collect_rollout(ppo)
    ppo.update()

    after = list(ppo.network.critic.parameters())

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )


def test_ppo_update_increments_update_count():
    ppo = make_ppo()

    collect_rollout(ppo)
    ppo.update()

    assert ppo.update_count == 1

    collect_rollout(ppo)
    ppo.update()

    assert ppo.update_count == 2


def test_ppo_can_train_multiple_rollouts():
    ppo = make_ppo()

    collect_rollout(ppo)
    first_metrics = ppo.update()

    collect_rollout(ppo)
    second_metrics = ppo.update()

    assert first_metrics is not None
    assert second_metrics is not None
    assert ppo.update_count == 2
    assert len(ppo.rollout_buffer) == 0


def test_ppo_uses_one_minibatch_for_small_rollout():
    ppo = make_ppo(minibatch_size=64, update_epochs=3)

    collect_rollout(ppo, count=3)
    metrics = ppo.update()

    assert metrics["minibatches"] == 3.0


def test_ppo_supports_disabled_advantage_normalization():
    ppo = make_ppo(normalize_advantages=False)

    collect_rollout(ppo)
    metrics = ppo.update()

    assert metrics is not None
    assert torch.isfinite(torch.tensor(metrics["loss"]))


def test_ppo_supports_disabled_gradient_clipping():
    ppo = make_ppo(gradient_clip=None)

    collect_rollout(ppo)
    metrics = ppo.update()

    assert metrics is not None
    assert torch.isfinite(torch.tensor(metrics["gradient_norm"]))


def test_ppo_training_leaves_network_in_training_mode():
    ppo = make_ppo()

    collect_rollout(ppo)
    ppo.update()

    assert ppo.network.training


def test_ppo_update_clears_buffer_only_after_successful_update():
    ppo = make_ppo()

    collect_rollout(ppo)

    assert len(ppo.rollout_buffer) == 8

    metrics = ppo.update()

    assert metrics is not None
    assert len(ppo.rollout_buffer) == 0

@pytest.mark.parametrize("invalid_action", [-1, 2, 5])
def test_ppo_rejects_out_of_range_discrete_action(invalid_action):
    ppo = make_ppo()

    with pytest.raises(ValueError):
        ppo.remember(
            [0.1, 0.2, 0.3, 0.4],
            invalid_action,
            1.0,
            -0.5,
            0.5,
            [0.2, 0.3, 0.4, 0.5],
        )

    assert len(ppo.rollout_buffer) == 0


@pytest.mark.parametrize("invalid_action", [1.5, True, "1"])
def test_ppo_rejects_invalid_discrete_action_type(invalid_action):
    ppo = make_ppo()

    with pytest.raises((TypeError, ValueError)):
        ppo.remember(
            [0.1, 0.2, 0.3, 0.4],
            invalid_action,
            1.0,
            -0.5,
            0.5,
            [0.2, 0.3, 0.4, 0.5],
        )

    assert len(ppo.rollout_buffer) == 0


def test_ppo_rejects_wrong_continuous_action_shape():
    ppo = make_ppo(continuous=True, action_dim=3)

    with pytest.raises(ValueError):
        ppo.remember(
            [0.1, 0.2, 0.3, 0.4],
            [0.1, 0.2],
            1.0,
            -0.5,
            0.5,
            [0.2, 0.3, 0.4, 0.5],
        )

    assert len(ppo.rollout_buffer) == 0


def test_ppo_rejects_scalar_continuous_action():
    ppo = make_ppo(continuous=True, action_dim=2)

    with pytest.raises(ValueError):
        ppo.remember(
            [0.1, 0.2, 0.3, 0.4],
            0.5,
            1.0,
            -0.5,
            0.5,
            [0.2, 0.3, 0.4, 0.5],
        )

    assert len(ppo.rollout_buffer) == 0


@pytest.mark.parametrize(
    "invalid_action",
    [
        [float("nan"), 0.2],
        [0.1, float("inf")],
    ],
)
def test_ppo_rejects_non_finite_continuous_action(invalid_action):
    ppo = make_ppo(continuous=True, action_dim=2)

    with pytest.raises(ValueError):
        ppo.remember(
            [0.1, 0.2, 0.3, 0.4],
            invalid_action,
            1.0,
            -0.5,
            0.5,
            [0.2, 0.3, 0.4, 0.5],
        )

    assert len(ppo.rollout_buffer) == 0


def test_ppo_accepts_valid_torch_integer_discrete_action():
    ppo = make_ppo()

    ppo.remember(
        [0.1, 0.2, 0.3, 0.4],
        torch.tensor(1, dtype=torch.long),
        1.0,
        -0.5,
        0.5,
        [0.2, 0.3, 0.4, 0.5],
    )

    assert len(ppo.rollout_buffer) == 1
    assert ppo.rollout_buffer.actions[0].item() == 1


def test_ppo_same_seed_produces_identical_initial_parameters():
    first = make_ppo(seed=123)
    second = make_ppo(seed=123)

    first_parameters = list(first.network.parameters())
    second_parameters = list(second.network.parameters())

    assert len(first_parameters) == len(second_parameters)

    for first_parameter, second_parameter in zip(
        first_parameters, second_parameters
    ):
        assert torch.equal(first_parameter, second_parameter)


def test_ppo_same_seed_produces_identical_stochastic_actions():
    first = make_ppo(seed=123)
    second = make_ppo(seed=123)

    observation = [0.1, 0.2, 0.3, 0.4]

    first_actions = [
        first.select_action(observation)
        for _ in range(10)
    ]
    second_actions = [
        second.select_action(observation)
        for _ in range(10)
    ]

    assert first_actions == second_actions


def test_ppo_same_seed_produces_identical_continuous_actions():
    first = make_ppo(seed=123, continuous=True, action_dim=3)
    second = make_ppo(seed=123, continuous=True, action_dim=3)

    observation = [0.1, 0.2, 0.3, 0.4]

    first_actions = [
        first.select_action(observation)
        for _ in range(10)
    ]
    second_actions = [
        second.select_action(observation)
        for _ in range(10)
    ]

    assert first_actions == second_actions


def test_ppo_seeded_initialization_preserves_global_random_state():
    global_state = torch.random.get_rng_state().clone()

    make_ppo(seed=123)

    assert torch.equal(torch.random.get_rng_state(), global_state)



def test_ppo_rejects_non_finite_gradient_norm_before_optimizer_step(monkeypatch):
    ppo = make_ppo()
    collect_rollout(ppo)

    optimizer_step_calls = []

    def invalid_gradient_norm(*args, **kwargs):
        return torch.tensor(float("inf"))

    def track_optimizer_step(*args, **kwargs):
        optimizer_step_calls.append(True)

    monkeypatch.setattr(
        torch.nn.utils,
        "clip_grad_norm_",
        invalid_gradient_norm,
    )
    monkeypatch.setattr(
        ppo.optimizer,
        "step",
        track_optimizer_step,
    )

    with pytest.raises(ValueError, match="non-finite gradient norm"):
        ppo.update()

    assert optimizer_step_calls == []
    assert len(ppo.rollout_buffer) == 8


def test_ppo_rejects_non_finite_parameters_after_optimizer_step(monkeypatch):
    ppo = make_ppo()
    collect_rollout(ppo)

    original_step = ppo.optimizer.step

    def corrupt_parameters(*args, **kwargs):
        result = original_step(*args, **kwargs)

        with torch.no_grad():
            next(ppo.network.parameters()).fill_(float("nan"))

        return result

    monkeypatch.setattr(
        ppo.optimizer,
        "step",
        corrupt_parameters,
    )

    with pytest.raises(ValueError, match="non-finite parameters"):
        ppo.update()

    assert len(ppo.rollout_buffer) == 8



def test_ppo_rolls_back_partial_update_when_later_minibatch_fails(
    monkeypatch,
):
    ppo = make_ppo()
    collect_rollout(ppo)

    original_parameters = {
        name: parameter.detach().clone()
        for name, parameter in ppo.network.named_parameters()
    }

    original_optimizer_state = ppo.optimizer.state_dict()
    original_evaluate_actions = ppo.network.evaluate_actions

    calls = []

    def fail_on_second_minibatch(*args, **kwargs):
        calls.append(True)

        if len(calls) == 2:
            raise RuntimeError("Simulated second-minibatch failure.")

        return original_evaluate_actions(*args, **kwargs)

    monkeypatch.setattr(
        ppo.network,
        "evaluate_actions",
        fail_on_second_minibatch,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated second-minibatch failure",
    ):
        ppo.update()

    assert len(calls) == 2

    for name, parameter in ppo.network.named_parameters():
        assert torch.equal(parameter, original_parameters[name])

    assert ppo.optimizer.state_dict() == original_optimizer_state
    assert len(ppo.rollout_buffer) == 8
    assert ppo.update_count == 0



def test_ppo_rejects_non_finite_optimizer_state_and_rolls_back(
    monkeypatch,
):
    ppo = make_ppo()
    collect_rollout(ppo)

    original_parameters = {
        name: parameter.detach().clone()
        for name, parameter in ppo.network.named_parameters()
    }

    original_optimizer_state = ppo.optimizer.state_dict()
    original_step = ppo.optimizer.step
    corrupted = []

    def corrupt_optimizer_state(*args, **kwargs):
        result = original_step(*args, **kwargs)

        if not corrupted:
            for state in ppo.optimizer.state.values():
                for value in state.values():
                    if torch.is_tensor(value) and value.is_floating_point():
                        value.fill_(float("nan"))
                        corrupted.append(True)
                        break

                if corrupted:
                    break

        return result

    monkeypatch.setattr(
        ppo.optimizer,
        "step",
        corrupt_optimizer_state,
    )

    with pytest.raises(
        ValueError,
        match="non-finite optimizer state",
    ):
        ppo.update()

    assert corrupted

    for name, parameter in ppo.network.named_parameters():
        assert torch.equal(parameter, original_parameters[name])

    restored_optimizer_state = ppo.optimizer.state_dict()

    assert restored_optimizer_state == original_optimizer_state
    assert len(ppo.rollout_buffer) == 8
    assert ppo.update_count == 0



def test_ppo_rejects_non_finite_approximate_kl_and_rolls_back(
    monkeypatch,
):
    ppo = make_ppo()
    collect_rollout(ppo)

    original_parameters = {
        name: parameter.detach().clone()
        for name, parameter in ppo.network.named_parameters()
    }

    original_evaluate_actions = ppo.network.evaluate_actions

    def produce_infinite_log_ratio(*args, **kwargs):
        log_probabilities, values, entropy = original_evaluate_actions(
            *args, **kwargs
        )

        return (
            log_probabilities + float("inf"),
            values,
            entropy,
        )

    monkeypatch.setattr(
        ppo.network,
        "evaluate_actions",
        produce_infinite_log_ratio,
    )

    monkeypatch.setattr(
        torch,
        "exp",
        lambda value: torch.ones_like(value),
    )

    with pytest.raises(
        ValueError,
        match="non-finite metric.*approx_kl",
    ):
        ppo.update()

    for name, parameter in ppo.network.named_parameters():
        assert torch.equal(parameter, original_parameters[name])

    assert len(ppo.rollout_buffer) == 8
    assert ppo.update_count == 0



def test_ppo_rejects_non_finite_accumulated_metrics_and_rolls_back(
    monkeypatch,
):
    ppo = make_ppo()
    collect_rollout(ppo)

    original_parameters = {
        name: parameter.detach().clone()
        for name, parameter in ppo.network.named_parameters()
    }

    original_item = torch.Tensor.item

    def overflowing_entropy_item(tensor, *args, **kwargs):
        if tensor.numel() == 1 and tensor.dtype == torch.float32:
            return 1.0e308

        return original_item(tensor, *args, **kwargs)

    monkeypatch.setattr(
        torch.Tensor,
        "item",
        overflowing_entropy_item,
    )

    with pytest.raises(
        ValueError,
        match="non-finite accumulated metric",
    ):
        ppo.update()

    for name, parameter in ppo.network.named_parameters():
        assert torch.equal(parameter, original_parameters[name])

    assert len(ppo.rollout_buffer) == 8
    assert ppo.update_count == 0



@pytest.mark.parametrize("initial_mode", [True, False])
def test_ppo_remember_preserves_network_training_mode(initial_mode):
    ppo = make_ppo()
    ppo.network.train(initial_mode)

    ppo.remember(
        observation=[0.1, 0.2, 0.3, 0.4],
        action=1,
        reward=1.0,
        log_probability=-0.5,
        value=0.5,
        next_observation=[0.2, 0.3, 0.4, 0.5],
    )

    assert ppo.network.training is initial_mode



@pytest.mark.parametrize("initial_mode", [True, False])
def test_ppo_select_action_preserves_network_training_mode(initial_mode):
    ppo = make_ppo()
    ppo.network.train(initial_mode)

    ppo.select_action([0.1, 0.2, 0.3, 0.4])

    assert ppo.network.training is initial_mode



@pytest.mark.parametrize("initial_mode", [True, False])
def test_ppo_select_action_restores_network_mode_after_failure(
    initial_mode, monkeypatch
):
    ppo = make_ppo()
    ppo.network.train(initial_mode)

    def fail_act(*args, **kwargs):
        raise RuntimeError("Simulated action inference failure.")

    monkeypatch.setattr(ppo.network, "act", fail_act)

    with pytest.raises(RuntimeError, match="Simulated action inference failure"):
        ppo.select_action([0.1, 0.2, 0.3, 0.4])

    assert ppo.network.training is initial_mode


@pytest.mark.parametrize("initial_mode", [True, False])
def test_ppo_remember_restores_network_mode_after_failure(
    initial_mode, monkeypatch
):
    ppo = make_ppo()
    ppo.network.train(initial_mode)

    def fail_forward(*args, **kwargs):
        raise RuntimeError("Simulated value inference failure.")

    monkeypatch.setattr(ppo.network, "forward", fail_forward)

    with pytest.raises(RuntimeError, match="Simulated value inference failure"):
        ppo.remember(
            observation=[0.1, 0.2, 0.3, 0.4],
            action=1,
            reward=1.0,
            log_probability=-0.5,
            value=0.5,
            next_observation=[0.2, 0.3, 0.4, 0.5],
        )

    assert ppo.network.training is initial_mode



def test_ppo_remember_does_not_append_transition_after_inference_failure(
    monkeypatch,
):
    ppo = make_ppo()

    original_size = len(ppo.rollout_buffer)

    def fail_forward(*args, **kwargs):
        raise RuntimeError("Simulated value inference failure.")

    monkeypatch.setattr(ppo.network, "forward", fail_forward)

    with pytest.raises(RuntimeError, match="Simulated value inference failure"):
        ppo.remember(
            observation=[0.1, 0.2, 0.3, 0.4],
            action=1,
            reward=1.0,
            log_probability=-0.5,
            value=0.5,
            next_observation=[0.2, 0.3, 0.4, 0.5],
        )

    assert len(ppo.rollout_buffer) == original_size
    assert ppo.rollout_buffer.observations == []
    assert ppo.rollout_buffer.actions == []
    assert ppo.rollout_buffer.rewards == []


@pytest.mark.parametrize(
    ("metadata", "expected_error"),
    [
        ({"reward": float("nan")}, ValueError),
        ({"value": float("inf")}, ValueError),
        ({"log_probability": "invalid"}, TypeError),
        ({"terminated": 1}, TypeError),
        ({"truncated": 0}, TypeError),
    ],
)
def test_ppo_remember_rejects_invalid_metadata_before_inference(
    metadata,
    expected_error,
    monkeypatch,
):
    ppo = make_ppo()
    inference_calls = []

    def track_forward(*args, **kwargs):
        inference_calls.append(True)
        raise AssertionError("Network inference should not run.")

    monkeypatch.setattr(ppo.network, "forward", track_forward)

    transition = {
        "observation": [0.1, 0.2, 0.3, 0.4],
        "action": 1,
        "reward": 1.0,
        "log_probability": -0.5,
        "value": 0.5,
        "next_observation": [0.2, 0.3, 0.4, 0.5],
    }
    transition.update(metadata)

    with pytest.raises(expected_error):
        ppo.remember(**transition)

    assert inference_calls == []
    assert len(ppo.rollout_buffer) == 0

@pytest.mark.parametrize(
    ("observation", "expected_error"),
    [
        ([[0.1, 0.2, 0.3, 0.4]], ValueError),
        ("not numeric", TypeError),
        ([0.1, 0.2, float("inf"), 0.4], ValueError),
        ([0.1, 0.2, float("-inf"), 0.4], ValueError),
        ([True, False, True, False], TypeError),
        (torch.tensor([True, False, True, False]), TypeError),
        ([1, 0, 1, 0], None),
        ([0.1 + 0.2j, 0.2, 0.3, 0.4], TypeError),
    ],
)
def test_ppo_observation_validation_edge_cases(
    observation,
    expected_error,
):
    ppo = make_ppo()

    if expected_error is None:
        prepared = ppo._prepare_observation(observation)
        assert prepared.shape == (4,)
        assert prepared.dtype == torch.float32
    else:
        with pytest.raises(expected_error):
            ppo._prepare_observation(observation)
