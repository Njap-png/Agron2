import pytest
import torch

from core.generation.sampling import (
    apply_temperature,
    greedy_select,
    sample_next_token,
    top_k_filter,
    top_p_filter,
)


class TestGreedySelect:
    def test_selects_highest_logit(self):
        logits = torch.tensor([[1.0, 5.0, 2.0]])
        assert greedy_select(logits).tolist() == [1]

    def test_supports_multiple_batch_rows(self):
        logits = torch.tensor([
            [1.0, 5.0, 2.0],
            [8.0, 3.0, 4.0],
            [1.0, 2.0, 9.0],
        ])
        assert greedy_select(logits).tolist() == [1, 0, 2]

    def test_handles_negative_logits(self):
        logits = torch.tensor([[-8.0, -2.0, -5.0]])
        assert greedy_select(logits).tolist() == [1]

    def test_handles_suppressed_tokens(self):
        logits = torch.tensor([[1.0, float("-inf"), 3.0]])
        assert greedy_select(logits).tolist() == [2]

    def test_ties_select_first_maximum(self):
        logits = torch.tensor([[3.0, 3.0, 1.0]])
        assert greedy_select(logits).tolist() == [0]


class TestApplyTemperature:
    def test_temperature_one_preserves_logits(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = apply_temperature(logits, 1.0)
        assert torch.equal(result, logits)

    def test_temperature_scales_logits(self):
        logits = torch.tensor([[2.0, 4.0, 6.0]])
        result = apply_temperature(logits, 2.0)
        assert torch.allclose(result, torch.tensor([[1.0, 2.0, 3.0]]))

    def test_low_temperature_increases_logit_magnitudes(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = apply_temperature(logits, 0.5)
        assert torch.allclose(result, torch.tensor([[2.0, 4.0, 6.0]]))

    def test_preserves_negative_infinity(self):
        logits = torch.tensor([[1.0, float("-inf"), 3.0]])
        result = apply_temperature(logits, 0.5)
        assert torch.isneginf(result[0, 1])

    @pytest.mark.parametrize("temperature", [0, -1, float("inf"), float("-inf"), float("nan")])
    def test_rejects_invalid_temperature(self, temperature):
        with pytest.raises(ValueError):
            apply_temperature(torch.tensor([[1.0, 2.0]]), temperature)

    @pytest.mark.parametrize("temperature", ["1.0", None, True])
    def test_rejects_non_numeric_temperature(self, temperature):
        with pytest.raises(TypeError):
            apply_temperature(torch.tensor([[1.0, 2.0]]), temperature)


class TestTopKFilter:
    def test_keeps_only_top_k_tokens(self):
        logits = torch.tensor([[1.0, 5.0, 3.0, 2.0]])
        result = top_k_filter(logits, 2)
        assert torch.isneginf(result[0, 0])
        assert result[0, 1] == 5.0
        assert result[0, 2] == 3.0
        assert torch.isneginf(result[0, 3])

    def test_top_k_one_keeps_only_best_token(self):
        logits = torch.tensor([[1.0, 5.0, 3.0]])
        result = top_k_filter(logits, 1)
        assert result.tolist() == [[float("-inf"), 5.0, float("-inf")]]

    def test_top_k_zero_disables_filter(self):
        logits = torch.tensor([[1.0, 5.0, 3.0]])
        result = top_k_filter(logits, 0)
        assert torch.equal(result, logits)
        assert result.data_ptr() != logits.data_ptr()

    def test_top_k_at_vocabulary_size_disables_filter(self):
        logits = torch.tensor([[1.0, 5.0, 3.0]])
        result = top_k_filter(logits, 3)
        assert torch.equal(result, logits)

    def test_top_k_above_vocabulary_size_disables_filter(self):
        logits = torch.tensor([[1.0, 5.0, 3.0]])
        result = top_k_filter(logits, 10)
        assert torch.equal(result, logits)

    def test_preserves_tied_tokens_at_threshold(self):
        logits = torch.tensor([[5.0, 3.0, 3.0, 1.0]])
        result = top_k_filter(logits, 2)
        assert torch.isfinite(result[0, :3]).tolist() == [True, True, True]
        assert torch.isneginf(result[0, 3])

    def test_filters_batch_rows_independently(self):
        logits = torch.tensor([
            [1.0, 5.0, 3.0],
            [8.0, 2.0, 4.0],
        ])
        result = top_k_filter(logits, 1)
        assert torch.isfinite(result).tolist() == [
            [False, True, False],
            [True, False, False],
        ]

    @pytest.mark.parametrize("top_k", [-1, 1.5, True, "2"])
    def test_rejects_invalid_top_k(self, top_k):
        expected = TypeError if isinstance(top_k, (float, bool, str)) else ValueError
        with pytest.raises(expected):
            top_k_filter(torch.tensor([[1.0, 2.0]]), top_k)


class TestTopPFilter:
    def test_top_p_one_preserves_all_logits(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = top_p_filter(logits, 1.0)
        assert torch.equal(result, logits)
        assert result.data_ptr() != logits.data_ptr()

    def test_small_top_p_keeps_highest_token(self):
        logits = torch.tensor([[1.0, 2.0, 10.0]])
        result = top_p_filter(logits, 0.5)
        assert torch.isneginf(result[0, :2]).all()
        assert result[0, 2] == 10.0

    def test_keeps_minimum_prefix_reaching_threshold(self):
        logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
        result = top_p_filter(logits, 0.8)
        assert torch.isfinite(result).sum().item() >= 1
        assert torch.isfinite(result[0, 0])

    def test_preserves_at_least_one_token(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = top_p_filter(logits, 0.01)
        assert torch.isfinite(result).sum().item() == 1
        assert result[0, 2] == 3.0

    def test_filters_batch_rows_independently(self):
        logits = torch.tensor([
            [1.0, 2.0, 10.0],
            [10.0, 2.0, 1.0],
        ])
        result = top_p_filter(logits, 0.5)
        assert torch.isfinite(result).sum(dim=-1).tolist() == [1, 1]
        assert torch.isfinite(result).tolist() == [
            [False, False, True],
            [True, False, False],
        ]

    @pytest.mark.parametrize("top_p", [0, -0.1, 1.1, float("inf"), float("nan")])
    def test_rejects_invalid_top_p(self, top_p):
        with pytest.raises(ValueError):
            top_p_filter(torch.tensor([[1.0, 2.0]]), top_p)

    @pytest.mark.parametrize("top_p", ["0.9", None, True])
    def test_rejects_non_numeric_top_p(self, top_p):
        with pytest.raises(TypeError):
            top_p_filter(torch.tensor([[1.0, 2.0]]), top_p)


class TestSampleNextToken:
    def test_samples_from_valid_distribution(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = sample_next_token(logits, temperature=1.0)
        assert result.shape == (1,)
        assert 0 <= result.item() < 3

    def test_top_k_one_always_selects_highest_token(self):
        logits = torch.tensor([[1.0, 5.0, 3.0]])
        result = sample_next_token(logits, top_k=1)
        assert result.tolist() == [1]

    def test_sampling_supports_batch_rows(self):
        logits = torch.tensor([
            [1.0, 2.0, 3.0],
            [8.0, 2.0, 1.0],
        ])
        result = sample_next_token(logits, top_k=1)
        assert result.tolist() == [2, 0]

    def test_seeded_generator_is_reproducible(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]]).repeat(20, 1)
        generator_a = torch.Generator().manual_seed(1234)
        generator_b = torch.Generator().manual_seed(1234)

        result_a = sample_next_token(logits, generator=generator_a)
        result_b = sample_next_token(logits, generator=generator_b)

        assert torch.equal(result_a, result_b)

    def test_sampling_respects_suppressed_tokens(self):
        logits = torch.tensor([[1.0, float("-inf"), 3.0]])
        generator = torch.Generator().manual_seed(42)
        result = sample_next_token(logits, generator=generator)
        assert result.item() != 1

    def test_rejects_all_suppressed_row(self):
        logits = torch.full((1, 3), float("-inf"))
        with pytest.raises(ValueError):
            sample_next_token(logits)

    def test_rejects_invalid_probability_distribution(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        with pytest.raises(ValueError):
            sample_next_token(logits, top_k=0, top_p=0)


class TestInputValidation:
    @pytest.mark.parametrize(
        "function,args",
        [
            (greedy_select, ()),
            (apply_temperature, (1.0,)),
            (top_k_filter, (1,)),
            (top_p_filter, (0.9,)),
            (sample_next_token, ()),
        ],
    )
    def test_rejects_non_tensor_logits(self, function, args):
        with pytest.raises(TypeError):
            function([[1.0, 2.0]], *args)

    @pytest.mark.parametrize(
        "logits",
        [
            torch.tensor([1.0, 2.0]),
            torch.tensor([[[1.0, 2.0]]]),
            torch.empty((0, 3)),
            torch.empty((2, 0)),
        ],
    )
    def test_rejects_invalid_logits_shape(self, logits):
        with pytest.raises(ValueError):
            greedy_select(logits)

    def test_rejects_integer_logits(self):
        with pytest.raises(TypeError):
            greedy_select(torch.tensor([[1, 2, 3]]))

    def test_rejects_nan_logits(self):
        with pytest.raises(ValueError):
            greedy_select(torch.tensor([[1.0, float("nan")]]))

    def test_rejects_positive_infinity(self):
        with pytest.raises(ValueError):
            greedy_select(torch.tensor([[1.0, float("inf")]]))

    def test_rejects_all_negative_infinity(self):
        with pytest.raises(ValueError):
            greedy_select(torch.tensor([[float("-inf"), float("-inf")]]))

    def test_allows_negative_infinity_when_some_tokens_are_valid(self):
        logits = torch.tensor([[float("-inf"), 2.0, 1.0]])
        assert greedy_select(logits).tolist() == [1]
from core.generation.sampling import (
    typical_filter,
    min_p_filter,
    epsilon_cutoff_filter,
    eta_cutoff_filter,
)


class TestTypicalFilter:
    def test_typical_p_one_preserves_logits(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = typical_filter(logits, 1.0)
        assert torch.equal(result, logits)
        assert result.data_ptr() != logits.data_ptr()

    def test_keeps_tokens_closest_to_entropy(self):
        probabilities = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
        logits = probabilities.log()
        result = typical_filter(logits, 0.5)
        assert torch.isfinite(result).tolist() == [
            [True, True, False, False]
        ]

    def test_preserves_at_least_one_token(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = typical_filter(logits, 0.01)
        assert torch.isfinite(result).sum().item() >= 1

    def test_filters_batch_rows_independently(self):
        logits = torch.tensor([
            [1.0, 2.0, 10.0],
            [10.0, 2.0, 1.0],
        ])
        result = typical_filter(logits, 0.5)
        assert torch.isfinite(result).sum(dim=-1).tolist() == [1, 1]

    @pytest.mark.parametrize("value", [0, -0.1, 1.1, float("inf"), float("nan")])
    def test_rejects_invalid_typical_p(self, value):
        with pytest.raises(ValueError):
            typical_filter(torch.tensor([[1.0, 2.0]]), value)

    @pytest.mark.parametrize("value", ["0.9", None, True])
    def test_rejects_non_numeric_typical_p(self, value):
        with pytest.raises(TypeError):
            typical_filter(torch.tensor([[1.0, 2.0]]), value)


class TestMinPFilter:
    def test_zero_disables_filter(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = min_p_filter(logits, 0.0)
        assert torch.equal(result, logits)
        assert result.data_ptr() != logits.data_ptr()

    def test_removes_tokens_below_relative_threshold(self):
        probabilities = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
        result = min_p_filter(probabilities.log(), 0.2)
        assert torch.isfinite(result).tolist() == [
            [True, True, True, False]
        ]

    def test_one_keeps_only_maximum_probability_ties(self):
        logits = torch.tensor([[5.0, 5.0, 2.0, 1.0]])
        result = min_p_filter(logits, 1.0)
        assert torch.isfinite(result).tolist() == [
            [True, True, False, False]
        ]

    def test_preserves_at_least_one_token(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = min_p_filter(logits, 0.99)
        assert torch.isfinite(result).sum().item() >= 1

    def test_filters_batch_rows_independently(self):
        logits = torch.tensor([
            [1.0, 5.0, 3.0],
            [8.0, 2.0, 4.0],
        ])
        result = min_p_filter(logits, 0.5)
        assert torch.isfinite(result).tolist() == [
            [False, True, False],
            [True, False, False],
        ]

    @pytest.mark.parametrize("value", [-0.1, 1.1, float("inf"), float("nan")])
    def test_rejects_invalid_min_p(self, value):
        with pytest.raises(ValueError):
            min_p_filter(torch.tensor([[1.0, 2.0]]), value)

    @pytest.mark.parametrize("value", ["0.2", None, True])
    def test_rejects_non_numeric_min_p(self, value):
        with pytest.raises(TypeError):
            min_p_filter(torch.tensor([[1.0, 2.0]]), value)


class TestEpsilonCutoffFilter:
    def test_zero_disables_filter(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = epsilon_cutoff_filter(logits, 0.0)
        assert torch.equal(result, logits)
        assert result.data_ptr() != logits.data_ptr()

    def test_removes_tokens_below_absolute_threshold(self):
        probabilities = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
        result = epsilon_cutoff_filter(probabilities.log(), 0.16)
        assert torch.isfinite(result).tolist() == [
            [True, True, False, False]
        ]

    def test_preserves_best_token_when_threshold_is_high(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = epsilon_cutoff_filter(logits, 0.99)
        assert torch.isfinite(result).sum().item() == 1
        assert torch.isfinite(result[0, 2])

    def test_filters_batch_rows_independently(self):
        logits = torch.tensor([
            [1.0, 2.0, 10.0],
            [10.0, 2.0, 1.0],
        ])
        result = epsilon_cutoff_filter(logits, 0.1)
        assert torch.isfinite(result).sum(dim=-1).tolist() == [1, 1]

    @pytest.mark.parametrize("value", [-0.1, 1.0, 1.1, float("inf"), float("nan")])
    def test_rejects_invalid_epsilon_cutoff(self, value):
        with pytest.raises(ValueError):
            epsilon_cutoff_filter(torch.tensor([[1.0, 2.0]]), value)

    @pytest.mark.parametrize("value", ["0.1", None, True])
    def test_rejects_non_numeric_epsilon_cutoff(self, value):
        with pytest.raises(TypeError):
            epsilon_cutoff_filter(torch.tensor([[1.0, 2.0]]), value)


class TestEtaCutoffFilter:
    def test_zero_disables_filter(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = eta_cutoff_filter(logits, 0.0)
        assert torch.equal(result, logits)
        assert result.data_ptr() != logits.data_ptr()

    def test_preserves_best_token(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        result = eta_cutoff_filter(logits, 0.5)
        assert torch.isfinite(result).sum().item() >= 1
        assert torch.isfinite(result[0, 2])

    def test_filters_batch_rows_independently(self):
        logits = torch.tensor([
            [1.0, 2.0, 10.0],
            [10.0, 2.0, 1.0],
        ])
        result = eta_cutoff_filter(logits, 0.5)
        assert torch.isfinite(result).sum(dim=-1).tolist() == [1, 1]

    def test_entropy_adaptive_threshold(self):
        probabilities = torch.tensor([
            [0.97, 0.01, 0.01, 0.01],
            [0.25, 0.25, 0.25, 0.25],
        ])
        logits = probabilities.log()
        result = eta_cutoff_filter(logits, 0.1)

        assert torch.isfinite(result).sum(dim=-1).tolist() == [1, 4]

    @pytest.mark.parametrize("value", [-0.1, 1.0, 1.1, float("inf"), float("nan")])
    def test_rejects_invalid_eta_cutoff(self, value):
        with pytest.raises(ValueError):
            eta_cutoff_filter(torch.tensor([[1.0, 2.0]]), value)

    @pytest.mark.parametrize("value", ["0.1", None, True])
    def test_rejects_non_numeric_eta_cutoff(self, value):
        with pytest.raises(TypeError):
            eta_cutoff_filter(torch.tensor([[1.0, 2.0]]), value)
