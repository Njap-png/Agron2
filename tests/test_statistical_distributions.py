import numpy as np
import pytest

from core.algorithms.statistical_numerical.distributions import (
    entropy,
    kl_divergence,
    log_softmax,
    normal_cdf,
    normal_pdf,
    softmax,
)


def test_standard_normal_pdf_at_zero():
    assert normal_pdf([0.0])[0] == pytest.approx(1.0 / np.sqrt(2.0 * np.pi))


def test_normal_pdf_with_custom_parameters():
    assert normal_pdf([2.0], mean=2.0, std=3.0)[0] == pytest.approx(
        1.0 / (3.0 * np.sqrt(2.0 * np.pi))
    )


def test_normal_cdf_known_values():
    result = normal_cdf([-1.0, 0.0, 1.0])
    np.testing.assert_allclose(result, [0.1586552539, 0.5, 0.8413447461], atol=1e-9)


def test_normal_cdf_custom_parameters():
    assert normal_cdf([5.0], mean=5.0, std=2.0)[0] == pytest.approx(0.5)


@pytest.mark.parametrize("function", [normal_pdf, normal_cdf])
def test_normal_functions_reject_invalid_standard_deviation(function):
    with pytest.raises(ValueError):
        function([0.0], std=0.0)


@pytest.mark.parametrize("function", [normal_pdf, normal_cdf])
def test_normal_functions_reject_nonfinite_mean(function):
    with pytest.raises(ValueError):
        function([0.0], mean=np.inf)


def test_softmax_probabilities_sum_to_one():
    result = softmax([1.0, 2.0, 3.0])
    assert np.sum(result) == pytest.approx(1.0)
    assert np.all(result > 0)


def test_softmax_is_stable_for_large_logits():
    result = softmax([10000.0, 10001.0, 10002.0])
    assert np.all(np.isfinite(result))
    assert np.sum(result) == pytest.approx(1.0)


def test_softmax_supports_axis():
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = softmax(values, axis=0)
    np.testing.assert_allclose(result.sum(axis=0), [1.0, 1.0])


def test_log_softmax_matches_log_of_softmax():
    values = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(log_softmax(values), np.log(softmax(values)))


def test_log_softmax_is_stable_for_large_logits():
    result = log_softmax([10000.0, 10001.0, 10002.0])
    assert np.all(np.isfinite(result))
    assert np.exp(result).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("function", [softmax, log_softmax])
def test_logit_functions_reject_invalid_axis(function):
    with pytest.raises((TypeError, ValueError)):
        function([[1.0, 2.0]], axis=2)


def test_entropy_of_uniform_distribution():
    assert entropy([0.25, 0.25, 0.25, 0.25]) == pytest.approx(np.log(4.0))


def test_entropy_with_base_two():
    assert entropy([0.5, 0.5], base=2) == pytest.approx(1.0)


def test_entropy_handles_zero_probabilities():
    assert entropy([1.0, 0.0]) == pytest.approx(0.0)


def test_entropy_supports_batches():
    result = entropy([[0.5, 0.5], [1.0, 0.0]])
    np.testing.assert_allclose(result, [np.log(2.0), 0.0])


def test_entropy_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        entropy([0.2, 0.2])


def test_entropy_rejects_negative_probabilities():
    with pytest.raises(ValueError):
        entropy([1.2, -0.2])


def test_entropy_rejects_invalid_log_base():
    with pytest.raises(ValueError):
        entropy([0.5, 0.5], base=1.0)


def test_kl_divergence_identical_distributions_is_zero():
    probabilities = [0.2, 0.3, 0.5]
    assert kl_divergence(probabilities, probabilities) == pytest.approx(0.0)


def test_kl_divergence_known_value():
    result = kl_divergence([0.5, 0.5], [0.25, 0.75])
    expected = 0.5 * np.log(2.0) + 0.5 * np.log(2.0 / 3.0)
    assert result == pytest.approx(expected)


def test_kl_divergence_with_base_two():
    assert kl_divergence([1.0, 0.0], [0.5, 0.5], base=2) == pytest.approx(1.0)


def test_kl_divergence_is_infinite_when_q_has_zero_mass():
    assert np.isinf(kl_divergence([1.0, 0.0], [0.0, 1.0]))


def test_kl_divergence_supports_batches():
    result = kl_divergence(
        [[0.5, 0.5], [1.0, 0.0]],
        [[0.5, 0.5], [0.5, 0.5]],
    )
    np.testing.assert_allclose(result, [0.0, np.log(2.0)])


def test_kl_divergence_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        kl_divergence([0.5, 0.5], [0.2, 0.3, 0.5])


def test_kl_divergence_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        kl_divergence([0.5, 0.5], [0.3, 0.3])


def test_kl_divergence_rejects_invalid_log_base():
    with pytest.raises(ValueError):
        kl_divergence([0.5, 0.5], [0.5, 0.5], base=1.0)


def test_probability_functions_return_float64():
    assert softmax([1, 2]).dtype == np.float64
    assert log_softmax([1, 2]).dtype == np.float64

def test_kl_divergence_handles_extremely_small_positive_q():
    result = kl_divergence([1.0, 0.0], [1e-320, 1.0])
    assert np.isfinite(result)
    assert result == pytest.approx(-np.log(1e-320))
