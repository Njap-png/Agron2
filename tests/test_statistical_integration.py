import numpy as np
import pytest

from core.algorithms.statistical_numerical.integration import (
    simpson_rule,
    trapezoidal_rule,
)


# Trapezoidal integration

def test_trapezoidal_rule_integrates_constant():
    result = trapezoidal_rule(lambda x: 5.0, 0.0, 3.0)
    assert result == pytest.approx(15.0, rel=1e-10)


def test_trapezoidal_rule_integrates_linear_function():
    result = trapezoidal_rule(lambda x: 2.0 * x + 1.0, 0.0, 4.0)
    assert result == pytest.approx(20.0, rel=1e-10)


def test_trapezoidal_rule_approximates_quadratic():
    result = trapezoidal_rule(lambda x: x**2, 0.0, 1.0, intervals=10000)
    assert result == pytest.approx(1.0 / 3.0, rel=1e-7)


def test_trapezoidal_rule_supports_reversed_bounds():
    result = trapezoidal_rule(lambda x: x, 1.0, 0.0)
    assert result == pytest.approx(-0.5, rel=1e-10)


def test_trapezoidal_rule_zero_width_interval():
    result = trapezoidal_rule(lambda x: x**2, 2.0, 2.0)
    assert result == 0.0


# Simpson integration

def test_simpson_rule_integrates_constant():
    result = simpson_rule(lambda x: 5.0, 0.0, 3.0)
    assert result == pytest.approx(15.0, rel=1e-10)


def test_simpson_rule_integrates_linear_function():
    result = simpson_rule(lambda x: 2.0 * x + 1.0, 0.0, 4.0)
    assert result == pytest.approx(20.0, rel=1e-10)


def test_simpson_rule_integrates_quadratic_exactly():
    result = simpson_rule(lambda x: x**2, 0.0, 3.0)
    assert result == pytest.approx(9.0, rel=1e-10)


def test_simpson_rule_integrates_cubic_exactly():
    result = simpson_rule(lambda x: x**3, 0.0, 2.0)
    assert result == pytest.approx(4.0, rel=1e-10)


def test_simpson_rule_approximates_sine():
    result = simpson_rule(np.sin, 0.0, np.pi, intervals=400)
    assert result == pytest.approx(2.0, rel=1e-10)


def test_simpson_rule_supports_reversed_bounds():
    result = simpson_rule(lambda x: x**2, 3.0, 0.0)
    assert result == pytest.approx(-9.0, rel=1e-10)


def test_simpson_rule_zero_width_interval():
    result = simpson_rule(lambda x: x**2, 2.0, 2.0)
    assert result == 0.0


# Input validation

@pytest.mark.parametrize("method", [trapezoidal_rule, simpson_rule])
def test_integration_rejects_non_callable(method):
    with pytest.raises(TypeError):
        method(None, 0.0, 1.0)


@pytest.mark.parametrize("method", [trapezoidal_rule, simpson_rule])
def test_integration_rejects_non_finite_bounds(method):
    with pytest.raises(ValueError):
        method(lambda x: x, np.nan, 1.0)

    with pytest.raises(ValueError):
        method(lambda x: x, 0.0, np.inf)


@pytest.mark.parametrize("method", [trapezoidal_rule, simpson_rule])
def test_integration_rejects_non_numeric_bounds(method):
    with pytest.raises(TypeError):
        method(lambda x: x, "invalid", 1.0)


@pytest.mark.parametrize("method", [trapezoidal_rule, simpson_rule])
def test_integration_rejects_invalid_interval_count(method):
    with pytest.raises(ValueError):
        method(lambda x: x, 0.0, 1.0, intervals=0)

    with pytest.raises(ValueError):
        method(lambda x: x, 0.0, 1.0, intervals=-2)

    with pytest.raises(TypeError):
        method(lambda x: x, 0.0, 1.0, intervals=2.5)


def test_simpson_rule_requires_even_interval_count():
    with pytest.raises(ValueError):
        simpson_rule(lambda x: x**2, 0.0, 1.0, intervals=3)


@pytest.mark.parametrize("method", [trapezoidal_rule, simpson_rule])
def test_integration_rejects_non_finite_function_output(method):
    with pytest.raises(ValueError):
        method(lambda x: np.nan, 0.0, 1.0)


@pytest.mark.parametrize("method", [trapezoidal_rule, simpson_rule])
def test_integration_rejects_non_scalar_function_output(method):
    with pytest.raises(ValueError):
        method(lambda x: np.array([x, x]), 0.0, 1.0)

