import numpy as np
import pytest

from core.algorithms.statistical_numerical.differentiation import (
    numerical_derivative,
    numerical_gradient,
    numerical_jacobian,
)


# Numerical derivatives

def test_numerical_derivative_of_polynomial():
    result = numerical_derivative(lambda x: x**2, 3.0)
    assert result == pytest.approx(6.0, rel=1e-6)


def test_numerical_derivative_of_sine():
    result = numerical_derivative(np.sin, 0.5)
    assert result == pytest.approx(np.cos(0.5), rel=1e-6)


def test_numerical_derivative_of_exponential():
    result = numerical_derivative(np.exp, 1.0)
    assert result == pytest.approx(np.e, rel=1e-6)


def test_numerical_derivative_supports_custom_step():
    result = numerical_derivative(lambda x: x**3, 2.0, step=1e-4)
    assert result == pytest.approx(12.0, rel=1e-6)


def test_numerical_derivative_rejects_non_callable():
    with pytest.raises(TypeError):
        numerical_derivative(5, 2.0)


def test_numerical_derivative_rejects_invalid_step():
    with pytest.raises(ValueError):
        numerical_derivative(lambda x: x**2, 2.0, step=0)

    with pytest.raises(ValueError):
        numerical_derivative(lambda x: x**2, 2.0, step=-0.1)


def test_numerical_derivative_rejects_non_finite_point():
    with pytest.raises(ValueError):
        numerical_derivative(lambda x: x**2, np.inf)


def test_numerical_derivative_rejects_non_finite_function_output():
    with pytest.raises(ValueError):
        numerical_derivative(lambda x: np.nan, 2.0)


# Numerical gradients

def test_numerical_gradient_of_quadratic():
    function = lambda x: x[0] ** 2 + 3 * x[1] ** 2
    result = numerical_gradient(function, [2.0, 4.0])
    np.testing.assert_allclose(result, [4.0, 24.0], rtol=1e-6)


def test_numerical_gradient_of_multivariable_function():
    function = lambda x: x[0] * x[1] + x[0] ** 2
    result = numerical_gradient(function, [2.0, 3.0])
    np.testing.assert_allclose(result, [7.0, 2.0], rtol=1e-6)


def test_numerical_gradient_supports_custom_step():
    result = numerical_gradient(
        lambda x: x[0] ** 2 + x[1] ** 2,
        [3.0, 4.0],
        step=1e-4,
    )
    np.testing.assert_allclose(result, [6.0, 8.0], rtol=1e-6)


def test_numerical_gradient_rejects_non_vector_point():
    with pytest.raises(ValueError):
        numerical_gradient(lambda x: np.sum(x**2), [[1.0, 2.0]])


def test_numerical_gradient_rejects_non_scalar_output():
    with pytest.raises(ValueError):
        numerical_gradient(lambda x: x, [1.0, 2.0])


# Numerical Jacobians

def test_numerical_jacobian_of_vector_function():
    function = lambda x: np.array([
        x[0] ** 2 + x[1],
        x[0] * x[1],
    ])
    result = numerical_jacobian(function, [2.0, 3.0])
    expected = np.array([
        [4.0, 1.0],
        [3.0, 2.0],
    ])
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_numerical_jacobian_supports_custom_step():
    function = lambda x: np.array([x[0] ** 2, x[1] ** 3])
    result = numerical_jacobian(function, [2.0, 3.0], step=1e-4)
    expected = np.array([[4.0, 0.0], [0.0, 27.0]])
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-8)


def test_numerical_jacobian_rejects_empty_output():
    with pytest.raises(ValueError):
        numerical_jacobian(lambda x: np.array([]), [1.0, 2.0])


def test_numerical_jacobian_rejects_non_finite_output():
    with pytest.raises(ValueError):
        numerical_jacobian(lambda x: np.array([x[0], np.inf]), [1.0, 2.0])


# Input validation and numerical safety

def test_differentiation_rejects_non_numeric_points():
    with pytest.raises(TypeError):
        numerical_derivative(lambda x: x**2, "invalid")

    with pytest.raises(TypeError):
        numerical_gradient(lambda x: np.sum(x**2), ["invalid"])


def test_differentiation_does_not_modify_input():
    point = np.array([2.0, 3.0])
    original = point.copy()

    numerical_gradient(lambda x: np.sum(x**2), point)

    np.testing.assert_array_equal(point, original)


def test_numerical_gradient_rejects_non_finite_point():
    with pytest.raises(ValueError):
        numerical_gradient(lambda x: np.sum(x**2), [1.0, np.nan])


def test_numerical_jacobian_rejects_non_callable():
    with pytest.raises(TypeError):
        numerical_jacobian(None, [1.0, 2.0])
