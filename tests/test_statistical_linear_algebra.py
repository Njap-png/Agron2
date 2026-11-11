import numpy as np
import pytest

from core.algorithms.statistical_numerical.linear_algebra import (
    dot_product,
    matrix_determinant,
    matrix_inverse,
    matrix_multiply,
    matrix_transpose,
    solve_linear_system,
    vector_add,
    vector_norm,
    vector_subtract,
)


# Vector operations

def test_vector_add():
    np.testing.assert_array_equal(
        vector_add([1, 2], [3, 4]), [4, 6]
    )


def test_vector_subtract():
    np.testing.assert_array_equal(
        vector_subtract([5, 7], [2, 3]), [3, 4]
    )


def test_dot_product():
    assert dot_product([1, 2, 3], [4, 5, 6]) == pytest.approx(32.0)


def test_vector_norm():
    assert vector_norm([3, 4]) == pytest.approx(5.0)


def test_vector_norm_supports_other_orders():
    assert vector_norm([3, 4], ord=1) == pytest.approx(7.0)


def test_vector_operations_reject_different_lengths():
    with pytest.raises(ValueError):
        vector_add([1, 2], [1, 2, 3])

    with pytest.raises(ValueError):
        dot_product([1, 2], [1])


def test_vector_operations_reject_non_vector_inputs():
    with pytest.raises(ValueError):
        vector_add([[1, 2]], [[3, 4]])


# Matrix operations

def test_matrix_multiply():
    result = matrix_multiply(
        [[1, 2], [3, 4]],
        [[5, 6], [7, 8]],
    )
    np.testing.assert_allclose(result, [[19, 22], [43, 50]])


def test_matrix_transpose():
    result = matrix_transpose([[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(result, [[1, 4], [2, 5], [3, 6]])


def test_matrix_determinant():
    assert matrix_determinant([[4, 7], [2, 6]]) == pytest.approx(10.0)


def test_matrix_inverse():
    result = matrix_inverse([[4, 7], [2, 6]])
    np.testing.assert_allclose(
        result,
        [[0.6, -0.7], [-0.2, 0.4]],
        atol=1e-12,
    )


def test_solve_linear_system():
    solution = solve_linear_system(
        [[3, 1], [1, 2]],
        [9, 8],
    )
    np.testing.assert_allclose(solution, [2, 3], atol=1e-12)


def test_matrix_multiply_rejects_incompatible_dimensions():
    with pytest.raises(ValueError):
        matrix_multiply([[1, 2]], [[1, 2]])


def test_determinant_rejects_non_square_matrix():
    with pytest.raises(ValueError):
        matrix_determinant([[1, 2, 3], [4, 5, 6]])


def test_inverse_rejects_singular_matrix():
    with pytest.raises(np.linalg.LinAlgError):
        matrix_inverse([[1, 2], [2, 4]])


def test_linear_solver_rejects_singular_matrix():
    with pytest.raises(np.linalg.LinAlgError):
        solve_linear_system([[1, 2], [2, 4]], [3, 6])


# Input validation

@pytest.mark.parametrize(
    "operation,args",
    [
        (vector_add, ([1, np.nan], [2, 3])),
        (vector_subtract, ([1, np.inf], [2, 3])),
        (dot_product, ([1, 2], [3, np.nan])),
        (vector_norm, ([1, np.inf],)),
        (matrix_multiply, ([[1, np.nan]], [[2], [3]])),
        (matrix_transpose, ([[1, np.inf]],)),
        (matrix_determinant, ([[1, np.nan], [2, 3]],)),
        (matrix_inverse, ([[1, np.inf], [2, 3]],)),
        (solve_linear_system, ([[1, 2], [3, 4]], [5, np.nan])),
    ],
)
def test_operations_reject_non_finite_values(operation, args):
    with pytest.raises(ValueError):
        operation(*args)


def test_operations_reject_non_numeric_values():
    with pytest.raises(TypeError):
        vector_add(["invalid"], ["values"])


def test_vector_add_does_not_modify_inputs():
    first = np.array([1.0, 2.0])
    second = np.array([3.0, 4.0])
    first_before = first.copy()
    second_before = second.copy()

    vector_add(first, second)

    np.testing.assert_array_equal(first, first_before)
    np.testing.assert_array_equal(second, second_before)


def test_matrix_inverse_is_numerically_correct():
    matrix = np.array([[4.0, 7.0], [2.0, 6.0]])
    identity = matrix @ matrix_inverse(matrix)
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-12)
