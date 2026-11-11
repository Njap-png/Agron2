import numpy as np
import pytest

from core.algorithms.statistical_numerical.distributions import (
    student_t_cdf,
    student_t_pdf,
)


def test_student_t_pdf_at_zero_with_one_degree_of_freedom():
    assert student_t_pdf([0.0], df=1)[0] == pytest.approx(1.0 / np.pi)


def test_student_t_pdf_at_zero_with_two_degrees_of_freedom():
    assert student_t_pdf([0.0], df=2)[0] == pytest.approx(
        1.0 / (2.0 * np.sqrt(2.0))
    )


def test_student_t_pdf_is_symmetric():
    result = student_t_pdf([-2.0, 0.0, 2.0], df=5)
    assert result[0] == pytest.approx(result[2])


def test_student_t_pdf_returns_float64():
    assert student_t_pdf([0.0, 1.0], df=5).dtype == np.float64


def test_student_t_cdf_at_zero():
    assert student_t_cdf([0.0], df=10)[0] == pytest.approx(0.5)


def test_student_t_cdf_is_symmetric():
    result = student_t_cdf([-1.5, 1.5], df=7)
    assert result[0] + result[1] == pytest.approx(1.0)


def test_student_t_cdf_known_value():
    assert student_t_cdf([1.0], df=1)[0] == pytest.approx(0.75)


def test_student_t_cdf_approaches_normal_for_large_df():
    values = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    result = student_t_cdf(values, df=100000)
    from core.algorithms.statistical_numerical.distributions import normal_cdf

    np.testing.assert_allclose(result, normal_cdf(values), atol=2e-5)


@pytest.mark.parametrize("function", [student_t_pdf, student_t_cdf])
@pytest.mark.parametrize("df", [0, -1, np.inf, np.nan])
def test_student_t_functions_reject_invalid_degrees_of_freedom(function, df):
    with pytest.raises((TypeError, ValueError)):
        function([0.0], df=df)


@pytest.mark.parametrize("function", [student_t_pdf, student_t_cdf])
def test_student_t_functions_reject_nonfinite_input(function):
    with pytest.raises(ValueError):
        function([np.nan], df=5)


def test_student_t_functions_support_scalar_input():
    pdf = student_t_pdf(0.0, df=5)
    cdf = student_t_cdf(0.0, df=5)

    assert np.isscalar(pdf)
    assert np.isscalar(cdf)
    assert pdf > 0
    assert cdf == pytest.approx(0.5)
