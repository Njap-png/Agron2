"""Statistical and numerical methods for Agron."""

from .descriptive import (
    correlation,
    covariance,
    mean,
    median,
    quantile,
    standard_deviation,
    variance,
    z_scores,
)
from .differentiation import (
    numerical_derivative,
    numerical_gradient,
    numerical_jacobian,
)
from .distributions import (
    entropy,
    kl_divergence,
    log_softmax,
    normal_cdf,
    normal_pdf,
    softmax,
    student_t_cdf,
    student_t_pdf,
)
from .integration import simpson_rule, trapezoidal_rule
from .inference import (
    ConfidenceInterval,
    HypothesisTestResult,
    independent_t_test,
    mean_confidence_interval,
    one_proportion_z_test,
    one_sample_t_test,
    one_sample_z_test,
    paired_t_test,
    proportion_confidence_interval,
    welch_t_test,
)
from .linear_algebra import (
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
from .scaling import minmax_scale, standardize

__all__ = [
    "ConfidenceInterval",
    "HypothesisTestResult",
    "correlation",
    "covariance",
    "dot_product",
    "entropy",
    "independent_t_test",
    "kl_divergence",
    "log_softmax",
    "matrix_determinant",
    "matrix_inverse",
    "matrix_multiply",
    "matrix_transpose",
    "mean",
    "mean_confidence_interval",
    "median",
    "minmax_scale",
    "normal_cdf",
    "normal_pdf",
    "numerical_derivative",
    "numerical_gradient",
    "numerical_jacobian",
    "one_proportion_z_test",
    "one_sample_t_test",
    "one_sample_z_test",
    "paired_t_test",
    "proportion_confidence_interval",
    "quantile",
    "simpson_rule",
    "softmax",
    "solve_linear_system",
    "standard_deviation",
    "standardize",
    "student_t_cdf",
    "student_t_pdf",
    "trapezoidal_rule",
    "variance",
    "vector_add",
    "vector_norm",
    "vector_subtract",
    "welch_t_test",
    "z_scores",
]


