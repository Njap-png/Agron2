"""Gaussian Process regression for Bayesian optimization."""

from __future__ import annotations

from numbers import Real

import numpy as np


class GaussianProcess:
    """Gaussian Process regressor with an RBF kernel.

    The noise parameter represents observation-noise variance.
    Predictive uncertainty describes the latent function, excluding
    additional observation noise.
    """

    def __init__(
        self,
        length_scale: float = 1.0,
        noise: float = 1e-6,
        jitter: float = 1e-10,
        max_jitter_attempts: int = 8,
    ) -> None:
        self.length_scale = self._validate_positive(
            length_scale, "length_scale"
        )
        self.noise = self._validate_positive(noise, "noise")
        self.jitter = self._validate_positive(jitter, "jitter")

        if isinstance(max_jitter_attempts, bool) or not isinstance(
            max_jitter_attempts, int
        ):
            raise TypeError("max_jitter_attempts must be an integer.")

        if max_jitter_attempts <= 0:
            raise ValueError("max_jitter_attempts must be positive.")

        self.max_jitter_attempts = max_jitter_attempts
        self._fitted = False
        self._x_train: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._y_scale: float = 1.0
        self._alpha: np.ndarray | None = None
        self._cholesky: np.ndarray | None = None
        self._feature_count: int | None = None
        self._used_jitter: float | None = None

    @staticmethod
    def _validate_positive(value: object, name: str) -> float:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (Real, np.integer, np.floating)
        ):
            raise TypeError(f"{name} must be a real number.")

        normalized = float(value)

        if not np.isfinite(normalized):
            raise ValueError(f"{name} must be finite.")

        if normalized <= 0:
            raise ValueError(f"{name} must be positive.")

        return normalized

    @staticmethod
    def _validate_inputs(
        X: object,
        y: object | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        try:
            features = np.asarray(X, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError("X must contain numeric values.") from exc

        if features.ndim != 2:
            raise ValueError("X must be a two-dimensional matrix.")

        if features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError("X must contain samples and features.")

        if not np.all(np.isfinite(features)):
            raise ValueError("X must contain only finite values.")

        features = np.array(features, dtype=np.float64, copy=True)

        if y is None:
            return features, None

        try:
            targets = np.asarray(y, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError("y must contain numeric values.") from exc

        if targets.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")

        if targets.shape[0] != features.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")

        if not np.all(np.isfinite(targets)):
            raise ValueError("y must contain only finite values.")

        return features, np.array(targets, dtype=np.float64, copy=True)

    def _kernel(
        self,
        X1: np.ndarray,
        X2: np.ndarray,
    ) -> np.ndarray:
        """Compute an RBF kernel without squared-norm cancellation."""
        squared_distances = np.zeros(
            (X1.shape[0], X2.shape[0]),
            dtype=np.float64,
        )

        with np.errstate(over="ignore", invalid="ignore"):
            for feature_index in range(X1.shape[1]):
                differences = (
                    X1[:, feature_index, None]
                    - X2[None, :, feature_index]
                )
                scaled_differences = differences / self.length_scale
                squared_distances += scaled_differences * scaled_differences

        kernel = np.exp(-0.5 * squared_distances)

        if not np.all(np.isfinite(kernel)):
            raise FloatingPointError(
                "RBF kernel calculation produced non-finite values."
            )

        return kernel

    def fit(self, X: object, y: object) -> GaussianProcess:
        """Fit the Gaussian Process to observed samples."""
        features, targets = self._validate_inputs(X, y)

        assert targets is not None

        # Normalize targets so linear algebra operates on a safe scale.
        target_scale = float(np.max(np.abs(targets)))

        if target_scale == 0.0:
            target_scale = 1.0

        normalized_targets = targets / target_scale
        normalized_mean = float(np.mean(normalized_targets))
        centered_targets = normalized_targets - normalized_mean

        covariance = self._kernel(features, features)
        identity = np.eye(features.shape[0], dtype=np.float64)

        current_jitter = self.jitter
        cholesky = None

        for _ in range(self.max_jitter_attempts):
            regularized_covariance = (
                covariance + (self.noise + current_jitter) * identity
            )

            try:
                cholesky = np.linalg.cholesky(regularized_covariance)
                break
            except np.linalg.LinAlgError:
                current_jitter *= 10.0

        if cholesky is None:
            raise np.linalg.LinAlgError(
                "Gaussian Process covariance could not be stabilized "
                "with the configured jitter attempts."
            )

        intermediate = np.linalg.solve(cholesky, centered_targets)
        alpha = np.linalg.solve(cholesky.T, intermediate)

        if not np.all(np.isfinite(alpha)):
            raise FloatingPointError(
                "Gaussian Process fitting produced non-finite coefficients."
            )

        # Update state only after a successful fit.
        self._x_train = features
        self._y_mean = normalized_mean
        self._y_scale = target_scale
        self._alpha = alpha
        self._cholesky = cholesky
        self._feature_count = features.shape[1]
        self._used_jitter = current_jitter
        self._fitted = True

        return self

    def predict(
        self,
        X: object,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return predictive means and latent-function standard deviations."""
        if not self._fitted:
            raise RuntimeError(
                "Gaussian Process must be fitted before prediction."
            )

        features, _ = self._validate_inputs(X)

        if features.shape[1] != self._feature_count:
            raise ValueError(
                "Prediction feature count must match the training feature count."
            )

        assert self._x_train is not None
        assert self._alpha is not None
        assert self._cholesky is not None

        cross_covariance = self._kernel(features, self._x_train)

        normalized_means = (
            self._y_mean + cross_covariance @ self._alpha
        )
        means = normalized_means * self._y_scale

        projected = np.linalg.solve(
            self._cholesky,
            cross_covariance.T,
        )

        variances = 1.0 - np.sum(projected * projected, axis=0)
        variances = np.maximum(variances, 0.0)
        standard_deviations = np.sqrt(variances) * self._y_scale

        if not (
            np.all(np.isfinite(means))
            and np.all(np.isfinite(standard_deviations))
        ):
            raise FloatingPointError(
                "Gaussian Process prediction produced non-finite values."
            )

        return means, standard_deviations

    @property
    def is_fitted(self) -> bool:
        """Whether the Gaussian Process has been successfully fitted."""
        return self._fitted

    @property
    def used_jitter(self) -> float | None:
        """Numerical jitter used by the most recent successful fit."""
        return self._used_jitter
