import math


class GANEarlyStopping:
    """Track GAN evaluation metrics and decide when to stop training."""

    METRICS = {
        "feature_mean": "feature_mean_l2_distance",
        "feature_std": "feature_std_l2_distance",
        "diversity": "feature_diversity_ratio",
    }

    def __init__(
        self,
        metric="feature_mean",
        patience=5,
        min_delta=0.0,
    ):
        if metric not in self.METRICS:
            raise ValueError(
                f"metric must be one of {tuple(self.METRICS)}"
            )

        if (
            isinstance(patience, bool)
            or not isinstance(patience, int)
            or patience <= 0
        ):
            raise ValueError("patience must be a positive integer")

        if (
            isinstance(min_delta, bool)
            or not isinstance(min_delta, (int, float))
            or not math.isfinite(min_delta)
            or min_delta < 0
        ):
            raise ValueError("min_delta must be finite and non-negative")

        self.metric = metric
        self.patience = patience
        self.min_delta = float(min_delta)

        self.best_value = None
        self.best_epoch = None
        self.bad_epochs = 0
        self.should_stop = False

    def _score(self, value):
        if self.metric == "diversity":
            return abs(value - 1.0)

        return value

    def update(self, evaluation):
        if not isinstance(evaluation, dict):
            raise TypeError("evaluation must be a dictionary")

        field = self.METRICS[self.metric]

        if field not in evaluation:
            raise ValueError(f"evaluation is missing {field}")

        value = evaluation[field]

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{field} must be finite and non-negative")

        epoch = evaluation.get("epoch")

        if (
            isinstance(epoch, bool)
            or not isinstance(epoch, (int, float))
            or not math.isfinite(epoch)
            or epoch <= 0
            or not float(epoch).is_integer()
        ):
            raise ValueError("epoch must be a positive integer")

        score = self._score(float(value))

        improved = (
            self.best_value is None
            or score < self._score(self.best_value) - self.min_delta
        )

        if improved:
            self.best_value = float(value)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1

        self.should_stop = self.bad_epochs >= self.patience

        return {
            "metric": self.metric,
            "value": float(value),
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "improved": improved,
            "should_stop": self.should_stop,
        }

    def state_dict(self):
        return {
            "metric": self.metric,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            raise TypeError("state must be a dictionary")

        expected = {
            "metric",
            "patience",
            "min_delta",
            "best_value",
            "best_epoch",
            "bad_epochs",
            "should_stop",
        }

        if set(state) != expected:
            raise ValueError("early-stopping state has invalid fields")

        replacement = GANEarlyStopping(
            metric=state["metric"],
            patience=state["patience"],
            min_delta=state["min_delta"],
        )

        best_value = state["best_value"]
        best_epoch = state["best_epoch"]
        bad_epochs = state["bad_epochs"]
        should_stop = state["should_stop"]

        if best_value is not None and (
            isinstance(best_value, bool)
            or not isinstance(best_value, (int, float))
            or not math.isfinite(best_value)
            or best_value < 0
        ):
            raise ValueError("best_value is invalid")

        if best_epoch is not None and (
            isinstance(best_epoch, bool)
            or not isinstance(best_epoch, int)
            or best_epoch <= 0
        ):
            raise ValueError("best_epoch is invalid")

        if (
            isinstance(bad_epochs, bool)
            or not isinstance(bad_epochs, int)
            or bad_epochs < 0
        ):
            raise ValueError("bad_epochs is invalid")

        if not isinstance(should_stop, bool):
            raise TypeError("should_stop must be a boolean")

        if (best_value is None) != (best_epoch is None):
            raise ValueError("best value and epoch must be set together")

        if should_stop != (bad_epochs >= replacement.patience):
            raise ValueError("should_stop is inconsistent with bad_epochs")

        replacement.best_value = (
            None if best_value is None else float(best_value)
        )
        replacement.best_epoch = best_epoch
        replacement.bad_epochs = bad_epochs
        replacement.should_stop = should_stop

        self.__dict__.update(replacement.__dict__)
