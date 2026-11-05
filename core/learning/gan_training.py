from pathlib import Path

import torch

from core.learning.gan_trainer import GANTrainer
from core.reproducibility import ReproducibilityManager


class GANTrainingRunner:
    """Runs a GANTrainer over multiple epochs and batches."""

    def __init__(self, trainer: GANTrainer):
        if not isinstance(trainer, GANTrainer):
            raise TypeError("trainer must be a GANTrainer")

        self.trainer = trainer
        self.history: list[dict[str, float]] = []
        self.evaluation_history: list[dict[str, float]] = []
        self.advanced_evaluation_history: list[dict[str, float]] = []
        self.early_stopping = None

    @staticmethod
    def _validate_path(value, name):
        if value is None:
            return

        if not isinstance(value, (str, bytes)) and not hasattr(
            value, "__fspath__"
        ):
            raise TypeError(f"{name} must be a valid filesystem path")

    def fit(
        self,
        data: torch.Tensor,
        epochs: int,
        batch_size: int,
        shuffle: bool = True,
        checkpoint_path=None,
        progress_callback=None,
        seed=None,
        deterministic=None,
        evaluator=None,
        evaluation_data=None,
        evaluation_interval: int = 1,
        evaluation_csv_path=None,
        advanced_evaluation_csv_path=None,
        early_stopping_metric: str | None = None,
        early_stopping_patience: int = 5,
        early_stopping_min_delta: float = 0.0,
        best_checkpoint_path=None,
        restore_best: bool = False,
    ) -> list[dict[str, float]]:
        if not isinstance(data, torch.Tensor):
            raise TypeError("data must be a torch.Tensor")

        if data.ndim != 2 or data.shape[1] != self.trainer.model.data_dim:
            raise ValueError(
                f"data must have shape [samples, {self.trainer.model.data_dim}]"
            )

        if data.shape[0] == 0:
            raise ValueError("data must not be empty")

        if not data.is_floating_point():
            raise TypeError("data must have a floating-point dtype")

        if not torch.isfinite(data).all():
            raise ValueError("data must contain only finite values")

        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")

        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a boolean")

        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("progress_callback must be callable")

        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("seed must be an integer or None")
            if seed < 0:
                raise ValueError("seed must be non-negative")

        if deterministic is not None and not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a boolean or None")

        if deterministic is not None and seed is None:
            raise ValueError("seed must be supplied when deterministic is set")

        self._validate_path(checkpoint_path, "checkpoint_path")
        self._validate_path(evaluation_csv_path, "evaluation_csv_path")
        self._validate_path(advanced_evaluation_csv_path, "advanced_evaluation_csv_path")
        self._validate_path(best_checkpoint_path, "best_checkpoint_path")

        if not isinstance(restore_best, bool):
            raise TypeError("restore_best must be a boolean")

        if seed is not None:
            ReproducibilityManager.set_seed(
                seed,
                deterministic=False if deterministic is None else deterministic,
            )

        if evaluator is not None:
            from core.learning.gan_evaluation import GANEvaluator

            if not isinstance(evaluator, GANEvaluator):
                raise TypeError("evaluator must be a GANEvaluator")

            if evaluator.model is not self.trainer.model:
                raise ValueError("evaluator must use the trainer's GAN model")

            if not isinstance(evaluation_data, torch.Tensor):
                raise TypeError(
                    "evaluation_data must be a torch.Tensor when evaluator is set"
                )

            if (
                evaluation_data.ndim != 2
                or evaluation_data.shape[1] != self.trainer.model.data_dim
            ):
                raise ValueError(
                    "evaluation_data must have shape "
                    f"[samples, {self.trainer.model.data_dim}]"
                )

            if evaluation_data.shape[0] == 0:
                raise ValueError("evaluation_data must not be empty")

            if (
                advanced_evaluation_csv_path is not None
                and evaluation_data.shape[0] < 2
            ):
                raise ValueError(
                    "advanced evaluation requires at least two samples"
                )

            if not evaluation_data.is_floating_point():
                raise TypeError(
                    "evaluation_data must have a floating-point dtype"
                )

            if not torch.isfinite(evaluation_data).all():
                raise ValueError(
                    "evaluation_data must contain only finite values"
                )

            if (
                isinstance(evaluation_interval, bool)
                or not isinstance(evaluation_interval, int)
                or evaluation_interval <= 0
            ):
                raise ValueError(
                    "evaluation_interval must be a positive integer"
                )

        elif evaluation_data is not None:
            raise ValueError("evaluation_data requires an evaluator")

        elif evaluation_csv_path is not None:
            raise ValueError("evaluation_csv_path requires an evaluator")

        elif advanced_evaluation_csv_path is not None:
            raise ValueError(
                "evaluator is required for advanced evaluation"
            )

        if early_stopping_metric is not None:
            if evaluator is None:
                raise ValueError(
                    "early stopping requires an evaluator and evaluation_data"
                )

            if best_checkpoint_path is None:
                raise ValueError(
                    "best_checkpoint_path is required when early stopping is enabled"
                )

            from core.learning.gan_early_stopping import GANEarlyStopping

            requested_stopper = GANEarlyStopping(
                metric=early_stopping_metric,
                patience=early_stopping_patience,
                min_delta=early_stopping_min_delta,
            )

            if self.early_stopping is None:
                self.early_stopping = requested_stopper
            else:
                current_state = self.early_stopping.state_dict()
                requested_state = requested_stopper.state_dict()

                for key in ("metric", "patience", "min_delta"):
                    if current_state[key] != requested_state[key]:
                        raise ValueError(
                            "Early-stopping settings do not match the "
                            "restored checkpoint"
                        )

        elif best_checkpoint_path is not None:
            raise ValueError(
                "best_checkpoint_path requires early_stopping_metric"
            )

        elif restore_best:
            raise ValueError(
                "restore_best requires early stopping and best_checkpoint_path"
            )

        if restore_best and best_checkpoint_path is None:
            raise ValueError(
                "best_checkpoint_path is required when restore_best is True"
            )

        if (
            checkpoint_path is not None
            and best_checkpoint_path is not None
            and Path(checkpoint_path).resolve()
            == Path(best_checkpoint_path).resolve()
        ):
            raise ValueError(
                "checkpoint_path and best_checkpoint_path must be different"
            )

        parameter = next(self.trainer.model.generator.parameters())

        if data.device != parameter.device:
            raise ValueError("data and GAN model must be on the same device")

        if data.dtype != parameter.dtype:
            raise ValueError("data and GAN model must have the same dtype")

        if evaluator is not None:
            if evaluation_data.device != parameter.device:
                raise ValueError(
                    "evaluation_data and GAN model must be on the same device"
                )

            if evaluation_data.dtype != parameter.dtype:
                raise ValueError(
                    "evaluation_data and GAN model must have the same dtype"
                )

        sample_count = data.shape[0]
        total_batches = (sample_count + batch_size - 1) // batch_size
        starting_epoch = len(self.history)
        total_epochs = starting_epoch + epochs

        from core.learning.gan_checkpoint import GANCheckpointManager

        stop_training = False

        for epoch_offset in range(epochs):
            if shuffle:
                indices = torch.randperm(sample_count, device=data.device)
            else:
                indices = torch.arange(sample_count, device=data.device)

            total_generator_loss = 0.0
            total_discriminator_loss = 0.0
            processed_samples = 0

            epoch_number = starting_epoch + epoch_offset + 1

            for batch_index, start in enumerate(
                range(0, sample_count, batch_size),
                start=1,
            ):
                batch_indices = indices[start:start + batch_size]
                batch = data[batch_indices]

                metrics = self.trainer.train_step(batch)

                current_batch_size = batch.shape[0]

                total_generator_loss += (
                    metrics["generator_loss"] * current_batch_size
                )
                total_discriminator_loss += (
                    metrics["discriminator_loss"] * current_batch_size
                )
                processed_samples += current_batch_size

                if progress_callback is not None:
                    progress_callback({
                        "epoch": float(epoch_number),
                        "total_epochs": float(total_epochs),
                        "batch": float(batch_index),
                        "total_batches": float(total_batches),
                        "generator_loss": metrics["generator_loss"],
                        "discriminator_loss": metrics["discriminator_loss"],
                        "steps": float(self.trainer.steps),
                        "samples_processed": float(processed_samples),
                        "total_samples": float(sample_count),
                    })

            epoch_metrics = {
                "epoch": float(epoch_number),
                "generator_loss": total_generator_loss / processed_samples,
                "discriminator_loss": (
                    total_discriminator_loss / processed_samples
                ),
                "steps": float(self.trainer.steps),
                "samples": float(processed_samples),
            }

            self.history.append(epoch_metrics)

            if (
                evaluator is not None
                and epoch_number % evaluation_interval == 0
            ):
                if advanced_evaluation_csv_path is not None:
                    advanced_metrics = evaluator.evaluate_with_frechet(
                        evaluation_data
                    )

                    evaluation_metrics = {
                        key: value
                        for key, value in advanced_metrics.items()
                        if key != "frechet_feature_distance"
                    }

                    advanced_evaluation_entry = {
                        "epoch": float(epoch_number),
                        "frechet_feature_distance": (
                            advanced_metrics["frechet_feature_distance"]
                        ),
                    }

                    self.advanced_evaluation_history.append(
                        advanced_evaluation_entry
                    )

                    from core.learning.gan_advanced_evaluation_history import (
                        GANAdvancedEvaluationHistoryExporter,
                    )

                    GANAdvancedEvaluationHistoryExporter.export(
                        self.advanced_evaluation_history,
                        advanced_evaluation_csv_path,
                    )
                else:
                    evaluation_metrics = evaluator.evaluate(evaluation_data)

                evaluation_entry = {
                    "epoch": float(epoch_number),
                    **evaluation_metrics,
                }

                self.evaluation_history.append(evaluation_entry)

                if evaluation_csv_path is not None:
                    from core.learning.gan_evaluation_history import (
                        GANEvaluationHistoryExporter,
                    )

                    GANEvaluationHistoryExporter.export(
                        self.evaluation_history,
                        evaluation_csv_path,
                    )

                if self.early_stopping is not None:
                    stopping_result = self.early_stopping.update(
                        evaluation_entry
                    )

                    if stopping_result["improved"]:
                        GANCheckpointManager.save(
                            self,
                            best_checkpoint_path,
                        )

                    if stopping_result["should_stop"]:
                        stop_training = True

            if checkpoint_path is not None:
                GANCheckpointManager.save(self, checkpoint_path)

            if stop_training:
                break

        if restore_best:
            best_path = Path(best_checkpoint_path)

            if not best_path.is_file():
                raise RuntimeError(
                    "No best checkpoint was created. "
                    "Training may not have reached an evaluation epoch."
                )

            GANCheckpointManager.load(
                self,
                best_path,
                map_location=parameter.device,
            )

        return self.history
