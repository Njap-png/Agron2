"""End-to-end, resumable supervised fine-tuning for Agron 2.0."""

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from core.algorithms.optimizers.adamw import AdamWAlgorithm
from core.learning.schedulers.learning_rate import LearningRateSchedulerAlgorithm
from core.learning.supervised import SupervisedLearning
from core.tokenization.tokenizer import AgronTokenizer
from training.checkpoint_manager import SFTCheckpointManager
from training.fingerprints import fingerprint_file
from training.sampler import StatefulRandomBatchSampler
from training.sft_dataset import SFTDataset, collate_sft_batch
from training.sft_manifest import (
    DEFAULT_FILE_PATHS,
    load_sft_manifest,
    build_sft_manifest,
)
from training.sft_data_eligibility import validate_sft_training_eligibility
from training.sft_model_loader import load_sft_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SFT_CONFIG = PROJECT_ROOT / "configs" / "sft_config.json"


class SFTTrainer:
    """Train Agron 2.0 using the verified SFT split and resumable checkpoints."""

    def __init__(self, config_path=DEFAULT_SFT_CONFIG, device=None):
        self.config_path = Path(config_path)
        if not self.config_path.is_absolute():
            self.config_path = PROJECT_ROOT / self.config_path

        if not self.config_path.is_file():
            raise FileNotFoundError(self.config_path)

        self.config = json.loads(
            self.config_path.read_text(encoding="utf-8")
        )

        if set(self.config) != {"training", "paths", "validation"}:
            raise ValueError("SFT configuration has unexpected fields.")

        self.training_config = self.config["training"]
        self.paths = self.config["paths"]
        self.validation_config = self.config["validation"]

        self._validate_config()

        self.device = torch.device(
            device if device is not None else (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")

        self._seed_everything(self.training_config["seed"])

        self.model_config_path = self._project_path(
            self.paths["model_config"]
        )
        self.initial_checkpoint_dir = self._project_path(
            self.paths["initial_checkpoint_dir"]
        )
        self.data_dir = self._project_path(
            self.paths["processed_data_dir"]
        )
        self.manifest_path = self._project_path(
            self.paths["split_manifest"]
        )
        self.checkpoint_dir = self._project_path(
            self.paths["checkpoint_dir"]
        )

        self.tokenizer = AgronTokenizer()

        self.manifest = self._load_verified_manifest()
        self.split = self.manifest["split"]
        self.subjects = tuple(self.split["train"])

        self.train_dataset = SFTDataset(
            data_dir=self.data_dir,
            tokenizer=self.tokenizer,
            subjects=self.subjects,
            max_length=self.training_config["max_length"],
            overlap=self.training_config["overlap"],
            example_ids_by_subject=self.split["train"],
        )

        self.validation_dataset = SFTDataset(
            data_dir=self.data_dir,
            tokenizer=self.tokenizer,
            subjects=self.subjects,
            max_length=self.training_config["max_length"],
            overlap=self.training_config["overlap"],
            example_ids_by_subject=self.split["validation"],
        )

        if len(self.train_dataset) == 0:
            raise ValueError("The SFT training dataset contains no windows.")

        if len(self.validation_dataset) == 0:
            raise ValueError("The SFT validation dataset contains no windows.")

        self.sampler = StatefulRandomBatchSampler(
            dataset_size=len(self.train_dataset),
            batch_size=self.training_config["batch_size"],
            seed=self.training_config["seed"],
        )

        self.model = load_sft_model(
            config_path=self.model_config_path,
            checkpoint_dir=self.initial_checkpoint_dir,
            device=self.device,
        )

        self.optimizer = AdamWAlgorithm().build(
            self.model,
            self.training_config,
        )

        updates_per_epoch = math.ceil(
            self.sampler.batches_per_epoch
            / self.training_config["gradient_accumulation_steps"]
        )
        self.total_optimizer_updates = (
            updates_per_epoch * self.training_config["epochs"]
        )

        warmup_steps = max(
            1,
            math.ceil(
                self.total_optimizer_updates
                * self.training_config["warmup_fraction"]
            ),
        )

        cosine_steps = max(
            1,
            self.total_optimizer_updates - warmup_steps,
        )

        scheduler_config = {
            "scheduler": self.training_config["scheduler"],
            "warmup_steps": warmup_steps,
            "warmup_start_factor": 0.1,
            "t_max": cosine_steps,
            "eta_min": 0.0,
        }

        self.scheduler = LearningRateSchedulerAlgorithm().build(
            self.optimizer,
            scheduler_config,
        )

        mixed_precision = self._select_mixed_precision()

        self.learning = SupervisedLearning(
            ignore_index=-100,
            gradient_clip=self.training_config["gradient_clip"],
            gradient_accumulation_steps=(
                self.training_config["gradient_accumulation_steps"]
            ),
            mixed_precision=mixed_precision,
        )

        self.mixed_precision = mixed_precision
        self.identity = self._build_experiment_identity()

        self.progress = {
            "optimizer_step": 0,
            "epochs_completed": 0,
            "epoch": 0,
            "epoch_loss_sum": 0.0,
            "epoch_token_count": 0,
            "epoch_micro_batches": 0,
            "last_validation_loss": None,
            "best_validation_loss": None,
            "gradient_accumulation_pending": False,
        }

    @staticmethod
    def _seed_everything(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _project_path(value):
        path = Path(value)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def _validate_config(self):
        required_training = {
            "seed",
            "epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "learning_rate",
            "weight_decay",
            "gradient_clip",
            "max_length",
            "overlap",
            "scheduler",
            "warmup_fraction",
            "mixed_precision",
            "checkpoint_interval_optimizer_steps",
            "num_workers",
        }

        if set(self.training_config) != required_training:
            raise ValueError(
                "SFT training configuration has missing or unexpected fields."
            )

        integer_fields = (
            "seed",
            "epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "max_length",
            "overlap",
            "checkpoint_interval_optimizer_steps",
            "num_workers",
        )

        for name in integer_fields:
            value = self.training_config[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

        for name in (
            "epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "max_length",
            "checkpoint_interval_optimizer_steps",
        ):
            if self.training_config[name] < 1:
                raise ValueError(f"{name} must be positive.")

        if self.training_config["seed"] < 0:
            raise ValueError("seed cannot be negative.")

        if self.training_config["overlap"] < 0:
            raise ValueError("overlap cannot be negative.")

        if self.training_config["num_workers"] != 0:
            raise ValueError(
                "The initial SFT trainer requires num_workers=0 "
                "for exact sampler recovery."
            )

        if self.training_config["scheduler"] != "cosine":
            raise ValueError("This SFT configuration requires cosine scheduling.")

        fraction = self.training_config["warmup_fraction"]
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not 0 < fraction < 1
        ):
            raise ValueError("warmup_fraction must be between 0 and 1.")

        if self.training_config["mixed_precision"] not in ("bf16", "none"):
            raise ValueError(
                "mixed_precision must be 'bf16' or 'none'."
            )

        for name in ("learning_rate", "weight_decay", "gradient_clip"):
            value = self.training_config[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number.")

        if self.training_config["overlap"] >= self.training_config["max_length"]:
            raise ValueError("overlap must be smaller than max_length.")

        if not isinstance(self.paths, dict):
            raise TypeError("paths must be a dictionary.")

        required_paths = {
            "model_config",
            "initial_checkpoint_dir",
            "processed_data_dir",
            "split_manifest",
            "checkpoint_dir",
        }

        if set(self.paths) != required_paths:
            raise ValueError("SFT paths have missing or unexpected fields.")

        if not isinstance(self.validation_config, dict):
            raise TypeError("validation must be a dictionary.")

        if set(self.validation_config) != {"batch_size", "run_after_each_epoch"}:
            raise ValueError(
                "Validation configuration has missing or unexpected fields."
            )

        validation_batch_size = self.validation_config["batch_size"]
        if (
            isinstance(validation_batch_size, bool)
            or not isinstance(validation_batch_size, int)
            or validation_batch_size < 1
        ):
            raise ValueError("Validation batch_size must be a positive integer.")

        if self.validation_config["run_after_each_epoch"] is not True:
            raise ValueError("Validation must run after each epoch.")

    def _select_mixed_precision(self):
        requested = self.training_config["mixed_precision"]

        if requested == "bf16":
            if (
                self.device.type == "cuda"
                and torch.cuda.is_bf16_supported()
            ):
                return "bf16"

        # CPU and unsupported CUDA devices use full precision.
        # FP16 is deliberately not selected as a fallback.
        return "none"

    def _load_verified_manifest(self):
        if not self.manifest_path.is_file():
            raise FileNotFoundError(self.manifest_path)

        validate_sft_training_eligibility(
            processed_manifest_path=self._project_path(
                DEFAULT_FILE_PATHS["processed_dataset_manifest"]
            ),
            source_registry_path=self._project_path(
                DEFAULT_FILE_PATHS["source_registry"]
            ),
            eligibility_manifest_path=self._project_path(
                DEFAULT_FILE_PATHS["training_data_eligibility"]
            ),
        )

        absolute_file_paths = {
            name: self._project_path(file_path)
            for name, file_path in DEFAULT_FILE_PATHS.items()
        }

        fresh_manifest = build_sft_manifest(
            split=json.loads(
                self.manifest_path.read_text(encoding="utf-8")
            )["split"],
            data_dir=self.data_dir,
            file_paths=absolute_file_paths,
        )

        manifest = load_sft_manifest(
            self.manifest_path,
            expected_fingerprints=fresh_manifest["fingerprints"],
        )

        if (
            manifest["manifest_fingerprint"]
            != fresh_manifest["manifest_fingerprint"]
        ):
            raise ValueError(
                "The saved SFT manifest does not match the current "
                "datasets or source files."
            )

        return manifest

    def _build_experiment_identity(self):
        model_weights = self.initial_checkpoint_dir / "model.safetensors"

        if not model_weights.is_file():
            raise FileNotFoundError(model_weights)

        return {
            "experiment": "agron2_sft",
            "sft_config": fingerprint_file(self.config_path),
            "model_config": fingerprint_file(self.model_config_path),
            "initial_model_weights": fingerprint_file(model_weights),
            "manifest_fingerprint": self.manifest["manifest_fingerprint"],
            "tokenizer": self.manifest["fingerprints"]["tokenizer"],
            "tokenizer_metadata": (
                self.manifest["fingerprints"]["tokenizer_metadata"]
            ),
            "subjects": list(self.subjects),
            "max_length": self.training_config["max_length"],
            "overlap": self.training_config["overlap"],
        }

    def _move_batch(self, batch):
        return {
            key: value.to(self.device)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        }

    def _save_checkpoint(self, suffix=None):
        if self.learning._accumulation_micro_batches != 0:
            raise RuntimeError(
                "Refusing to save while gradient accumulation is pending."
            )

        self.progress["gradient_accumulation_pending"] = False

        step = self.progress["optimizer_step"]
        if suffix is None:
            filename = f"step_{step:08d}.pt"
        else:
            filename = f"{suffix}_step_{step:08d}.pt"

        return SFTCheckpointManager.save(
            path=self.checkpoint_dir / filename,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            progress=self.progress,
            identity=self.identity,
        )

    def _validate_resume_progress(self, progress, sampler_state):
        """Validate SFT progress before any checkpoint state is restored."""

        required = set(self.progress)
        if not isinstance(progress, dict) or set(progress) != required:
            raise ValueError(
                "Saved training progress does not match this trainer version."
            )

        integer_fields = (
            "optimizer_step",
            "epochs_completed",
            "epoch",
            "epoch_token_count",
            "epoch_micro_batches",
        )

        for name in integer_fields:
            value = progress[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"Saved {name} must be an integer.")
            if value < 0:
                raise ValueError(f"Saved {name} cannot be negative.")

        loss_sum = progress["epoch_loss_sum"]
        if (
            isinstance(loss_sum, bool)
            or not isinstance(loss_sum, (int, float))
            or not math.isfinite(loss_sum)
            or loss_sum < 0
        ):
            raise ValueError("Saved epoch loss sum must be finite and non-negative.")

        for name in ("last_validation_loss", "best_validation_loss"):
            value = progress[name]
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"Saved {name} must be None or finite and non-negative."
                )

        if progress["gradient_accumulation_pending"] is not False:
            raise ValueError(
                "Cannot resume a checkpoint with pending gradient accumulation."
            )

        if not isinstance(sampler_state, dict):
            raise ValueError("Saved sampler state must be a dictionary.")

        sampler_epoch = sampler_state.get("epoch")
        sampler_cursor = sampler_state.get("cursor")
        dataset_size = sampler_state.get("dataset_size")

        for name, value in (
            ("sampler epoch", sampler_epoch),
            ("sampler cursor", sampler_cursor),
            ("sampler dataset size", dataset_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"Saved {name} must be an integer.")

        if sampler_epoch < 0 or sampler_cursor < 0 or dataset_size < 1:
            raise ValueError("Saved sampler progress is out of range.")

        if sampler_cursor > dataset_size:
            raise ValueError("Saved sampler cursor exceeds the dataset size.")

        total_epochs = self.training_config["epochs"]
        completed = progress["epochs_completed"]
        epoch = progress["epoch"]

        if completed > total_epochs or epoch > total_epochs:
            raise ValueError("Saved epoch count exceeds the configured training.")

        if completed == total_epochs and epoch > 0 and sampler_epoch == epoch:
            raise ValueError(
                "Saved checkpoint starts an epoch after training is complete."
            )

        if epoch == 0:
            if completed != 0 or sampler_epoch != 0 or sampler_cursor != 0:
                raise ValueError("Saved initial epoch state is inconsistent.")
        else:
            if completed not in (epoch - 1, epoch):
                raise ValueError("Saved completed epoch count is inconsistent.")

            if sampler_epoch not in (epoch - 1, epoch):
                raise ValueError("Saved sampler epoch does not match trainer progress.")

        token_count = progress["epoch_token_count"]
        micro_batches = progress["epoch_micro_batches"]

        if token_count == 0:
            if micro_batches != 0 or loss_sum != 0:
                raise ValueError("Saved epoch counters are inconsistent.")
        elif micro_batches == 0:
            raise ValueError("Saved epoch counters are inconsistent.")

        counters_are_zero = (
            loss_sum == 0
            and token_count == 0
            and micro_batches == 0
        )

        if sampler_epoch == epoch and epoch > 0:
            if completed != epoch or sampler_cursor != 0 or not counters_are_zero:
                raise ValueError("Saved epoch-boundary state is inconsistent.")

        if completed == epoch and epoch > 0 and sampler_epoch == epoch - 1:
            if sampler_cursor != dataset_size or not counters_are_zero:
                raise ValueError("Saved final epoch state is inconsistent.")

    def resume_if_available(self):
        """Restore the newest checkpoint belonging to this exact experiment."""

        restored = SFTCheckpointManager.load_latest(
            directory=self.checkpoint_dir,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            sampler=self.sampler,
            expected_identity=self.identity,
            progress_validator=self._validate_resume_progress,
        )

        if restored is None:
            return False

        self.progress = restored
        return True

    def _train_batch(self, indices):
        items = [self.train_dataset[index] for index in indices]
        batch = self._move_batch(
            collate_sft_batch(items, self.tokenizer.pad_token_id)
        )

        metrics = self.learning.train_step(
            self.model,
            batch,
            self.optimizer,
        )

        tokens = int(metrics["tokens"])
        self.progress["epoch_loss_sum"] += metrics["loss"] * tokens
        self.progress["epoch_token_count"] += tokens
        self.progress["epoch_micro_batches"] += 1

        if metrics["optimizer_step"] == 1.0:
            self.scheduler.step()
            self.progress["optimizer_step"] += 1

            interval = self.training_config[
                "checkpoint_interval_optimizer_steps"
            ]

            if self.progress["optimizer_step"] % interval == 0:
                self._save_checkpoint()

        return metrics

    def _flush_final_accumulation(self):
        metrics = self.learning.flush_accumulation()

        if metrics is not None and metrics["optimizer_step"] == 1.0:
            self.scheduler.step()
            self.progress["optimizer_step"] += 1

        return metrics

    def validate(self):
        """Calculate token-weighted validation loss without updating weights."""

        was_training = self.model.training
        self.model.eval()

        try:
            total_loss = 0.0
            total_tokens = 0
            batch_size = self.validation_config["batch_size"]

            with torch.inference_mode():
                for start in range(0, len(self.validation_dataset), batch_size):
                    indices = range(
                        start,
                        min(start + batch_size, len(self.validation_dataset)),
                    )

                    items = [self.validation_dataset[index] for index in indices]
                    batch = self._move_batch(
                        collate_sft_batch(
                            items,
                            self.tokenizer.pad_token_id,
                        )
                    )

                    output = self.model(batch["input_ids"])
                    logits = SupervisedLearning._extract_logits(output)

                    predictions = logits[:, :-1, :].contiguous()
                    targets = batch["labels"][:, 1:].contiguous()

                    valid_tokens = int(targets.ne(-100).sum().item())
                    if valid_tokens == 0:
                        continue

                    loss_sum = F.cross_entropy(
                        predictions.reshape(-1, predictions.size(-1)),
                        targets.reshape(-1).long(),
                        ignore_index=-100,
                        reduction="sum",
                    )

                    if not torch.isfinite(loss_sum).item():
                        raise FloatingPointError(
                            "Validation produced a non-finite loss."
                        )

                    total_loss += float(loss_sum.item())
                    total_tokens += valid_tokens

            if total_tokens == 0:
                raise ValueError("Validation contains no supervised tokens.")

            result = total_loss / total_tokens
            if not math.isfinite(result):
                raise FloatingPointError("Validation loss is not finite.")

            return {
                "loss": result,
                "tokens": total_tokens,
            }
        finally:
            self.model.train(was_training)

    def run(self, resume=True):
        """Run SFT, optionally restoring the newest valid checkpoint."""

        if resume:
            resumed = self.resume_if_available()
        else:
            existing_checkpoints = (
                list(self.checkpoint_dir.glob("*.pt"))
                if self.checkpoint_dir.is_dir()
                else []
            )
            if existing_checkpoints:
                raise FileExistsError(
                    "Refusing to start a fresh SFT run because checkpoint "
                    f"files already exist in {self.checkpoint_dir}. "
                    "Use resume=True to continue the existing experiment, "
                    "or choose a new checkpoint directory in the SFT config."
                )
            resumed = False

        self.model.train()

        while self.progress["epochs_completed"] < self.training_config["epochs"]:
            current_epoch = self.sampler.epoch + 1
            self.progress["epoch"] = current_epoch

            for indices in self.sampler:
                self._train_batch(indices)

            self._flush_final_accumulation()

            if self.learning._accumulation_micro_batches != 0:
                raise RuntimeError(
                    "Gradient accumulation was not cleared at epoch end."
                )

            validation = self.validate()

            train_tokens = self.progress["epoch_token_count"]
            if train_tokens < 1:
                raise ValueError("The current epoch produced no training tokens.")

            train_loss = (
                self.progress["epoch_loss_sum"] / train_tokens
            )

            best = self.progress["best_validation_loss"]
            if best is None or validation["loss"] < best:
                best = validation["loss"]

            self.progress["epochs_completed"] += 1
            self.progress["last_validation_loss"] = validation["loss"]
            self.progress["best_validation_loss"] = best

            epoch_report = {
                "epoch": self.progress["epochs_completed"],
                "training_loss": train_loss,
                "training_tokens": train_tokens,
                "training_micro_batches": (
                    self.progress["epoch_micro_batches"]
                ),
                "validation_loss": validation["loss"],
                "validation_tokens": validation["tokens"],
                "optimizer_step": self.progress["optimizer_step"],
                "learning_rate": self.scheduler.get_last_lr()[0],
            }

            print(json.dumps(epoch_report, sort_keys=True))

            self.progress["epoch_loss_sum"] = 0.0
            self.progress["epoch_token_count"] = 0
            self.progress["epoch_micro_batches"] = 0

            if (
                self.progress["epochs_completed"]
                < self.training_config["epochs"]
            ):
                self.sampler.start_next_epoch()

            self._save_checkpoint(
                suffix=f"epoch_{self.progress['epochs_completed']:02d}"
            )

        return {
            "status": "completed",
            "resumed": resumed,
            "epochs_completed": self.progress["epochs_completed"],
            "optimizer_steps": self.progress["optimizer_step"],
            "best_validation_loss": self.progress["best_validation_loss"],
            "last_validation_loss": self.progress["last_validation_loss"],
            "training_windows": len(self.train_dataset),
            "validation_windows": len(self.validation_dataset),
            "training_selected_examples": (
                self.train_dataset.selected_source_example_count
            ),
            "training_accepted_examples": (
                self.train_dataset.accepted_example_count
            ),
            "training_skipped_examples": (
                len(self.train_dataset.skipped_examples)
            ),
            "validation_selected_examples": (
                self.validation_dataset.selected_source_example_count
            ),
            "validation_accepted_examples": (
                self.validation_dataset.accepted_example_count
            ),
            "validation_skipped_examples": (
                len(self.validation_dataset.skipped_examples)
            ),
            "device": str(self.device),
            "mixed_precision": self.mixed_precision,
            "manifest_fingerprint": self.manifest["manifest_fingerprint"],
        }


def train_sft(config_path=DEFAULT_SFT_CONFIG, device=None, resume=True):
    """Convenience entry point for Agron 2.0 SFT."""

    trainer = SFTTrainer(config_path=config_path, device=device)
    return trainer.run(resume=resume)
