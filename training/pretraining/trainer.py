"""End-to-end, resumable raw-text causal language-model pretraining."""

import copy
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
from training.fingerprints import fingerprint_file, sha256_json
from training.pretraining.collator import collate_pretraining_batch
from training.pretraining.dataset import PretrainingDataset
from training.pretraining.manifest import load_source_registry, validate_manifest
from training.sampler import StatefulRandomBatchSampler
from training.sft_model_loader import load_sft_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]

APPROVAL_FIELDS = (
    "approval_status",
    "license_review_status",
    "content_review_status",
    "access_review_status",
)


class PretrainingTrainer:
    """Train Agron2 on approved raw text with resumable checkpoints.

    Config may be a JSON path or a dictionary containing training, paths
    and validation sections.
    """

    def __init__(self, config, device=None):
        self.config_path = None

        if isinstance(config, (str, Path)):
            self.config_path = self._project_path(config)
            if not self.config_path.is_file():
                raise FileNotFoundError(self.config_path)
            self.config = json.loads(
                self.config_path.read_text(encoding="utf-8-sig")
            )
        elif isinstance(config, dict):
            self.config = copy.deepcopy(config)
        else:
            raise TypeError("config must be a JSON path or a dictionary.")

        if not isinstance(self.config, dict) or set(self.config) != {
            "training", "paths", "validation"
        }:
            raise ValueError(
                "Pretraining config must contain exactly training, paths "
                "and validation."
            )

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
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Pretraining supports CPU or CUDA only.")

        self._seed_everything(self.training_config["seed"])

        self.model_config_path = self._project_path(self.paths["model_config"])
        self.initial_checkpoint_dir = self._project_path(
            self.paths["initial_checkpoint_dir"]
        )
        self.manifest_path = self._project_path(self.paths["manifest"])
        self.registry_path = self._project_path(self.paths["registry"])
        self.documents_dir = self._project_path(self.paths["documents_dir"])
        self.tokenizer_path = self._project_path(self.paths["tokenizer_path"])
        self.tokenizer_metadata_path = self._project_path(
            self.paths["tokenizer_metadata_path"]
        )
        self.checkpoint_dir = self._project_path(
            self.paths["checkpoint_dir"]
        )

        self.manifest, self.registry = self._load_verified_corpus()

        self.tokenizer = AgronTokenizer(
            tokenizer_path=self.tokenizer_path,
            metadata_path=self.tokenizer_metadata_path,
            config_path=self.model_config_path,
        )

        if self.training_config["max_length"] > self.tokenizer.context_length:
            raise ValueError(
                "max_length cannot exceed the tokenizer context length."
            )

        dataset_args = {
            "tokenizer": self.tokenizer,
            "manifest_path": self.manifest_path,
            "registry_path": self.registry_path,
            "documents_dir": self.documents_dir,
            "max_length": self.training_config["max_length"],
        }

        self.train_dataset = PretrainingDataset(
            split="train", **dataset_args
        )
        self.validation_dataset = PretrainingDataset(
            split="validation", **dataset_args
        )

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
            self.model, self.training_config
        )

        updates_per_epoch = math.ceil(
            self.sampler.batches_per_epoch
            / self.training_config["gradient_accumulation_steps"]
        )
        self.total_optimizer_updates = (
            updates_per_epoch * self.training_config["epochs"]
        )

        warmup_steps = self._calculate_warmup_steps(
            self.total_optimizer_updates,
            self.training_config["warmup_fraction"],
        )

        scheduler_config = {
            "scheduler": "cosine",
            "warmup_steps": warmup_steps,
            "warmup_start_factor": 0.1,
            "t_max": max(
                1, self.total_optimizer_updates - warmup_steps
            ),
            "eta_min": 0.0,
        }

        self.scheduler = LearningRateSchedulerAlgorithm().build(
            self.optimizer, scheduler_config
        )

        self.mixed_precision = self._select_mixed_precision()

        self.learning = SupervisedLearning(
            ignore_index=-100,
            gradient_clip=self.training_config["gradient_clip"],
            gradient_accumulation_steps=(
                self.training_config["gradient_accumulation_steps"]
            ),
            mixed_precision=self.mixed_precision,
        )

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
    def _calculate_warmup_steps(total_optimizer_updates, warmup_fraction):
        """Calculate warmup while reserving an update after warmup."""
        if (
            isinstance(total_optimizer_updates, bool)
            or not isinstance(total_optimizer_updates, int)
            or total_optimizer_updates < 1
        ):
            raise ValueError("total_optimizer_updates must be a positive integer.")

        return min(
            max(1, math.ceil(total_optimizer_updates * warmup_fraction)),
            total_optimizer_updates - 1,
        )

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
            "scheduler",
            "warmup_fraction",
            "mixed_precision",
            "checkpoint_interval_optimizer_steps",
        }

        if (
            not isinstance(self.training_config, dict)
            or set(self.training_config) != required_training
        ):
            raise ValueError(
                "Pretraining training config has missing or unexpected fields."
            )

        integer_fields = (
            "seed",
            "epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "max_length",
            "checkpoint_interval_optimizer_steps",
        )

        for name in integer_fields:
            value = self.training_config[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

        for name in integer_fields[1:]:
            if self.training_config[name] < 1:
                raise ValueError(f"{name} must be positive.")

        if self.training_config["seed"] < 0:
            raise ValueError("seed cannot be negative.")

        for name in ("learning_rate", "gradient_clip"):
            value = self.training_config[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive finite number."
                )

        weight_decay = self.training_config["weight_decay"]
        if (
            isinstance(weight_decay, bool)
            or not isinstance(weight_decay, (int, float))
            or not math.isfinite(weight_decay)
            or weight_decay < 0
        ):
            raise ValueError(
                "weight_decay must be a finite non-negative number."
            )

        if self.training_config["scheduler"] != "cosine":
            raise ValueError(
                "Pretraining currently requires cosine scheduling."
            )

        fraction = self.training_config["warmup_fraction"]
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction)
            or not 0 < fraction < 1
        ):
            raise ValueError(
                "warmup_fraction must be between 0 and 1."
            )

        if self.training_config["mixed_precision"] not in ("bf16", "none"):
            raise ValueError(
                "mixed_precision must be 'bf16' or 'none'."
            )

        required_paths = {
            "model_config",
            "initial_checkpoint_dir",
            "manifest",
            "registry",
            "documents_dir",
            "tokenizer_path",
            "tokenizer_metadata_path",
            "checkpoint_dir",
        }

        if (
            not isinstance(self.paths, dict)
            or set(self.paths) != required_paths
        ):
            raise ValueError(
                "Pretraining paths have missing or unexpected fields."
            )

        if any(
            not isinstance(value, (str, Path)) or not str(value).strip()
            for value in self.paths.values()
        ):
            raise ValueError(
                "Every pretraining path must be a non-empty path string."
            )

        if (
            not isinstance(self.validation_config, dict)
            or set(self.validation_config) != {"batch_size"}
        ):
            raise ValueError(
                "Validation config must contain exactly batch_size."
            )

        batch_size = self.validation_config["batch_size"]
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise ValueError(
                "Validation batch_size must be a positive integer."
            )

        if self.training_config["max_length"] < 3:
            raise ValueError("max_length must be at least 3.")

    def _load_verified_corpus(self):
        for path in (self.manifest_path, self.registry_path):
            if not path.is_file():
                raise FileNotFoundError(path)

        manifest = json.loads(
            self.manifest_path.read_text(encoding="utf-8-sig")
        )
        registry = load_source_registry(self.registry_path)

        if not validate_manifest(manifest, registry):
            raise ValueError("Pretraining manifest validation failed.")

        self._assert_training_approved(manifest, registry)
        return manifest, registry

    @staticmethod
    def _assert_training_approved(manifest, registry):
        if manifest.get("manifest_status") != "approved_for_training":
            raise ValueError(
                "Pretraining manifest is not approved_for_training."
            )

        documents = manifest.get("documents")
        sources = registry.get("sources") if isinstance(registry, dict) else None

        if not isinstance(documents, list) or not documents:
            raise ValueError(
                "Approved pretraining manifest must contain documents."
            )

        if not isinstance(sources, list):
            raise ValueError(
                "Source registry must contain a sources list."
            )

        sources_by_id = {
            source.get("source_id"): source
            for source in sources
            if isinstance(source, dict)
        }

        for document in documents:
            if not isinstance(document, dict):
                raise ValueError(
                    "Every manifest document must be an object."
                )

            if document.get("review", {}).get("overall_status") != "approved":
                raise ValueError(
                    f"Document {document.get('document_id')!r} is not approved."
                )

            if document.get("license", {}).get("review_status") != "approved":
                raise ValueError(
                    f"Document {document.get('document_id')!r} "
                    "has an unapproved license."
                )

            if document.get("split") not in (
                "train", "validation", "test"
            ):
                raise ValueError(
                    "Every approved document must have an assigned split."
                )

            source = sources_by_id.get(document.get("source_id"))
            if source is None or any(
                source.get(field) != "approved"
                for field in APPROVAL_FIELDS
            ):
                raise ValueError(
                    f"Source {document.get('source_id')!r} "
                    "is not fully approved."
                )

    def _select_mixed_precision(self):
        if (
            self.training_config["mixed_precision"] == "bf16"
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        ):
            return "bf16"

        return "none"

    def _build_experiment_identity(self):
        checkpoint_metadata_path = (
            self.initial_checkpoint_dir / "metadata.json"
        )
        if not checkpoint_metadata_path.is_file():
            raise FileNotFoundError(checkpoint_metadata_path)

        checkpoint_metadata = json.loads(
            checkpoint_metadata_path.read_text(encoding="utf-8-sig")
        )
        weights_info = checkpoint_metadata.get("weights")
        if not isinstance(weights_info, dict):
            raise ValueError(
                "Initialization checkpoint metadata has no weights entry."
            )

        weights_filename = weights_info.get("file")
        if (
            not isinstance(weights_filename, str)
            or not weights_filename
            or weights_filename in (".", "..")
            or "/" in weights_filename
            or "\\" in weights_filename
            or Path(weights_filename).name != weights_filename
        ):
            raise ValueError(
                "Initialization checkpoint weight filename is invalid."
            )

        initial_weights = self.initial_checkpoint_dir / weights_filename

        for required_path in (
            self.model_config_path,
            self.tokenizer_path,
            self.tokenizer_metadata_path,
            initial_weights,
        ):
            if not required_path.is_file():
                raise FileNotFoundError(required_path)

        config_fingerprint = (
            fingerprint_file(self.config_path)
            if self.config_path is not None
            else {"sha256": sha256_json(self.config)}
        )

        return {
            "experiment": "agron2_raw_text_pretraining",
            "pretraining_config": config_fingerprint,
            "model_config": fingerprint_file(self.model_config_path),
            "initial_checkpoint_metadata": fingerprint_file(
                checkpoint_metadata_path
            ),
            "initial_model_weights": fingerprint_file(initial_weights),
            "tokenizer": fingerprint_file(self.tokenizer_path),
            "tokenizer_metadata": fingerprint_file(
                self.tokenizer_metadata_path
            ),
            "manifest": fingerprint_file(self.manifest_path),
            "registry": fingerprint_file(self.registry_path),
            "manifest_content_fingerprint": sha256_json(self.manifest),
            "registry_content_fingerprint": sha256_json(self.registry),
            "max_length": self.training_config["max_length"],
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

        filename = (
            f"step_{step:08d}.pt"
            if suffix is None
            else f"{suffix}_step_{step:08d}.pt"
        )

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
        if (
            not isinstance(progress, dict)
            or set(progress) != set(self.progress)
        ):
            raise ValueError(
                "Saved pretraining progress does not match this trainer version."
            )

        for name in (
            "optimizer_step",
            "epochs_completed",
            "epoch",
            "epoch_token_count",
            "epoch_micro_batches",
        ):
            value = progress[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    f"Saved {name} must be a non-negative integer."
                )

        for name in (
            "epoch_loss_sum",
            "last_validation_loss",
            "best_validation_loss",
        ):
            value = progress[name]
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"Saved {name} must be finite and non-negative or None."
                )

        if progress["gradient_accumulation_pending"] is not False:
            raise ValueError(
                "Cannot resume with pending gradient accumulation."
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

        if dataset_size != len(self.train_dataset):
            raise ValueError(
                "Saved sampler dataset size does not match this corpus."
            )

        if sampler_cursor > dataset_size:
            raise ValueError(
                "Saved sampler cursor exceeds the dataset size."
            )

        total_epochs = self.training_config["epochs"]
        completed = progress["epochs_completed"]
        epoch = progress["epoch"]

        if completed > total_epochs or epoch > total_epochs:
            raise ValueError(
                "Saved epoch count exceeds configured training."
            )

        if completed == total_epochs and epoch > 0 and sampler_epoch == epoch:
            raise ValueError(
                "Saved checkpoint starts an epoch after training is complete."
            )

        if epoch == 0:
            if completed != 0 or sampler_epoch != 0 or sampler_cursor != 0:
                raise ValueError("Saved initial epoch state is inconsistent.")
        else:
            if completed not in (epoch - 1, epoch):
                raise ValueError(
                    "Saved completed epoch count is inconsistent."
                )

            if sampler_epoch not in (epoch - 1, epoch):
                raise ValueError(
                    "Saved sampler epoch does not match trainer progress."
                )

        token_count = progress["epoch_token_count"]
        micro_batches = progress["epoch_micro_batches"]
        loss_sum = progress["epoch_loss_sum"]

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
            if (
                completed != epoch
                or sampler_cursor != 0
                or not counters_are_zero
            ):
                raise ValueError(
                    "Saved epoch-boundary state is inconsistent."
                )

        if completed == epoch and epoch > 0 and sampler_epoch == epoch - 1:
            if sampler_cursor != dataset_size or not counters_are_zero:
                raise ValueError(
                    "Saved final epoch state is inconsistent."
                )

    def resume_if_available(self):
        existing_checkpoints = (
            list(self.checkpoint_dir.glob("*.pt"))
            if self.checkpoint_dir.is_dir()
            else []
        )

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
            if existing_checkpoints:
                raise RuntimeError(
                    "Checkpoint files exist, but none is valid for this "
                    "experiment. Refusing to start fresh."
                )
            return False

        self.progress = restored
        return True

    def _train_batch(self, indices):
        items = [self.train_dataset[index] for index in indices]
        batch = self._move_batch(
            collate_pretraining_batch(
                items, self.tokenizer.pad_token_id
            )
        )

        metrics = self.learning.train_step(
            self.model, batch, self.optimizer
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
        """Calculate token-weighted raw-text next-token validation loss."""
        was_training = self.model.training
        self.model.eval()

        try:
            total_loss = 0.0
            total_tokens = 0
            batch_size = self.validation_config["batch_size"]

            with torch.inference_mode():
                for start in range(
                    0, len(self.validation_dataset), batch_size
                ):
                    indices = range(
                        start,
                        min(start + batch_size, len(self.validation_dataset)),
                    )
                    items = [
                        self.validation_dataset[index]
                        for index in indices
                    ]

                    batch = self._move_batch(
                        collate_pretraining_batch(
                            items, self.tokenizer.pad_token_id
                        )
                    )

                    logits = SupervisedLearning._extract_logits(
                        self.model(batch["input_ids"])
                    )

                    predictions = logits[:, :-1, :].contiguous()
                    targets = batch["labels"][:, 1:].contiguous()

                    valid_tokens = int(targets.ne(-100).sum().item())
                    if valid_tokens == 0:
                        continue

                    loss_sum = F.cross_entropy(
                        predictions.reshape(
                            -1, predictions.size(-1)
                        ),
                        targets.reshape(-1).long(),
                        ignore_index=-100,
                        reduction="sum",
                    )

                    if not torch.isfinite(loss_sum).item():
                        raise FloatingPointError(
                            "Pretraining validation loss is non-finite."
                        )

                    total_loss += float(loss_sum.item())
                    total_tokens += valid_tokens

            if total_tokens == 0:
                raise ValueError(
                    "Validation contains no next-token targets."
                )

            loss = total_loss / total_tokens
            if not math.isfinite(loss):
                raise FloatingPointError(
                    "Pretraining validation loss is non-finite."
                )

            return {"loss": loss, "tokens": total_tokens}

        finally:
            self.model.train(was_training)

    def run(self, resume=True):
        if resume:
            resumed = self.resume_if_available()
        else:
            existing = (
                list(self.checkpoint_dir.glob("*.pt"))
                if self.checkpoint_dir.is_dir()
                else []
            )
            if existing:
                raise FileExistsError(
                    "Refusing to start fresh because checkpoints already "
                    f"exist in {self.checkpoint_dir}."
                )
            resumed = False

        self.model.train()

        while (
            self.progress["epochs_completed"]
            < self.training_config["epochs"]
        ):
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
                raise ValueError(
                    "The epoch produced no training targets."
                )

            train_loss = (
                self.progress["epoch_loss_sum"] / train_tokens
            )

            best = self.progress["best_validation_loss"]
            if best is None or validation["loss"] < best:
                best = validation["loss"]

            self.progress["epochs_completed"] += 1
            self.progress["last_validation_loss"] = validation["loss"]
            self.progress["best_validation_loss"] = best

            report = {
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

            print(json.dumps(report, sort_keys=True))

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
        }
