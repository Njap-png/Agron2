"""Unified entry point for Agron2 training."""

import argparse
import json
from pathlib import Path

from training.pretraining.trainer import PretrainingTrainer
from training.sft_trainer import train_sft


def run_pretraining(config_path, device=None, resume=True):
    """Load a pretraining configuration and run the trainer."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Pretraining configuration not found: {path}")

    with path.open("r", encoding="utf-8-sig") as handle:
        config = json.load(handle)

    trainer = PretrainingTrainer(config, device=device)
    return trainer.run(resume=resume)


def run_finetuning(config_path="configs/sft_config.json",
                   device=None, resume=True):
    """Run the existing supervised fine-tuning implementation."""
    return train_sft(
        config_path=config_path,
        device=device,
        resume=resume,
    )


def run_training(mode, config_path, device=None, resume=True):
    """Dispatch to the selected training implementation."""
    if mode == "pretraining":
        if not config_path:
            raise ValueError("Pretraining requires an explicit config path.")
        return run_pretraining(config_path, device, resume)

    if mode == "finetuning":
        return run_finetuning(
            config_path or "configs/sft_config.json",
            device,
            resume,
        )

    raise ValueError(f"Unsupported training mode: {mode}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Agron2 training launcher")
    parser.add_argument(
        "--mode",
        required=True,
        choices=("pretraining", "finetuning"),
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-resume", action="store_true")

    args = parser.parse_args(argv)

    if args.mode == "pretraining" and not args.config:
        parser.error("--config is required for pretraining.")

    return run_training(
        mode=args.mode,
        config_path=args.config,
        device=args.device,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
