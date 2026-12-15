# Agron 2

Agron 2 is a research codebase for an independently trained decoder-only language model and the software systems intended to support it. The repository contains a PyTorch Transformer, tokenizer and generation code, pretraining/SFT pipelines, evaluation scripts, and experimental architecture and agent-related packages.

> **Current status (2026-12-15): research baseline only.** The packaged initialization checkpoint is fresh random initialization, not a pretrained model. Its generated text is not coherent. Dataset/tokenizer provenance is not fully cleared for training, the current SFT manifest fingerprints do not match tracked data, and the default full-pretraining corpus is not present. Do not describe this repository as a trained or production-ready assistant.

## Quick start

Supported development baseline: Python 3.11. Create an isolated environment:

```bash
python3.11 -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Run the automated tests and quality checks:

```bash
python -m compileall -q core training data evaluation tests
python -m pytest -q
ruff check core/architectures/transformer core/tokenization core/generation core/learning/supervised.py training/pretraining training/sft_trainer.py training/sft_dataset.py training/sft_model_loader.py main.py
ruff format --check path/to/changed.py
mypy
bandit -r core training data evaluation -ll
pip-audit -r requirements.txt
```

Run the formatter check on changed files before submitting. Lint, typing, and security findings should be handled rather than suppressed without review. GitHub Actions runs the CPU test and quality gates on pushes to `main`.

## Repository map

| Path | Responsibility |
|---|---|
| `core/architectures/transformer/` | Primary decoder-only Transformer implementation |
| `core/tokenization/` | Tokenizer loading and tokenization contracts |
| `core/generation/` | Generation configuration and autoregressive inference |
| `core/learning/` | Shared learning/loss utilities |
| `training/pretraining/` | Raw-text next-token pretraining |
| `training/` | SFT, checkpoint loading, trainer entry points |
| `data/` | Dataset ingestion, manifests, provenance and validation |
| `configs/` | JSON model and training configurations |
| `evaluation/` | Model evaluation suites and report generation |
| `tests/` | Unit and integration tests |
| `scripts/` | Developer and operational scripts |
| `agents/`, `memory/`, `security/`, `improvement/` | Planned/experimental system subsystems; maturity varies |

See [architecture](docs/ARCHITECTURE.md), [configuration reference](docs/CONFIGURATION.md), [training guide](docs/TRAINING.md), and [inference guide](docs/INFERENCE.md).

## Training safety gate

Do not start a new pretraining or SFT run until all of the following are true:

1. Every source used by the tokenizer and training data has documented provenance and permission for the intended use.
2. Sources with unclear or incompatible terms are excluded.
3. Processed data, split manifests, tokenizer metadata and fingerprints are regenerated from one pinned dataset revision.
4. Train/validation/test separation and benchmark leakage checks pass.
5. A validated base checkpoint and reproducible training configuration are available.

See [data governance status](M01_TECHNICAL_AUDIT.md) and the [technical-debt register](docs/TECHNICAL_DEBT.md). The audit identifies Alpaca Cleaned as excluded for non-commercial terms and several other sources as pending/held. Do not treat a successful test suite as data authorization.

## Project status and roadmap

- M01 repository audit and executable baseline: completed; see [M01 technical audit](M01_TECHNICAL_AUDIT.md).
- M02 engineering foundation: completed; see [M02 engineering foundation report](M02_ENGINEERING_FOUNDATION.md).
- Later milestones remain pending. See [full checklist](full_checklist.md).

## Configuration

Model and training settings live in `configs/*.json`. Relative paths are interpreted from the repository root unless a command documents otherwise. See [configuration reference](docs/CONFIGURATION.md).

## Security and responsible use

Never commit credentials, private data, unreviewed corpora, or model artifacts containing restricted data. Treat downloaded data and generated code as untrusted. Do not execute untrusted code outside a restricted environment. See [SECURITY.md](SECURITY.md).

## License

No repository-wide license file is currently declared. Do not infer that the project source, datasets, or model artifacts are licensed for unrestricted reuse. Dataset and artifact rights must be reviewed separately.
