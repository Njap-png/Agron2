# Architecture and module boundaries

## Primary language-model path

The supported language-model path is deliberately narrower than the repository's collection of experimental architectures:

1. **Configuration** — `configs/model_config.json` and the training-specific JSON files define model dimensions and run parameters.
2. **Tokenizer** — `core/tokenization/` loads the configured tokenizer and checks vocabulary/special-token compatibility.
3. **Model** — `core/architectures/transformer/` contains the primary decoder-only Transformer. `ModelConfig` is the immutable typed configuration contract; the architecture adapter accepts either that type or the canonical JSON config mapping and validates it before constructing layers.
4. **Generation** — `core/generation/` owns generation parameters and autoregressive decoding.
5. **Learning primitives** — `core/learning/` contains shared loss/optimization helpers.
6. **Data** — `data/` owns ingestion, source registries, processed corpora and manifests.
7. **Training** — `training/pretraining/` owns next-token pretraining; the SFT trainer owns supervised fine-tuning and checkpoint recovery.
8. **Evaluation** — `evaluation/` runs fixed task suites and writes machine-readable reports.

## Dependency direction

Preferred dependency direction:

```text
configs + data
     |       \
     v        v
 tokenizer -> training pipelines
     |              |
     v              v
 core model <--- learning utilities
     |
     v
 generation -> evaluation
```

- Core model code should not import command-line scripts, evaluation suites, or product UI.
- Training may depend on core model, tokenizer, data and learning utilities; core model must not depend on training.
- Evaluation may call the public inference/generation interface; it must not silently alter model weights or training data.
- Scripts and entry points orchestrate modules; business logic belongs in importable modules.
- Experimental architectures remain isolated from the primary Transformer until comparative measurements justify promotion.
- The primary model exposes a defensive-copy `model_config` mapping; inference checkpoints compare this live configuration with the saved and expected configuration before loading weights.
- Agent, memory, ARIE and sandbox modules are experimental/planned and are not currently guaranteed product capabilities.

## Configuration and paths

- Keep configuration in JSON under `configs/`; document each key in [CONFIGURATION.md](CONFIGURATION.md).
- Use repository-relative paths with forward slashes in committed configuration.
- Resolve relative paths against an explicitly documented project root, not the caller's incidental working directory.
- Never place secrets, access tokens, personal data or machine-specific absolute paths in configuration files.
- Checkpoint and dataset locations must be explicit and validated before a run begins.

## Logging and errors

Use the shared logger from `core.monitoring`. Library modules should obtain named loggers and must not configure global handlers during import. The CLI/application boundary configures handlers. Raise typed, actionable exceptions at module boundaries; do not swallow errors or log secret values. Avoid logging raw prompts or dataset records by default.

## Duplicate implementations

The Colab inference bundle contains a copy of model/tokenizer code. Treat it as a packaged snapshot, not a second canonical source. Any future bundle release must identify the source commit and pass the same compatibility smoke tests as the root implementation. Do not edit both copies independently.
