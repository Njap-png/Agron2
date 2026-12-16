# Inference guide

## Current status

The packaged initialization checkpoint can be loaded through the current inference loader, but its metadata identifies it as `fresh_random_initialization`. Its output is corrupted and is not suitable for user-facing answers. This guide documents the smoke-test path, not a quality claim.

## Required artifacts

A compatible inference bundle requires:
- model configuration;
- checkpoint metadata and weights;
- tokenizer JSON and tokenizer metadata;
- generation configuration/defaults;
- matching vocabulary, special-token IDs and model dimensions.

Use `core.checkpointing.InferenceCheckpoint` for versioned inference artifacts. It stores tensor-only model state with model configuration and tokenizer metadata fingerprints, uses PyTorch's `weights_only=True` loading path, writes atomically, and rejects unsupported versions or mismatched model/tokenizer identities before loading weights. Example:

```python
from core.checkpointing import InferenceCheckpoint

# The model exposes its validated, canonical configuration.
model_config = model.model_config

InferenceCheckpoint.save(
    "artifacts/agron-inference.pt",
    model,
    model_config,
    tokenizer_metadata,
)
InferenceCheckpoint.load(
    "artifacts/agron-inference.pt",
    model,
    expected_model_config=model_config,
    expected_tokenizer_metadata=tokenizer_metadata,
)
```

The SFT resume manager in `training/checkpoint_manager.py` is a separate format: it also captures optimizer, scheduler, sampler, progress, and RNG state.

## Reproduce the CPU smoke test

The supported reproducible smoke test is maintained in [the M01 GitHub Actions workflow](../.github/workflows/m01-baseline.yml). It extracts the packaged checkpoint/tokenizer into a temporary directory, loads them on CPU, generates a short deterministic continuation, and records the result in the CI log. The test checks that the pipeline executes; it does not assess answer quality.

## Generation configuration

Generation controls such as maximum new tokens, sampling mode, temperature, top-k/top-p and seed are defined in `core/generation/config.py`. Consult that class for the authoritative supported schema. Keep generation limits bounded for predictable CPU/memory use.

## Limitations

- The current generator does not implement a key/value (KV) cache. It recomputes the model over the retained context for each generated token; context truncation bounds sequence length but does not remove this repeated compute.
Do not expose the current random-initialization checkpoint as a usable assistant. Do not interpret fluent-looking fragments as evidence of training. Re-run the fixed evaluation suite after any future trained checkpoint and compare with the M01 baseline.
