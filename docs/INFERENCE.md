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

Use the loader in `core/generation/text_generator.py` rather than manually loading a state dictionary. The loader verifies checkpoint metadata and compatibility.

## Reproduce the CPU smoke test

The supported reproducible smoke test is maintained in [the M01 GitHub Actions workflow](../.github/workflows/m01-baseline.yml). It extracts the packaged checkpoint/tokenizer into a temporary directory, loads them on CPU, generates a short deterministic continuation, and records the result in the CI log. The test checks that the pipeline executes; it does not assess answer quality.

## Generation configuration

Generation controls such as maximum new tokens, sampling mode, temperature, top-k/top-p and seed are defined in `core/generation/config.py`. Consult that class for the authoritative supported schema. Keep generation limits bounded for predictable CPU/memory use.

## Limitations

Do not expose the current random-initialization checkpoint as a usable assistant. Do not interpret fluent-looking fragments as evidence of training. Re-run the fixed evaluation suite after any future trained checkpoint and compare with the M01 baseline.
