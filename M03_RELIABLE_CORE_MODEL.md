# M03 — Reliable core model and inference architecture

**Status:** DONE  
**Completed:** 2026-12-16  
**Scope:** validated Transformer configuration and inputs, core decoder correctness, generation contracts, and versioned inference checkpoint compatibility.  
**Execution constraints:** free GitHub-hosted CPU runner; no paid compute and no model training.

## Delivered

- Added immutable, typed `ModelConfig` validation and a canonical adapter that accepts the repository's shared configuration envelope while filtering known sibling-architecture settings.
- Hardened direct Transformer construction and token input validation, including dimensions, divisibility, dropout, normalization epsilon, option types, batch/sequence boundaries, integer token IDs, and context/vocabulary bounds.
- Preserved and tested causal attention behavior, tied/untied embeddings, model dimensions, finite outputs and gradients, supported activation/normalization combinations, and a finite tiny optimizer update.
- Added a versioned inference checkpoint contract containing tensor-only model state, canonical model configuration, tokenizer metadata, and SHA-256 identity fingerprints. Saves are atomic; loads use `torch.load(weights_only=True)`, validate schema/version/identity/state keys and shapes, and require strict state loading.
- Documented the inference artifact workflow and the current generation limitations.

## Acceptance evidence

### Configuration and core model
- `tests/test_transformer_model_config.py`: typed/immutable config, canonical envelope, invalid values, architecture adapter compatibility, sibling architecture settings, and hybrid fusion settings.
- `tests/test_transformer_language_model.py`: output dimensions, causal non-leakage, tied/untied embeddings, parameter count, invalid input boundaries, initialization, finite gradients, activation/normalization combinations, and optimizer update.

### Generation
- `tests/test_generation_engine.py`: greedy output, max/min length, EOS, independent batch completion, context truncation, seeded sampling, temperature/top-k/top-p, training/evaluation state restoration, malformed prompts, and invalid logits.
- `tests/test_generation_config.py` and `tests/test_generation_sampling.py`: immutable config, boundary validation, sampling filters, batch behavior, deterministic seeded sampling, and invalid distributions/logits.

### Inference checkpoint
- `tests/test_inference_checkpoint.py`: round trip, exact output equivalence, model/config/tokenizer mismatch rejection, state shape mismatch, unsupported format version, JSON-safe metadata, live model configuration checks, and metadata tamper detection.

### Full CI
- Latest workflow run: [#80 — success](https://github.com/Njap-png/Agron2/actions/runs/49729284644)
- Commit: `84bfa8ae9b960b16120138ce32877a24661d7245`
- Environment: GitHub-hosted Ubuntu, Python 3.11.18, CPU.
- Results: **6,567 passed, 2 skipped, 112 warnings, 2 subtests passed**.
- All workflow steps passed: dependency installation, module compilation, tiny next-token overfit smoke test, packaged checkpoint/tokenizer/generation verification, evaluation artifact preservation, Ruff lint, mypy type check, Bandit security scan, pip-audit, and complete pytest suite.
- pip-audit reported no known vulnerabilities.
- The two skips are CUDA-dependent tests because CUDA is unavailable on the CPU runner.

## Limitations and explicit non-claims

- No KV cache is implemented. Generation recomputes the retained context for every new token; this is documented in `docs/INFERENCE.md`.
- The packaged checkpoint remains a fresh random initialization and produces corrupted output. Passing architecture, smoke, and software tests does **not** establish conversational quality or a usable trained model.
- CUDA-specific behavior was not verified by the CPU runner.
- The inference checkpoint format is currently version 1. Unsupported versions are rejected; no migration is needed until a later schema version is introduced.
- Data governance/provenance is unresolved. This milestone does not authorize pretraining or SFT.

## Exit decision

M03's software contracts and acceptance tests are in place, and the full CPU CI pipeline passed on the recorded commit. The known KV-cache and untrained-checkpoint limitations are explicit and do not block this milestone's defined architecture/inference correctness scope. M03 is complete. M04 and later milestones remain inactive until the next milestone is explicitly started.
