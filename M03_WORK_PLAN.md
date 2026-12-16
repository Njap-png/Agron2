# M03 — Reliable core model and inference architecture

**Status:** DONE  
**Milestone:** M03 complete. M04 and later milestones remain inactive.  
**Scope:** configuration and interfaces; primary decoder Transformer correctness; generation behavior; model/checkpoint compatibility.  
**Constraints:** free/local/CPU verification first; no model training; no paid compute.

## Completed implementation

- Added immutable, typed ModelConfig validation and a canonical adapter for the shared repository configuration envelope, including known sibling-architecture settings.
- Hardened direct Transformer constructor validation and token tensor boundaries: dimensions, divisibility, dropout, normalization epsilon, option types, empty batches/sequences, integer token IDs, context length, and vocabulary bounds.
- Added/expanded tests for causal non-leakage, model dimensions, tied/untied embeddings, positional/context limits, initialization, finite forward values and gradients, supported activations/normalizations, and a tiny optimizer update.
- Verified generation behavior for greedy and seeded sampling, EOS/min/max length, top-k/top-p, malformed prompts, context truncation, independent batching, invalid logits, and model training-state restoration.
- Added versioned inference checkpoint save/load with tensor-only state, config/tokenizer fingerprints, atomic writes, weights-only loading, strict key/shape validation, mismatch rejection, and output-equivalence tests.
- Documented the inference contract and explicit KV-cache and random-initialization limitations.

## Verification

- Full CI: [run #80 — success](https://github.com/Njap-png/Agron2/actions/runs/49729284644)
- Verified commit: 84bfa8ae9b960b16120138ce32877a24661d7245
- Environment: GitHub-hosted Ubuntu, Python 3.11.18, CPU.
- Full pytest: **6,567 passed, 2 skipped, 112 warnings, 2 subtests passed**.
- CI steps passed: dependency installation, module compilation, tiny next-token overfit smoke test, packaged checkpoint/tokenizer/generation verification, evaluation artifact preservation, Ruff, mypy, Bandit, pip-audit, and full pytest.
- pip-audit: no known vulnerabilities.
- CUDA-only tests were skipped because the runner is CPU-only.

See [M03_RELIABLE_CORE_MODEL.md](M03_RELIABLE_CORE_MODEL.md) for the complete evidence and limitations.

## Limitations and guardrails

- No KV cache is implemented; generation recomputes the retained context for every token. This is documented in docs/INFERENCE.md.
- The packaged checkpoint is fresh random initialization and produces corrupted output. Passing software tests does not establish conversational quality or a usable trained model.
- CUDA behavior is not verified by CPU CI.
- Inference checkpoint format is version 1. Unsupported versions are rejected; no migration is applicable until a later schema version exists.
- Data governance/provenance remains unresolved. No pretraining or SFT is authorized by M03.

## Exit decision

M03's documented software contracts and acceptance tests are complete, and the full CPU CI pipeline passed. Known limitations are explicit and do not block the defined architecture/inference correctness scope. **M03 is DONE.** M04 and later milestones remain inactive until explicitly started.
