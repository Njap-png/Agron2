# M03 — Reliable core model and inference architecture

**Status:** ACTIVE  
**Milestone:** M03 only. M04 and later milestones remain inactive.  
**Scope:** configuration and interfaces; primary decoder Transformer correctness; generation behavior; model/checkpoint compatibility.  
**Constraints:** free/local/CPU verification first; no model training; no paid compute; do not edit full_checklist.md except evidence-based status updates.

## Inspection findings

- The primary model is `core/architectures/transformer/model.py`, using learned token and positional embeddings, pre-normalized residual blocks, PyTorch scaled-dot-product causal attention, feed-forward layers, final normalization, and a vocabulary projection.
- The Transformer currently validates dimensions and initializer range, but direct constructor calls do not consistently validate dropout, normalization epsilon, or boolean/configuration option types. The JSON config loader has separate validation, so bypassing it leaves a weaker boundary.
- The model input path checks rank, empty sequence, and context length, but does not explicitly reject an empty batch or non-integer token tensors before embedding lookup.
- Generation has typed immutable configuration, logits validation, greedy/sampling/beam paths, EOS handling, and restores the model's original train/eval state after generation.
- SFT checkpointing already has a versioned schema, identity fingerprint, RNG capture, atomic replacement, compatibility checks, and rollback-on-restore-failure. It is a training-resume format, not automatically a versioned inference-artifact contract.
- The packaged Colab inference bundle is a snapshot; root implementation remains canonical.
- Existing tests cover causal non-leakage, output shapes, tied/untied weights, gradients, activation checkpointing, generation configuration, EOS, batching, and deterministic generation. They do not yet prove all direct-constructor validation boundaries or a complete model/tokenizer/config inference artifact compatibility contract.

## Execution plan and acceptance evidence

1. **Configuration and interfaces**
   - Make direct model construction enforce the same numeric/type invariants as the canonical config loader.
   - Define and test explicit token tensor shape, dtype, batch, sequence, and vocabulary boundaries.
   - Verify architecture adapter defaults and optional fields.
2. **Core Transformer**
   - Test embedding and output-projection dimensions, positional limits, causal masking, residual/norm paths, initialization, parameter counts, finite forward values, finite gradients, and a tiny optimizer update.
   - Test supported normalization and activation options and reject invalid values cleanly.
3. **Generation**
   - Test greedy and seeded sampling determinism, EOS/minimum/maximum length, top-k/top-p boundaries, malformed prompts, context truncation, batch independence, and preservation of model training state.
   - Test that invalid logits and invalid token configuration fail clearly.
4. **Checkpoint compatibility**
   - Specify a versioned inference checkpoint payload containing model state, model configuration, tokenizer identity/metadata, and format version.
   - Validate strict loading, key/shape mismatch errors, incompatible tokenizer/config rejection, and save/load output equivalence without unpickling arbitrary objects.
5. **Closeout**
   - Run targeted tests, full pytest, lint/type/security checks, and CPU CI.
   - Record exact commands, counts, environment, limitations, commit hashes, and any remaining blocker in `M03_RELIABLE_CORE_MODEL.md`.
   - Mark M03 DONE only if every M03 acceptance item and the exit gate is evidenced.

## Known dependencies and guardrails

- Data governance remains unresolved; no pretraining or SFT run is authorized by this milestone.
- No verified pretrained checkpoint is available; random initialization is not a usable language model.
- The current CPU/free CI runner cannot validate CUDA-only execution.
- Do not claim conversational quality from architecture tests or tiny overfit smoke tests.
