# Configuration reference

All committed paths use forward slashes. Run commands from the repository root unless otherwise stated.

## `configs/model_config.json`

| Key | Meaning |
|---|---|
| `model_name` | Human-readable model identifier |
| `architecture` | Primary architecture label; currently `decoder_transformer` |
| `vocab_size` | Token vocabulary size; must match tokenizer |
| `context_length` | Maximum configured input sequence length |
| `d_model` | Transformer hidden width |
| `n_layers` | Number of Transformer blocks |
| `n_heads` | Attention head count; `d_model` must be divisible by it |
| `d_ff` | Feed-forward hidden width |
| `dropout` | Dropout probability |
| `layer_norm_eps` | Normalization epsilon |
| `initializer_range` | Weight initialization scale |
| `tie_embeddings` | Whether input/output token embeddings are tied |
| `activation` | Feed-forward activation |
| `use_bias` | Whether configured linear layers use bias |
| `use_flash_attention` | Enables PyTorch scaled-dot-product attention path where supported |
| `training` | Legacy/default training values; prefer trainer-specific config for actual runs |
| `activation_checkpointing` | Whether activation checkpointing is enabled |

Current default dimensions: vocabulary 8,192; context 512; hidden width 384; 4 layers; 6 heads; feed-forward width 1,536. These are configuration values, not a statement of model capability.

## Training configs

- `configs/pretraining_config.json`: full pretraining hyperparameters and paths to initialization checkpoint, corpus manifest, source registry, document directory, tokenizer, and output checkpoint directory.
- `configs/pretraining_pilot_config.json`: small pilot pipeline fixture. It is not a substitute for an approved, representative pretraining corpus.
- `configs/sft_config.json`: SFT hyperparameters, processed data directory, split manifest, initialization checkpoint and output checkpoint directory.

Training sections generally define seed, epochs, batch size, gradient accumulation, learning rate, weight decay, gradient clipping, maximum sequence length, scheduler, warmup, precision, and checkpoint interval. The exact supported fields are enforced by the corresponding trainer; update this document when those schemas change.

## Path rules

- Relative paths are intended to be resolved from the repository root.
- Use forward slashes on every platform.
- Do not commit absolute workstation paths, home directories, credentials or private storage paths.
- Before a run, validate that required inputs exist, are readable and match the manifest hashes.
- Output directories should be writable and excluded from source control unless an artifact is deliberately reviewed for publication.

## Compatibility rules

The tokenizer vocabulary size, special-token IDs, model configuration, and checkpoint metadata must agree. A manifest fingerprint mismatch is a hard failure: do not bypass it or rewrite hashes without rebuilding the dataset from its approved source revision.
