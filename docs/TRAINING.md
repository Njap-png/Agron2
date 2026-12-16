# Training guide

## Current status

**Do not start full pretraining or SFT yet.** The M01 audit found unresolved source permissions/provenance, SFT manifest drift, and a missing full pretraining corpus. The packaged initialization checkpoint is randomly initialized. These are gating issues, not optional warnings.

## Required preflight

Before any training run:

1. Resolve and record the license, provenance, permitted use and revision of every source.
2. Exclude sources with unclear or incompatible rights.
3. Rebuild the tokenizer only from approved sources if its training corpus changes.
4. Rebuild processed data and split manifests from pinned source revisions.
5. Check document-level deduplication and train/validation/test leakage.
6. Confirm tokenizer/model/checkpoint compatibility.
7. Run the tiny overfit and checkpoint save/resume tests.
8. Estimate runtime, storage and compute cost before scaling.

## Dataset acquisition

The Hugging Face downloader requires a full 40-character commit hash and records it in the dataset manifest. The Physics Reasoning importer also requires an explicit immutable revision for remote downloads; its fixed HTTPS host is validated before the request. A local/offline byte fixture can still be supplied to the import function for tests. This revision pin does not replace the source-license review required before training.

## Pretraining

The full pretraining configuration is `configs/pretraining_config.json`. It expects an initialization checkpoint, tokenizer files, a source registry, a manifest and a document directory. The default corpus paths were absent at the M01 audit. Do not create placeholder manifests or point the configuration at the pilot corpus to make the command appear runnable.

## Pilot corpus

`configs/pretraining_pilot_config.json` targets a small CC0 original-text pipeline fixture. M01 corrected its path separators. The current pilot manifest records zero tokens for the documents, so this corpus is suitable only for validating ingestion/control flow after token counting is corrected; it is not meaningful language-model training data.

## Supervised fine-tuning

The SFT configuration is `configs/sft_config.json`. The trainer verifies the split manifest fingerprints and now also requires `data/manifests/sft_training_eligibility.json`. That attestation must bind the exact processed dataset manifest and source registry hashes, list every used source, and record approved license/provenance evidence, immutable source revisions, and approved record counts. Every source must have approved license, content, and access reviews plus explicit `training_eligibility: eligible` and `approved_revision` registry fields.

The current processed manifest predates the explicit source-ID mapping and the SFT split-manifest fingerprints disagree with tracked files. Therefore SFT remains blocked. Do not create an eligibility attestation, regenerate hashes, or bypass verification until the source rights and record-level lineage are resolved.

## Reproducibility record

Every run should preserve:
- source commit and clean/dirty working-tree state;
- Python, PyTorch, CUDA/accelerator and dependency versions;
- full resolved configuration and random seeds;
- tokenizer ID/hash and dataset manifest/hash;
- checkpoint source/hash;
- training and validation loss by optimizer step;
- optimizer, scheduler, scaler and RNG state in resumable checkpoints;
- throughput, peak memory, duration and hardware;
- evaluation report and known limitations.

Do not commit large checkpoints or raw datasets unless the rights, storage and distribution policy explicitly allow it.
