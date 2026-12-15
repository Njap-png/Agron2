# M01 — Repository Baseline and Technical Audit

**Audit date:** 2026-12-15  
**Repository:** [Njap-png/Agron2](https://github.com/Njap-png/Agron2)  
**Branch audited:** `main`  
**Evidence revision:** `1367ee4b7091353b580c55e74b524e17711d41e7`  
**Status:** M01 audit exit gate met; implementation blockers are recorded for the next milestone.

> This report records inspected source, executed checks, and measured results. It does not claim that Agron2 is a trained or capable language model. The project checklist was intentionally left unchanged.

## 1. Executive result

The repository is a substantial Python/PyTorch research codebase with a functioning decoder-only Transformer implementation, tokenizer, generation stack, training loops, checkpoint verification, and a large automated test suite. The main model path passes the current test suite and a small overfit experiment. A packaged initialization checkpoint can be loaded with the current model loader, and the tokenizer can generate text.

However, the packaged checkpoint metadata explicitly identifies it as **fresh random initialization** (seed 42), not pretrained weights. The reproduced generation is visibly corrupted. The existing evaluation suite confirms that the current model is not useful as a conversational or reasoning model yet.

The most important blockers are data governance and data reproducibility:
- The tokenizer provenance audit says training eligibility has not been established.
- One tokenizer source, Alpaca Cleaned, is explicitly excluded because of its non-commercial license; several other sources remain pending or held.
- The SFT split includes the English/Alpaca-derived data, and the SFT trainer does not enforce the source eligibility decisions.
- The saved SFT manifest fingerprints do not match the current tracked dataset files, so the current SFT trainer rejects the data before training.
- The default pretraining corpus manifest and document directory configured for full pretraining are absent.
- The available 60-document pilot corpus is a smoke-test corpus, not a meaningful pretraining corpus; its manifest records zero tokens for every document and zero total tokens.

**Recommendation:** Do not start SFT or large-scale pretraining until tokenizer and dataset rights are resolved, eligible corpora are rebuilt, and their manifests are regenerated.

## 2. Repository inventory and architecture map

The default branch contains 684 tracked files across configuration, model, training, data, evaluation, tests, scripts, and research/algorithm packages. The root has no README file. There was no GitHub Actions workflow before this audit; a baseline workflow has now been added at `.github/workflows/m01-baseline.yml`.

The main language-model execution path is:

1. `configs/model_config.json` defines an 8,192-token vocabulary, 512-token context, 384-dimensional hidden state, 4 Transformer blocks, 6 attention heads, and 1,536-dimensional feed-forward layers.
2. `core/tokenization/tokenizer.py` loads the Byte-Level BPE tokenizer and validates vocabulary and special-token IDs.
3. `core/architectures/transformer/model.py` implements the decoder-only Transformer with pre-normalized residual blocks and tied input/output embeddings by default.
4. `core/architectures/transformer/attention.py` uses PyTorch scaled dot-product attention with `is_causal=True`.
5. `core/generation/engine.py` and `core/generation/text_generator.py` implement autoregressive generation and decoding.
6. `training/pretraining/` implements raw-text next-token pretraining; `training/sft_trainer.py` and `training/sft_dataset.py` implement assistant-only supervised fine-tuning.
7. `training/sft_model_loader.py` verifies checkpoint metadata, configuration, file size, SHA-256, parameter count, state-dict keys, embedding tying, and finite parameter values before loading.

The training loss shifts logits and targets by one token and ignores masked labels with `-100`. SFT examples mask prompt/context tokens and padding so only assistant targets contribute to loss. Gradient accumulation, optimizer updates, validation, checkpoint resume, and fingerprint checks are covered by tests.

The repository also contains a broad collection of alternate neural architectures and algorithm experiments. These should not be confused with the primary Agron language-model path.

## 3. Baseline execution evidence

The free GitHub-hosted CPU workflow ran on Python 3.11.18 and completed successfully.

| Check | Result |
|---|---:|
| Dependency installation | Passed |
| Python compile check | Passed |
| Full pytest suite | **6,503 passed** |
| Skipped tests | 2 |
| Warnings | 112 |
| Additional subtests | 2 passed |
| Tiny next-token overfit | Passed |
| Packaged checkpoint load and tokenizer validation | Passed |
| Generation smoke test | Passed technically; generated text is not coherent |
| Four-benchmark evaluation suite | Completed and saved as an artifact |

The tiny overfit test reduced loss from **3.49862099** to **0.00016334** over 80 optimizer updates on a small synthetic sequence. This verifies that the basic forward/loss/backward/update path can learn a tiny batch; it does not establish generalization or language capability.

**CI run:** [M01 baseline run](https://github.com/Njap-png/Agron2/actions/runs/49522055155)  
**Evaluation artifact:** [Download the four JSON evaluation reports](https://github.com/Njap-png/Agron2/actions/runs/49522055155/artifacts/16869082765)  
The artifact is retained by GitHub for 30 days from 2026-12-15.

## 4. Checkpoint and generation findings

The repository root does not contain an extracted checkpoint under the default `checkpoints/agron2/initialization` path. However, `colab_gpu_inference/agron2_gpu_inference.zip` contains a packaged initialization checkpoint, and the adjacent package manifest lists its metadata and SafeTensors weights.

The CI smoke test extracted only the required package files into a temporary directory and loaded them with the current `training/sft_model_loader.py`. The loader's strict metadata, hash, size, parameter-count, key, embedding-tying, and finite-value checks passed. The package tokenizer also loaded and passed vocabulary/context checks.

The checkpoint metadata reports:
- Initialization method: `fresh_random_initialization`
- Seed: 42
- Initializer range: 0.02

A deterministic 24-token continuation for “Explain photosynthesis in simple terms.” was:

```text
zrUtil zrUtilcr immediaterameworkramework imperson inc inc common common modify difficAreaachesacheswisepxpx – – – boundaries boundaries
```

This reproduces the corrupted-generation symptom. It is consistent with the checkpoint being random initialization rather than a trained language model.

There is also a second copy of model/tokenizer source inside the Colab inference package. Its package manifest records different source-file sizes for some Transformer files than the root implementation, so the two copies may drift. The packaged checkpoint did load against the root implementation in the smoke test, but the duplicated source should eventually be consolidated or versioned explicitly.

## 5. Evaluation baseline

The existing four evaluators were run against the packaged random-initialization checkpoint. The JSON reports are preserved in the linked CI artifact.

| Benchmark | Result |
|---|---:|
| English conversation | 4/12 scenarios fully compliant (33.3%); 27/38 rule checks passed (71.1%) |
| Instruction following | 0/12 cases fully compliant; 2/16 rule checks passed (12.5%) |
| Mathematics and reasoning | 0/12 correct (0%) |
| Programming and cybersecurity | 0/24 fully correct (0%); 1/97 concepts passed (1.03%) |

The English 71.1% figure is a simple rule-check rate, not a conversational-quality score. The evaluator explicitly reports conversation quality as `not_assessed`; the other evaluators also leave answer quality or technical accuracy unassessed or requiring human review. These metrics must not be presented as proof of intelligence or safe cybersecurity competence.

## 6. Data, provenance, and training blockers

### 6.1 Tokenizer provenance

`data/manifests/tokenizer_provenance_audit.json` reports:
- 6 tokenizer training files;
- 7 source entries;
- 4 sources pending provenance review;
- 1 source explicitly excluded;
- 1 candidate held pending review;
- 1 acquisition incomplete;
- `training_eligibility_established: false`.

Alpaca Cleaned is explicitly excluded because its dataset card/upstream documentation identifies CC BY-NC 4.0, which conflicts with the project's stated commercial-use requirement. GSM8K is held pending missing historical revision evidence and a required MIT notice. The Nan-Do Python and JavaScript sources are held because the local acquisition does not preserve the underlying repository/revision/license mapping. Other sources remain pending review.

The audit itself warns that local file integrity does not establish licensing or training permission. The tokenizer should not be treated as authorized for new training until this provenance issue is resolved.

### 6.2 SFT manifest drift

The saved `data/manifests/sft_split_manifest.json` fingerprints do not match the current Git-tracked files:

| File | Manifest bytes | Current bytes |
|---|---:|---:|
| english.txt | 762,995 | 754,577 |
| mathematics.txt | 545,702 | 539,154 |
| python.txt | 1,102,758 | 1,077,572 |
| javascript.txt | 1,004,029 | 975,205 |
| cybersecurity.txt | 3,886,015 | 3,880,812 |
| science_physics.txt | 965,549 | 954,670 |
| tokenizer_metadata.json | 1,698 | 1,651 |
| processed_dataset_expanded_manifest.json | 1,002,856 | 966,606 |

The tokenizer JSON and model config sizes match their recorded fingerprints, but the dataset and metadata differences are sufficient to invalidate the complete manifest. `SFTTrainer._load_verified_manifest()` rebuilds the current fingerprints and rejects the saved manifest when they differ. The present SFT run therefore cannot proceed with the tracked files.

The split contains 1,000 examples per subject, including the English subject derived from the excluded Alpaca dataset. The trainer verifies fingerprints but does not enforce the source-provenance eligibility decisions. Regenerating the manifest without resolving this source decision would merely make an ineligible dataset appear reproducible.

### 6.3 Pretraining corpus

The default `configs/pretraining_config.json` points to:
- `data/manifests/pretraining_corpus_manifest.json`
- `data/raw/pretraining/documents`

Neither path exists in the tracked repository.

The pilot config points to a separate 60-document synthetic corpus. Its source registry and document reviews mark the pilot as approved CC0 original material, but its manifest reports `total_tokens: 0` and `token_count: 0` for every non-empty document. This is a small pipeline fixture, not a meaningful language-model pretraining corpus.

A verified portability defect was fixed: Windows-style backslashes in `configs/pretraining_pilot_config.json` were replaced with portable forward-slash paths. The corrected config is now on `main`.

## 7. Other implementation and maintenance findings

- Seven feature modules are empty placeholders: `agents/controller.py`, `algorithms/registry.py`, `algorithms/selector.py`, `improvement/arie.py`, `improvement/experiment_manager.py`, `memory/manager.py`, and `security/sandbox_manager.py`. Three additional zero-byte files are package `__init__.py` markers and are not, by themselves, defects.
- The root has no README, making setup and subsystem boundaries harder to discover.
- The Colab inference package duplicates model/tokenizer code and includes a large ZIP artifact; source drift needs explicit versioning or consolidation.
- The primary Transformer path has causal attention and shape/future-token tests. No GPU execution or performance benchmark was run in this free CPU baseline.
- The security/agent/memory/improvement directories do not currently provide working implementations through their empty entry-point modules; do not claim those product capabilities are implemented.

## 8. Changes made during M01

1. Added `.github/workflows/m01-baseline.yml` on `main`. It installs the development dependencies on a free GitHub-hosted CPU runner, compiles project modules, runs a tiny overfit smoke test, validates and loads the packaged checkpoint/tokenizer, reproduces generation, runs the four evaluation suites, preserves their JSON reports as an artifact, and runs the full pytest suite.
2. Corrected the Windows-style paths in `configs/pretraining_pilot_config.json` to portable forward-slash paths.
3. Left `full_checklist.md` unchanged, as instructed.

No large training run was started. No paid compute was used. No unverified data or licensing decisions were silently changed.

## 9. Ranked repair backlog

| Priority | Blocker | Required resolution | Dependency / estimate |
|---|---|---|---|
| P0 | Tokenizer provenance is not established; Alpaca is excluded and other sources are pending/held | Complete source-level rights review; exclude rejected data; rebuild tokenizer only from approved sources; publish new hashes and audit | First blocker; estimate 2–5 engineering days plus rights-holder review time |
| P0 | SFT dataset/manifest fingerprints disagree | After data eligibility is resolved, rebuild processed datasets, split manifest, provenance mapping, and fingerprints from one pinned revision | Depends on P0 provenance; 1–3 days |
| P0 | Full pretraining corpus is missing | Acquire/select an appropriately licensed corpus, pin revisions, review document-level rights/content, create a non-empty validated manifest and real token counts | Depends on source approval; 2–7+ days |
| P1 | Current packaged weights are random initialization | Establish a reproducible initialization → pretraining → checkpoint pipeline, then measure held-out loss and quality | Requires approved tokenizer/corpus and a separately costed training environment |
| P1 | Current generation/evaluation quality is unacceptable | After a trained checkpoint exists, run the same fixed generation and benchmark suite; compare against this preserved baseline | Depends on P0/P1 training work |
| P2 | Seven agent/memory/ARIE/security/algorithm feature modules are empty | Define interfaces and implement/test these only in their relevant later milestones | Separate subsystem work; do not block model training |
| P2 | Duplicate inference package can drift from root source | Choose one canonical implementation or pin/package the exact source revision with the checkpoint | 1–2 days |
| P2 | Missing root developer documentation | Add installation, training, inference, data-governance, and limitations documentation | 0.5–1 day |

**First critical blocker:** tokenizer/data provenance. Until it is resolved, rebuilding manifests alone is not sufficient and new training should remain blocked.

## 10. M01 exit decision

The M01 audit exit gate is met: the repository has a reproducible test baseline, a tiny learning check, a verified checkpoint-load/generation reproduction, current evaluation reports, an implementation inventory, and a ranked evidence-backed repair backlog.

This does **not** mean the model is trained, the data is authorized for training, or the autonomous product is complete. The next milestone must begin with the P0 data-governance and reproducibility blockers. No later milestone has been started by this report.
