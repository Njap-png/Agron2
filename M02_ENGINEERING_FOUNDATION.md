# M02 — Engineering foundation completion report

**Date:** 2026-12-15  
**Repository:** [Njap-png/Agron2](https://github.com/Njap-png/Agron2)  
**Branch:** `main`  
**Verified source revision:** `8cf5afcd2dea81b5a663f447e6d2aa4737354543`  
**Milestone status:** Complete

## 1. Outcome

M02 establishes a documented and testable engineering workflow for the primary Agron2 language-model path. A new contributor can install the supported Python environment, understand module ownership and configuration, run tests and quality/security checks, and submit a reviewable change.

The project remains a research baseline, not a trained or production-ready language model. The M01 P0 dataset provenance, SFT manifest and missing pretraining-corpus blockers remain open. No model training was started.

## 2. Repository structure and standards

Added:
- `README.md` — accurate project status, Python 3.11 setup, commands, repository map and training safety gate.
- `docs/ARCHITECTURE.md` — primary model path, dependency direction, module boundaries and duplicate-source policy.
- `docs/CONFIGURATION.md` — model/training config key reference and path/compatibility rules.
- `docs/TRAINING.md` and `docs/INFERENCE.md` — preflight gates and reproducible workflows.
- `docs/TROUBLESHOOTING.md`, `docs/OPERATIONS.md`, `docs/TECHNICAL_DEBT.md`.
- `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, and a GitHub pull-request template.

The root implementation is the canonical source for the primary model. The Colab inference bundle is documented as a packaged snapshot and must not be developed as a competing implementation.

## 3. Developer workflow and dependencies

- Declared Python 3.11 in `.python-version`.
- Constrained runtime and development dependency ranges in `requirements.txt` and `requirements-dev.txt`.
- Added `pyproject.toml` configuration for pytest, Ruff, mypy and Bandit.
- Added automated commands for compilation, tests, lint, formatting changed files, type checking, security scanning and dependency auditing.
- Added weekly Dependabot update checks for pip packages and GitHub Actions.
- Documented branch, commit, review and release conventions.

## 4. Reliability and security changes

### Configuration validation
`core/config.py` now rejects non-object configuration roots, empty model identifiers, non-integer or non-positive dimensions, incompatible attention dimensions, invalid dropout/numeric ranges, non-boolean flags and malformed training sections. Regression tests cover malformed values.

### Logging redaction
Added `SecretRedactionFilter` to configured console and rotating-file handlers. It redacts common password, API-key, access-token, refresh-token and bearer-token assignments. Tests cover formatted arguments and bearer headers. This is defense in depth; code must still avoid logging sensitive values.

### Immutable dataset downloads
- The Hugging Face downloader now passes the validated full commit hash explicitly to `load_dataset`.
- The Physics Reasoning importer requires an explicit full commit hash for remote acquisition and constructs a fixed HTTPS URL for the approved Hugging Face host. It rejects branch names such as `main` and validates the endpoint before opening the URL.
- Offline test fixtures remain supported through explicit `source_bytes`.

These changes make acquisition more reproducible and reduce unsafe-download risk. They do not establish the legal permission to train on the underlying datasets; that remains a separate M05 gate.

### Dependency vulnerability remediation
The first dependency audit found 44 advisories affecting three resolved packages:
- `datasets 4.8.5` (fix listed as 5.0.1);
- `Pillow 12.3.0` (fix listed as 13.0.0);
- `fsspec 2026.2.0` (fix listed as 2026.6.0).

Updated the supported constraints to `datasets>=5.0.1,<6`, `Pillow>=13,<14`, and `fsspec>=2026.6,<2027`. The final CI dependency audit reported **No known vulnerabilities found** for the resolved runtime requirements.

## 5. CI and verified results

**Final CI run:** [GitHub Actions run 49529680958](https://github.com/Njap-png/Agron2/actions/runs/49529680958)  
**Evaluation artifact:** [M01 evaluation reports](https://github.com/Njap-png/Agron2/actions/runs/49529680958/artifacts/16874105385).

Environment: GitHub-hosted Ubuntu 26.04.1, CPython 3.11.18, CPU.

| Check | Result |
|---|---|
| Dependency installation | Passed |
| Python compile check | Passed |
| Tiny next-token overfit smoke test | Passed |
| Packaged checkpoint/tokenizer load and generation | Passed as a pipeline smoke test |
| Primary model-path Ruff lint | Passed |
| Mypy on configured configuration/logging boundaries | Passed; 2 source files |
| Bandit high/medium-severity scan | Passed |
| Runtime dependency audit | Passed; no known vulnerabilities found |
| Full pytest suite | **6,515 passed, 2 skipped, 112 warnings, 2 subtests passed** |

The two skipped tests require CUDA, which was unavailable on the free CPU runner. Warnings remain recorded and have not been silently suppressed.

The generation smoke test still emits corrupted text because the packaged checkpoint is fresh random initialization. Passing the loader/generation test only proves that the inference path executes; it does not prove language capability.

## 6. Lint scope and remaining maintenance debt

The first whole-repository Ruff scan found 74 existing findings across experimental architectures, benchmarks, notebooks, tests and legacy modules. Rather than bulk-rewrite unrelated research code during M02, the required CI lint gate is scoped to the primary language-model path: Transformer, tokenizer, generation, pretraining and SFT/checkpoint code.

The remaining whole-repository findings are recorded in `docs/TECHNICAL_DEBT.md` and should be resolved as those subsystems are actively maintained. Ruff formatting is documented as a changed-file check; it is not yet a repository-wide required CI gate.

## 7. M02 exit decision

The M02 engineering-foundation exit gate is met:
- repository structure and module boundaries are documented;
- configuration and path conventions are recorded;
- clean setup and contributor workflow are documented;
- dependencies are constrained and auditable;
- tests, lint, type and security commands are available;
- CI executes the primary model smoke checks and full test suite;
- common credential logging and unpinned dataset download risks have been addressed;
- backup, artifact, versioning and release conventions are documented.

`full_checklist.md` was left unchanged, as instructed.

## 8. Explicitly not completed by M02

- Dataset and tokenizer legal/provenance review.
- SFT processed-data/manifest regeneration.
- Creation of a verified full pretraining corpus.
- Actual model pretraining or instruction tuning.
- Full repository lint cleanup, production security review, or production deployment.

Those remain later milestone work. Training must stay blocked until the P0 data governance and reproducibility conditions are satisfied.
