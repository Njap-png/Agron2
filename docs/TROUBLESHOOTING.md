# Troubleshooting

## Dependency installation

Use Python 3.11 and an isolated virtual environment. Upgrade pip, then install `requirements-dev.txt`. If a platform cannot install a PyTorch wheel, use the official PyTorch installation selector for that platform and record the selected build; do not silently substitute an incompatible accelerator build.

## Test failures

Run the failing test alone first:

```bash
python -m pytest -q tests/path_to_test.py::test_name
```

Then run the full suite. Preserve the traceback and environment versions. Do not mark a failure as environmental without reproducing it in the supported CI environment.

## SFT manifest fingerprint mismatch

The SFT trainer compares actual file fingerprints with the saved split manifest. A mismatch means the data differs from the manifest's source snapshot. Do not bypass this check. Resolve source provenance, regenerate processed files from pinned inputs, and regenerate all associated manifests as one reviewed data build.

## Missing pretraining corpus

The full pretraining config references a manifest and raw document directory that were not present in the M01 inventory. Obtain and review permitted sources before creating these inputs. The pilot corpus is not a replacement for a representative corpus.

## Checkpoint loading

Check that checkpoint metadata, weights, model config and tokenizer belong to the same model revision. Use the supported loader so SHA-256, sizes, tensor keys and parameter metadata are verified. Do not rename weights or edit metadata to suppress validation errors.

## Corrupted output

The packaged initialization checkpoint is fresh random initialization. Corrupted generation is expected and is not fixed by changing temperature or sampling settings. Train only after the data governance and reproducibility gates pass.

## CI and quality checks

- Test run: `python -m pytest -q`
- Lint: `ruff check .`
- Type check: `mypy`
- Security scan: `bandit -r core training data evaluation -ll`
- Dependency audit: `pip-audit -r requirements.txt`

See the GitHub Actions run for the exact environment and logs.
