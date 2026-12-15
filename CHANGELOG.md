# Changelog

Notable repository changes are recorded here. This project has not declared a stable semantic-versioning release yet.

## Unreleased

- Added M01 technical audit and a free GitHub Actions CPU baseline workflow.
- Completed M02 engineering foundation: developer setup, architecture/configuration/training/inference documentation, contribution/security guidance, validated configuration boundaries, credential-redacting logging, immutable dataset revision downloads, and CI quality/security gates.
- Constrained vulnerable runtime dependency versions after the audit found advisories in datasets, Pillow and fsspec.
- Constrained supported dependency version ranges and added lint, typing, and security tooling.
- Corrected portable path separators in the pretraining pilot configuration.
