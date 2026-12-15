# Operational conventions

## Artifact and data backup

- Keep source code and small text manifests in Git.
- Keep raw corpora, processed corpora, checkpoints and evaluation artifacts out of ordinary source commits unless publication is explicitly approved.
- Store approved artifacts in a durable location with access controls and documented retention.
- Record SHA-256, size, source revision, model/tokenizer revision and creation metadata for every retained checkpoint/dataset.
- Maintain at least one independently stored copy of release-critical checkpoints and manifests.
- Test restoration by verifying hashes and loading the restored artifact with the supported loader.
- Never use a backup as a way to preserve data whose license or retention permission is unclear.

## Logs

Use named loggers and configure handlers at the application entry point. Do not configure handlers during module import. Do not write secrets, access tokens, private prompts or raw sensitive dataset rows to logs. Keep logs outside version control.

## Versioning and releases

No stable release version is declared yet. Before the first release, choose and document a versioning policy, tag source revisions, and publish checksums plus software/model/data compatibility metadata. Model weights and datasets require their own immutable identifiers; a source-code tag alone is not sufficient.

## Branch and review policy

Use short-lived feature branches, focused commits and pull requests. Require CI to pass before merging. Preserve the last known-good model/checkpoint and document rollback steps before any production promotion.
