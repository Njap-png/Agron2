# Contributing to Agron 2

## Before changing code

1. Read [README.md](README.md), [architecture](docs/ARCHITECTURE.md), and the relevant configuration/training guide.
2. Check [full_checklist.md](full_checklist.md) and [technical debt](docs/TECHNICAL_DEBT.md) to understand milestone order and known blockers.
3. Open an issue or describe the defect, expected behavior, affected interfaces and test plan.
4. Do not begin a training run using unreviewed data.

## Development setup

Use Python 3.11 and install `requirements-dev.txt` in a virtual environment. Run the test and quality commands documented in README before submitting changes.

## Change requirements

- Keep changes focused and preserve stable public interfaces unless a migration is included.
- Add regression tests for fixed defects.
- Update configuration and documentation when behavior or defaults change.
- Use repository-relative forward-slash paths in committed configs.
- Do not commit credentials, raw personal data, unreviewed datasets, checkpoints or generated artifacts.
- Treat web downloads, dataset rows and generated code as untrusted.
- Avoid logging secrets, full prompts or private dataset content.
- Record benchmark and resource impacts for model/training changes.
- Never bypass manifest, checkpoint, permission or evaluation gates to force a run.

## Branching and commits

- Create a focused branch from `main`.
- Use concise commit messages with a clear action and scope (for example, `fix: validate manifest paths` or `docs: explain training preflight`).
- Keep unrelated changes out of one commit.
- Open a pull request with purpose, risk, test results, screenshots/logs where useful, and remaining limitations.
- Do not merge a change with failing required checks or unresolved critical data/security issues.

## Review checklist

- [ ] Tests cover changed behavior.
- [ ] Full test suite passes.
- [ ] Lint/type/security checks have been reviewed.
- [ ] No secrets or unauthorized data are included.
- [ ] Docs/config references are updated.
- [ ] Compatibility and rollback implications are stated.
