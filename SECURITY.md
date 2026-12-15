# Security policy

## Supported status

Agron 2 is a research codebase and is not currently a production-hardened service. Do not deploy it with sensitive user data or expose experimental agent/tool modules to untrusted users.

## Reporting a vulnerability

Do not publish credentials, private data, or a working exploit in a public issue. Contact the repository maintainers through a private GitHub security advisory where repository settings permit it. Include affected revision, impact, reproduction steps and mitigations, while minimizing sensitive details.

## Security expectations

- Dataset downloads must use immutable, full commit hashes; the download helpers reject unpinned branch names.
- Configurations validate model dimensions, numeric ranges and boolean flags before use.
- Configured logging handlers redact common password, API-key, access-token and bearer-token assignments. This is defense in depth, not permission to log sensitive data.

- Never commit API keys, passwords, tokens, private keys, or real user data.
- Keep secrets in environment variables or the deployment platform's secret store.
- Treat datasets, downloaded archives, model artifacts and generated code as untrusted.
- Validate file paths and reject traversal outside the intended data/output root.
- Run untrusted code only in a restricted sandbox with CPU, memory, time and network limits.
- Avoid logging credentials, raw prompts, personal data or complete training records.
- Review dependency vulnerability reports and upgrade affected packages deliberately.
- Require explicit approval for destructive, external, financial or account-level actions.
- Do not claim that a security scan proves the application is secure.

## Current limitations

The agent controller, memory manager, sandbox manager and ARIE modules are incomplete placeholders. They must not be treated as implemented security boundaries. The repository currently has no production authentication/authorization service.
