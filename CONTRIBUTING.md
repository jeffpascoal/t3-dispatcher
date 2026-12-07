# Contributing

Contributions, bug reports, and pull requests are welcome.

## Design Principles

Keep `t3-dispatcher` small, client-agnostic, and fail-closed:

- **Client-agnostic:** do not couple code, docs, or defaults to any specific AI assistant, vendor, or private infrastructure.
- **Minimal dependencies:** avoid adding frameworks or services when standard library modules or existing FastMCP features are enough.
- **Fail-closed security:** preserve mandatory authentication (unless explicitly bypassed on loopback), strict workspace root confinement, secret-free audit logs, and closed-by-default dynamic client registration (`T3_DISPATCHER_ALLOW_REGISTER=false`).

## Local Setup & Tests

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
```

New behavior or bug fixes should include unit or integration tests under `tests/`.

## Issues

When opening an issue, include:

- `t3-dispatcher` commit/version, Python version, and T3 Code CLI version.
- Relevant redacted configuration keys (never real tokens, secrets, or private hostnames).
- Minimal steps to reproduce and expected vs. actual behavior.

## Pull Requests

1. Fork the repository and create a focused branch from `main`.
2. Keep diffs small and avoid unrelated formatting changes.
3. Verify `.venv/bin/pytest` passes and double-check that no credentials, local paths, or private URLs are included in code, tests, or commit messages.
