# Feature Map

| Entry Point | Purpose |
| --- | --- |
| `src/t3_dispatcher/__main__.py` | CLI entry point (`serve` default HTTP server and `mint-token` static bearer generator). |
| `src/t3_dispatcher/server.py` | FastMCP server factory, 6 MCP tools, `/mcp` HTTP endpoint, `/healthz` probe, and identity resolution. |
| `src/t3_dispatcher/auth.py` | Static bearer SHA-256 verifier, GitHub OAuth 2.1 provider, JWT key helper, and registration gate middleware. |
| `src/t3_dispatcher/policy.py` | Workspace/provider `ScopePolicy`, per-client `ClientPolicyRegistry`, and mode-restricted policy file loader. |
| `src/t3_dispatcher/config.py` | Environment and mode-0600 env-file loader into immutable validated `Settings`. |
| `src/t3_dispatcher/idempotency.py` | Idempotency key validation, fingerprinting, reservation store, and response sanitization for `t3_start_thread`. |
| `src/t3_dispatcher/audit.py` | Append-only JSONL audit logger with secret-pattern filtering, redaction, and safe identifier validation. |
| `src/t3_dispatcher/t3_client.py` | Local T3 Code CLI wrapper with binary resolution, token validation, and isolated subprocess execution. |
| `requirements.lock` | Hashed runtime dependency lockfile for deterministic production installation. |
| `requirements-dev.lock` | Hashed development and test dependency lockfile (includes runtime lock). |
| `requirements-build.lock` | Hashed build-system dependency lockfile for `--no-build-isolation` installs. |
| `deploy/` | Reference systemd unit and Tailscale Serve/Funnel deployment examples. |
| `scripts/quality/` | Deterministic quality judges (`floor-guard.mjs`, `risk-tier.mjs`) and `SHA256SUMS` integrity manifest. |
| `scripts/verify-t3-dispatcher` | Single repository verifier covering integrity, pytest, runtime smoke, gitleaks, floor-guard, and risk-tier. |
| `.github/workflows/ci.yml` | Pinned read-only GitHub Actions workflow delegating CI checks to `scripts/verify-t3-dispatcher`. |
| `CONSTRAINTS.md` | Machine-checked quality floors enforced by `scripts/verify-t3-dispatcher` and `scripts/quality/floor-guard.mjs`. |
