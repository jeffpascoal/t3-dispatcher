# Constraints

Single repository verifier: `./scripts/verify-t3-dispatcher` (`--mode local` or `--mode ci --diff-range <BASE..HEAD>`).
Every row in the table below is protected against lowering, invalidation, duplication, or removal by `scripts/quality/floor-guard.mjs`.

| Metric | Floor | Verification Command |
| --- | --- | --- |
| Pytest suite (pass) | >= 400 | `PYTHONPATH=src pytest -q` |
| Skipped pytest cases | = 0 | `PYTHONPATH=src pytest -q` |
| Runtime smoke /healthz HTTP status | = 200 | `./scripts/verify-t3-dispatcher --mode local` |
| Runtime smoke /mcp unauthenticated HTTP status | = 401 | `./scripts/verify-t3-dispatcher --mode local` |
| Diff secret leaks (gitleaks) | = 0 | `gitleaks git --no-banner --redact` |
