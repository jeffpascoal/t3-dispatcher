# t3-dispatcher

Agnostic, minimal [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) bridge for dispatching projects and threads to a local [T3 Code](https://t3.codes/) server.

Any MCP-compatible AI assistant, orchestrator, or automation agent can connect over Streamable HTTP (`/mcp`) to discover projects, create new project workspaces inside a configured root, start threads, inspect progress, and send follow-up instructions—without exposing the T3 Code web UI itself to the public internet.

## Features

- **Client-agnostic MCP surface (6 tools):**
  - `t3_list_projects` — lists active T3 Code projects inside `T3_DISPATCHER_ALLOWED_ROOT`.
  - `t3_create_project` — creates a subdirectory inside `T3_DISPATCHER_ALLOWED_ROOT` and registers it via `t3 project add`.
  - `t3_list_threads` — lists recent threads for an allowed project.
  - `t3_start_thread` — starts a new thread (`title`, `provider`/`model`/`options`, `worktree`/`branch`, message passed via `stdin`).
  - `t3_get_thread` — reads thread status and recent messages (verifies project scope before returning data).
  - `t3_send_message` — sends a follow-up message to an existing thread (verifies project scope first).
- **Hard workspace & provider boundary:** every read and write is confined to `T3_DISPATCHER_ALLOWED_ROOT`, with optional substring denylists (`T3_DISPATCHER_DENY_PATTERNS`, `T3_DISPATCHER_DENY_PROVIDERS`) or explicit provider allowlists. With `T3_DISPATCHER_ALLOWED_PROVIDERS` set, the boundary is fail-closed: `t3_start_thread` without `provider`, `model` and `options` uses `T3_DISPATCHER_DEFAULT_PROVIDER`/`T3_DISPATCHER_DEFAULT_MODEL` or is refused, any partial provider/model pair is refused, and `t3_send_message` refuses threads whose provider is outside the allowlist or unknown. Run separate instances with separate roots for completely isolated workspaces.
- **GitHub OAuth 2.1 via FastMCP + registration gate:**
  - Uses FastMCP's native `GitHubProvider` (OAuth 2.1 + PKCE + Dynamic Client Registration / CIMD) restricted to `T3_DISPATCHER_ALLOWED_GITHUB_USERS` (fail-closed).
  - Registration is **closed by default** (`T3_DISPATCHER_ALLOW_REGISTER=false`). Open it briefly while pairing a new MCP client, then close it again; registered clients and signing keys persist in `T3_DISPATCHER_STATE_DIR`.
- **Optional static Bearer tokens & per-client policies:** supports mode-`0600` SHA-256 token files (`<client_id>:<sha256_hex>`) alongside or instead of GitHub OAuth for private/tailnet bots, plus optional fail-closed per-`client_id` authorization via `T3_DISPATCHER_CLIENT_POLICIES_FILE` (mode `0600` or `0400`, schema `version: 1`, default-deny for unlisted `bearer` clients, while `github_oauth` keeps global `ScopePolicy`).
- **Secret-free audit log:** append-only JSONL in `$T3_DISPATCHER_STATE_DIR/audit.jsonl` (mode `0600`) recording timestamps, actor, tool, logical `client_id`, optional `auth_source` (`github_oauth` or `static_bearer` in hybrid `MultiAuth` mode, omitted in single-provider/`none` modes), `project_id` (omitted before project approval), `thread_id` (omitted on identity/authorization denials before handler execution; preserved on post-auth project/scope denials when safe), decision, redacted reason (without echoing denied project or provider inputs), latency, and message SHA-256 (never tokens, JWTs, credentials, or raw message bodies; unsafe or secret-like IDs are omitted).

## Quick Start

### 1. Install

```bash
python3 -m venv .venv
.venv/bin/pip install --require-hashes -r requirements-build.lock -r requirements.lock
.venv/bin/pip install --no-build-isolation --no-deps -e .
```

### 2. Configure

Copy `.env.example` to a private file (e.g. `~/.config/t3-dispatcher/env`, mode `0600`):

```bash
mkdir -p ~/.config/t3-dispatcher
chmod 700 ~/.config/t3-dispatcher
cp .env.example ~/.config/t3-dispatcher/env
chmod 600 ~/.config/t3-dispatcher/env
```

Set at minimum:

- `T3_DISPATCHER_ALLOWED_ROOT` — absolute path to the workspace root this instance may access.
- Either GitHub OAuth (`T3_DISPATCHER_PUBLIC_URL`, `T3_DISPATCHER_GITHUB_CLIENT_ID`, `T3_DISPATCHER_GITHUB_CLIENT_SECRET`, `T3_DISPATCHER_ALLOWED_GITHUB_USERS`) or `T3_DISPATCHER_BEARER_TOKENS_FILE` (or both).

### 3. Run

```bash
T3_DISPATCHER_ENV_FILE=~/.config/t3-dispatcher/env .venv/bin/t3-dispatcher
```

The MCP endpoint is served at `http://127.0.0.1:3780/mcp` and health checks at `GET /healthz`.

## Pairing a Remote MCP Client (GitHub OAuth + Tailscale Funnel)

1. Create a **GitHub OAuth App** with callback URL `https://<your-public-host>/auth/callback`.
2. Keep the T3 Code server private on your tailnet and expose **only** `t3-dispatcher` over HTTPS (for example using an isolated Tailscale Funnel sidecar — see [`deploy/tailscale/`](deploy/tailscale/)).
3. Temporarily set `T3_DISPATCHER_ALLOW_REGISTER=true` and restart `t3-dispatcher`.
4. Add `https://<your-public-host>/mcp` as a custom MCP connector in your client and complete the GitHub OAuth login.
5. Set `T3_DISPATCHER_ALLOW_REGISTER=false` and restart `t3-dispatcher`. Previously paired clients remain stored in `T3_DISPATCHER_STATE_DIR/oauth-store`, while `POST /register` returns `403 registration_closed`.

## Static Bearer Tokens (Private / Tailnet Clients)

Generate a token and store **only** the `<client_id>:<sha256>` line in a mode-`0600` file:

```bash
.venv/bin/t3-dispatcher mint-token my-bot
```

Point `T3_DISPATCHER_BEARER_TOKENS_FILE` at that file. Updates to the file are picked up automatically on modification.

### Per-Client Authorization Policies (`T3_DISPATCHER_CLIENT_POLICIES_FILE`)

To restrict static Bearer clients to specific T3 project IDs across all 6 MCP tools, point `T3_DISPATCHER_CLIENT_POLICIES_FILE` (directly or inside `T3_DISPATCHER_ENV_FILE`) at a JSON file with exact permissions `0600` or `0400`:

```json
{
  "version": 1,
  "clients": {
    "my-bot": {
      "allowed_project_ids": ["project-id-1"],
      "allow_create_project": false
    }
  }
}
```

- **Default-deny for `bearer`:** when configured, any Bearer `client_id` absent from `clients` is denied fail-closed before touching T3 state or `idempotency.jsonl`. `client_id` matching is case-sensitive, `allowed_project_ids: []` revokes all projects, and `allow_create_project` defaults to `false`.
- **Intersection only:** per-client policies only narrow `ScopePolicy` (`T3_DISPATCHER_ALLOWED_ROOT` / `T3_DISPATCHER_DENY_PATTERNS`) and never widen it.
- **`github_oauth` unchanged:** authenticated `github_oauth` users keep global `ScopePolicy`.
- **Hybrid `MultiAuth` stability & isolation:** when both GitHub OAuth and static Bearer tokens are enabled, `t3-dispatcher` assigns explicit, stable `MultiAuth` source IDs (`github_oauth` and `static_bearer`) so `client_policies.json` matches logical Bearer `client_id`s, `idempotency.jsonl` scopes stay isolated cross-source and invariant across `T3_DISPATCHER_PUBLIC_URL` changes, and `audit.jsonl` records the logical `client_id` together with `auth_source`.
- **Startup-only & auth required:** the policy file is loaded once at startup (restart `t3-dispatcher` after editing) and cannot be combined with `T3_DISPATCHER_INSECURE_NO_AUTH=true`.
- **`.env` quoting (`T3_DISPATCHER_ENV_FILE`):** `python-dotenv` strips unquoted leading/trailing whitespace, so paths with trailing spaces must be wrapped in double quotes (for example `T3_DISPATCHER_CLIENT_POLICIES_FILE="/path/policies.json "`); unquoted whitespace-only values are parsed as empty, whereas quoted whitespace-only values (`"   "`) are rejected at startup.

## Running Tests

```bash
.venv/bin/pip install --require-hashes -r requirements-build.lock -r requirements-dev.lock
.venv/bin/pip install --no-build-isolation --no-deps -e .
.venv/bin/pytest
```
