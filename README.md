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
- **Optional static Bearer tokens:** supports mode-`0600` SHA-256 token files (`<client_id>:<sha256_hex>`) alongside or instead of GitHub OAuth for private/tailnet bots.
- **Secret-free audit log:** append-only JSONL in `$T3_DISPATCHER_STATE_DIR/audit.jsonl` (mode `0600`) recording timestamps, actor, tool, project/thread IDs, decision, latency, and message SHA-256 (never tokens or raw message bodies).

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

## Running Tests

```bash
.venv/bin/pip install --require-hashes -r requirements-build.lock -r requirements-dev.lock
.venv/bin/pip install --no-build-isolation --no-deps -e .
.venv/bin/pytest
```
