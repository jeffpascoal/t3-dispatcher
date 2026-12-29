from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from fastmcp.server.auth import AccessToken, TokenVerifier

from t3_dispatcher.auth import (
    StaticBearerTokenVerifier,
    _AllowedUsersVerifier,
    hash_token,
)
from t3_dispatcher.config import Settings
from t3_dispatcher.server import create_http_app


def test_settings_fail_closed_without_auth(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No authentication configured"):
        Settings.from_env({"T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path)})


def test_settings_fail_closed_github_without_allowed_users(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ALLOWED_GITHUB_USERS"):
        Settings.from_env(
            {
                "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
                "T3_DISPATCHER_PUBLIC_URL": "https://dispatcher.example.ts.net",
                "T3_DISPATCHER_GITHUB_CLIENT_ID": "cid",
                "T3_DISPATCHER_GITHUB_CLIENT_SECRET": "csecret",
            }
        )


def test_settings_insecure_no_auth_blocks_non_loopback(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="loopback"):
        Settings.from_env(
            {
                "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
                "T3_DISPATCHER_HOST": "0.0.0.0",
                "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
            }
        )


@pytest.mark.asyncio
async def test_static_bearer_verifier_permissions_and_reload(tmp_path: Path) -> None:
    tokens_file = tmp_path / "tokens.sha256"
    raw_token = "tok_super_secret_123"
    tokens_file.write_text(f"bot-one:{hash_token(raw_token)}\n", encoding="utf-8")
    os.chmod(tokens_file, 0o644)

    with pytest.raises(PermissionError, match="0600"):
        StaticBearerTokenVerifier(tokens_file)

    os.chmod(tokens_file, 0o600)
    verifier = StaticBearerTokenVerifier(tokens_file)

    ok = await verifier.verify_token(raw_token)
    assert ok is not None
    assert ok.client_id == "bot-one"
    assert await verifier.verify_token("wrong-token") is None

    # Hot-reload after revoking / rotating token
    new_token = "tok_rotated_456"
    tokens_file.write_text(f"bot-two:{hash_token(new_token)}\n", encoding="utf-8")
    st = tokens_file.stat()
    os.utime(tokens_file, (st.st_atime + 2, st.st_mtime + 2))

    assert await verifier.verify_token(raw_token) is None
    rotated = await verifier.verify_token(new_token)
    assert rotated is not None
    assert rotated.client_id == "bot-two"


class _FakeInnerVerifier(TokenVerifier):
    def __init__(self, login: str | None) -> None:
        super().__init__()
        self._login = login

    async def verify_token(self, token: str) -> AccessToken | None:
        if token != "good":
            return None
        return AccessToken(
            token=token,
            client_id="42",
            scopes=["user"],
            subject="42",
            claims={"login": self._login} if self._login else {},
        )


@pytest.mark.asyncio
async def test_allowed_github_users_filter() -> None:
    allowed = _AllowedUsersVerifier(_FakeInnerVerifier("Alice"), frozenset({"alice"}))
    access = await allowed.verify_token("good")
    assert access is not None
    assert access.claims["login"] == "Alice"

    denied = _AllowedUsersVerifier(_FakeInnerVerifier("mallory"), frozenset({"alice"}))
    assert await denied.verify_token("good") is None


@pytest.mark.asyncio
async def test_registration_gate_closed_and_oauth_metadata(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
            "T3_DISPATCHER_STATE_DIR": str(tmp_path / "state"),
            "T3_DISPATCHER_PUBLIC_URL": "https://dispatcher.example.ts.net",
            "T3_DISPATCHER_GITHUB_CLIENT_ID": "test-client-id",
            "T3_DISPATCHER_GITHUB_CLIENT_SECRET": "test-client-secret",
            "T3_DISPATCHER_ALLOWED_GITHUB_USERS": "alice",
            "T3_DISPATCHER_ALLOW_REGISTER": "false",
        }
    )
    app = create_http_app(settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        health = await http.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "register_open": False}

        as_meta = await http.get("/.well-known/oauth-authorization-server")
        assert as_meta.status_code == 200
        as_data = as_meta.json()
        assert as_data["issuer"] == "https://dispatcher.example.ts.net/"
        assert as_data["registration_endpoint"].endswith("/register")

        prm = await http.get("/.well-known/oauth-protected-resource/mcp")
        assert prm.status_code == 200
        assert prm.json()["resource"] == "https://dispatcher.example.ts.net/mcp"

        unauth = await http.get("/mcp")
        assert unauth.status_code == 401
        assert "oauth-protected-resource/mcp" in unauth.headers.get("www-authenticate", "")

        reg_closed = await http.post(
            "/register",
            json={
                "client_name": "test-client",
                "redirect_uris": ["https://client.example/callback"],
            },
        )
        assert reg_closed.status_code == 403
        assert reg_closed.json()["error"] == "registration_closed"


@pytest.mark.asyncio
async def test_registration_gate_open_allows_dcr_and_persists(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_PUBLIC_URL": "https://dispatcher.example.ts.net",
            "T3_DISPATCHER_GITHUB_CLIENT_ID": "test-client-id",
            "T3_DISPATCHER_GITHUB_CLIENT_SECRET": "test-client-secret",
            "T3_DISPATCHER_ALLOWED_GITHUB_USERS": "alice",
            "T3_DISPATCHER_ALLOW_REGISTER": "true",
        }
    )
    app = create_http_app(settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        reg = await http.post(
            "/register",
            json={
                "client_name": "paired-client",
                "redirect_uris": ["https://client.example/callback"],
                "token_endpoint_auth_method": "none",
            },
        )
        assert reg.status_code == 201
        body = reg.json()
        assert body["client_id"]
        assert (state_dir / "jwt-signing.key").exists()
        assert (state_dir / "oauth-store").is_dir()


# FastMCP >= 4.2.11 stops reading bodies over 4 MiB on its own OAuth routes with a 413
# (GHSA-qj57-rjw3-rgx3). Older versions buffer the whole body in memory or on disk.
OAUTH_BODY_LIMIT_BYTES = 4 * 1024 * 1024
OAUTH_CHUNK_BYTES = 64 * 1024


@pytest.mark.asyncio
@pytest.mark.parametrize("declare_length", [True, False], ids=["content-length", "chunked"])
@pytest.mark.parametrize("path", ["/token", "/authorize", "/register", "/consent"])
async def test_unauthenticated_oauth_routes_reject_oversized_body(
    tmp_path: Path, path: str, declare_length: bool
) -> None:
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
            "T3_DISPATCHER_STATE_DIR": str(tmp_path / "state"),
            "T3_DISPATCHER_PUBLIC_URL": "https://dispatcher.example.ts.net",
            "T3_DISPATCHER_GITHUB_CLIENT_ID": "test-client-id",
            "T3_DISPATCHER_GITHUB_CLIENT_SECRET": "test-client-secret",
            "T3_DISPATCHER_ALLOWED_GITHUB_USERS": "alice",
            "T3_DISPATCHER_ALLOW_REGISTER": "true",
        }
    )
    if path == "/register":
        content_type = "application/json"
        prefix, suffix = b'{"client_name": "', b'"}'
    else:
        # A file part: form parsers cap plain fields, but spool files without a size limit.
        content_type = "multipart/form-data; boundary=b"
        prefix = (
            b'--b\r\nContent-Disposition: form-data; name="f"; filename="f"\r\n'
            b"Content-Type: application/octet-stream\r\n\r\n"
        )
        suffix = b"\r\n--b--\r\n"

    consumed = 0

    async def send(http: httpx.AsyncClient, filler: int) -> httpx.Response:
        nonlocal consumed
        consumed = 0
        payload = prefix + b"x" * filler + suffix

        async def stream() -> AsyncIterator[bytes]:
            nonlocal consumed
            for start in range(0, len(payload), OAUTH_CHUNK_BYTES):
                chunk = payload[start : start + OAUTH_CHUNK_BYTES]
                consumed += len(chunk)
                yield chunk

        headers = {"Content-Type": content_type}
        if declare_length:
            headers["Content-Length"] = str(len(payload))
        return await http.post(path, content=stream(), headers=headers)

    transport = httpx.ASGITransport(app=create_http_app(settings))
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        small = await send(http, 1024)
        assert small.status_code not in {404, 405, 413}

        oversized = await send(http, 2 * OAUTH_BODY_LIMIT_BYTES)
        assert (oversized.status_code, consumed <= OAUTH_BODY_LIMIT_BYTES + OAUTH_CHUNK_BYTES) == (
            413,
            True,
        ), f"status={oversized.status_code} consumed={consumed}"


@pytest.mark.asyncio
async def test_multiauth_accepts_static_bearer_alongside_github_oauth(tmp_path: Path) -> None:
    tokens_file = tmp_path / "tokens.sha256"
    raw_token = "tok_multiauth_bot_789"
    tokens_file.write_text(f"ops-bot:{hash_token(raw_token)}\n", encoding="utf-8")
    os.chmod(tokens_file, 0o600)

    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
            "T3_DISPATCHER_STATE_DIR": str(tmp_path / "state"),
            "T3_DISPATCHER_PUBLIC_URL": "https://dispatcher.example.ts.net",
            "T3_DISPATCHER_GITHUB_CLIENT_ID": "test-client-id",
            "T3_DISPATCHER_GITHUB_CLIENT_SECRET": "test-client-secret",
            "T3_DISPATCHER_ALLOWED_GITHUB_USERS": "alice",
            "T3_DISPATCHER_ALLOW_REGISTER": "false",
            "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens_file),
        }
    )
    app = create_http_app(settings)
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            as_meta = await http.get("/.well-known/oauth-authorization-server")
            assert as_meta.status_code == 200

            unauth = await http.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            )
            assert unauth.status_code == 401

            bad = await http.post(
                "/mcp",
                headers={"Authorization": "Bearer wrong-token"},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            )
            assert bad.status_code == 401

            good = await http.post(
                "/mcp",
                headers={
                    "Authorization": f"Bearer {raw_token}",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest", "version": "1.0"},
                    },
                },
            )
            assert good.status_code == 200



def test_settings_default_provider_validation(tmp_path: Path) -> None:
    base = {
        "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
        "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        "T3_DISPATCHER_ALLOWED_PROVIDERS": "Team",
        "T3_DISPATCHER_DENY_PROVIDERS": "codex",
    }
    with pytest.raises(ValueError, match="must be set together"):
        Settings.from_env({**base, "T3_DISPATCHER_DEFAULT_PROVIDER": "Team"})
    with pytest.raises(ValueError, match="must be set together"):
        Settings.from_env({**base, "T3_DISPATCHER_DEFAULT_MODEL": "opus"})
    with pytest.raises(ValueError, match="not in T3_DISPATCHER_ALLOWED_PROVIDERS"):
        Settings.from_env(
            {**base, "T3_DISPATCHER_DEFAULT_PROVIDER": "other", "T3_DISPATCHER_DEFAULT_MODEL": "m"}
        )
    with pytest.raises(ValueError, match="DENY_PROVIDERS"):
        Settings.from_env(
            {
                **base,
                "T3_DISPATCHER_ALLOWED_PROVIDERS": "",
                "T3_DISPATCHER_DEFAULT_PROVIDER": "codex_x",
                "T3_DISPATCHER_DEFAULT_MODEL": "m",
            }
        )
    ok = Settings.from_env(
        {**base, "T3_DISPATCHER_DEFAULT_PROVIDER": "Team", "T3_DISPATCHER_DEFAULT_MODEL": "opus"}
    )
    assert (ok.default_provider, ok.default_model) == ("Team", "opus")


@pytest.mark.asyncio
async def test_multiauth_source_ids_stable_across_public_url_and_preserves_metadata_and_gate(
    tmp_path: Path,
) -> None:
    from fastmcp.server.auth import MultiAuth

    import t3_dispatcher.auth as auth_mod

    assert auth_mod.GITHUB_OAUTH_SOURCE_ID == "github_oauth"
    assert auth_mod.STATIC_BEARER_SOURCE_ID == "static_bearer"

    tokens_file = tmp_path / "tokens.sha256"
    raw_token = "tok_multiauth_s1_ops_bot_999"
    tokens_file.write_text(f"ops-bot:{hash_token(raw_token)}\n", encoding="utf-8")
    os.chmod(tokens_file, 0o600)

    base_env = {
        "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
        "T3_DISPATCHER_GITHUB_CLIENT_ID": "test-client-id",
        "T3_DISPATCHER_GITHUB_CLIENT_SECRET": "test-client-secret",
        "T3_DISPATCHER_ALLOWED_GITHUB_USERS": "alice",
        "T3_DISPATCHER_ALLOW_REGISTER": "false",
        "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens_file),
    }

    settings_a = Settings.from_env(
        {
            **base_env,
            "T3_DISPATCHER_STATE_DIR": str(tmp_path / "state-a"),
            "T3_DISPATCHER_PUBLIC_URL": "https://a.example.ts.net",
        }
    )
    settings_b = Settings.from_env(
        {
            **base_env,
            "T3_DISPATCHER_STATE_DIR": str(tmp_path / "state-b"),
            "T3_DISPATCHER_PUBLIC_URL": "https://b.example.ts.net",
        }
    )

    auth_a = auth_mod.build_auth_provider(settings_a)
    auth_b = auth_mod.build_auth_provider(settings_b)
    assert isinstance(auth_a, MultiAuth)
    assert isinstance(auth_b, MultiAuth)

    bearer_tok_a = await auth_a.verify_token(raw_token)
    bearer_tok_b = await auth_b.verify_token(raw_token)
    assert bearer_tok_a is not None
    assert bearer_tok_b is not None
    assert bearer_tok_a.client_id == '["static_bearer","ops-bot",null,"ops-bot"]'
    assert bearer_tok_a.original_client_id == "ops-bot"
    assert bearer_tok_b.client_id == bearer_tok_a.client_id
    assert bearer_tok_b.original_client_id == "ops-bot"

    async def fake_oauth_verify(tok: str) -> AccessToken | None:
        if tok != "tok_oauth_s1_42":
            return None
        return AccessToken(
            token=tok,
            client_id="42",
            scopes=["user"],
            subject="42",
            claims={"sub": "42", "login": "alice"},
        )

    assert auth_a.server is not None
    assert auth_b.server is not None
    auth_a.server.verify_token = fake_oauth_verify
    auth_b.server.verify_token = fake_oauth_verify

    oauth_tok_a = await auth_a.verify_token("tok_oauth_s1_42")
    oauth_tok_b = await auth_b.verify_token("tok_oauth_s1_42")
    assert oauth_tok_a is not None
    assert oauth_tok_b is not None
    assert oauth_tok_a.client_id == '["github_oauth","42",null,"42"]'
    assert oauth_tok_a.original_client_id == "42"
    assert oauth_tok_b.client_id == oauth_tok_a.client_id

    app = create_http_app(settings_a)
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            as_meta = await http.get("/.well-known/oauth-authorization-server")
            assert as_meta.status_code == 200
            assert as_meta.json()["issuer"] == "https://a.example.ts.net/"

            prm = await http.get("/.well-known/oauth-protected-resource/mcp")
            assert prm.status_code == 200
            assert prm.json()["resource"] == "https://a.example.ts.net/mcp"

            reg_closed = await http.post(
                "/register",
                json={
                    "client_name": "test-client",
                    "redirect_uris": ["https://client.example/callback"],
                },
            )
            assert reg_closed.status_code == 403
            assert reg_closed.json()["error"] == "registration_closed"
