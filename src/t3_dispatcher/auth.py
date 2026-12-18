from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import stat
from pathlib import Path
from typing import Any

from fastmcp.server.auth import AccessToken, AuthProvider, MultiAuth, TokenVerifier
from fastmcp.server.auth.providers.github import GitHubProvider
from key_value.aio.stores.filetree import FileTreeStore
from mcp.server.auth.provider import RegistrationError
from mcp.shared.auth import OAuthClientInformationFull
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .config import Settings

logger = logging.getLogger("t3_dispatcher.auth")

GITHUB_OAUTH_SOURCE_ID = "github_oauth"
STATIC_BEARER_SOURCE_ID = "static_bearer"


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def ensure_jwt_signing_key(state_dir: Path) -> str:
    state_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(state_dir, 0o700)
    except OSError:
        pass

    key_path = state_dir / "jwt-signing.key"
    if key_path.exists():
        mode = stat.S_IMODE(key_path.stat().st_mode)
        if mode & 0o077:
            raise PermissionError(
                f"{key_path} must not be readable by group/other (mode {oct(mode)})"
            )
        value = key_path.read_text(encoding="utf-8").strip()
        if value:
            return value

    generated = secrets.token_urlsafe(48)
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, (generated + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    return generated


class StaticBearerTokenVerifier(TokenVerifier):
    """Validates static bearer tokens stored as `<client_id>:<sha256_hex>` lines."""

    def __init__(self, tokens_file: Path) -> None:
        super().__init__()
        self._tokens_file = tokens_file
        self._cached_mtime: float | None = None
        self._entries: list[tuple[str, str]] = []
        self._reload_if_needed()

    def _reload_if_needed(self) -> None:
        if not self._tokens_file.exists():
            raise FileNotFoundError(
                f"Bearer tokens file does not exist: {self._tokens_file}"
            )
        st = self._tokens_file.stat()
        mode = stat.S_IMODE(st.st_mode)
        if mode & 0o077:
            raise PermissionError(
                f"Bearer tokens file {self._tokens_file} must be mode 0600 or stricter "
                f"(found {oct(mode)})"
            )
        if self._cached_mtime == st.st_mtime:
            return

        entries: list[tuple[str, str]] = []
        for lineno, raw_line in enumerate(
            self._tokens_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                raise ValueError(
                    f"Invalid token entry at {self._tokens_file}:{lineno} "
                    "(expected `<client_id>:<sha256_hex>`)"
                )
            client_id, digest = line.split(":", 1)
            client_id = client_id.strip()
            digest = digest.strip().lower()
            if not client_id or len(digest) != 64:
                raise ValueError(
                    f"Invalid token entry at {self._tokens_file}:{lineno}"
                )
            try:
                bytes.fromhex(digest)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid hex digest at {self._tokens_file}:{lineno}"
                ) from exc
            entries.append((client_id, digest))

        self._entries = entries
        self._cached_mtime = st.st_mtime

    async def verify_token(self, token: str) -> AccessToken | None:
        if not token:
            return None
        try:
            self._reload_if_needed()
        except Exception as exc:
            logger.error("Failed loading static bearer tokens: %s", exc)
            return None

        candidate_hash = hash_token(token)
        matched_client: str | None = None
        for client_id, stored_hash in self._entries:
            if hmac.compare_digest(candidate_hash, stored_hash):
                matched_client = client_id

        if matched_client is None:
            return None

        return AccessToken(
            token=token,
            client_id=matched_client,
            scopes=["user"],
            subject=matched_client,
            claims={
                "sub": matched_client,
                "auth_method": "bearer",
            },
        )


class _AllowedUsersVerifier(TokenVerifier):
    """Wraps GitHubTokenVerifier and rejects GitHub users outside the allowlist."""

    def __init__(
        self, inner: TokenVerifier, allowed_users: frozenset[str]
    ) -> None:
        super().__init__(
            base_url=inner.base_url,
            required_scopes=inner.required_scopes,
        )
        self._inner = inner
        self._allowed_users = allowed_users

    async def verify_token(self, token: str) -> AccessToken | None:
        access = await self._inner.verify_token(token)
        if access is None:
            return None
        login = str(access.claims.get("login") or "").strip().lower()
        if not login or login not in self._allowed_users:
            logger.warning("Rejected GitHub OAuth user outside allowlist: %s", login or "<unknown>")
            return None
        return access


class GatedGitHubProvider(GitHubProvider):
    """GitHub OAuth provider with a user allowlist and a registration gate."""

    def __init__(
        self,
        *,
        allowed_users: frozenset[str],
        allow_register: bool,
        **kwargs: Any,
    ) -> None:
        if not allowed_users:
            raise ValueError("allowed_users must not be empty")
        self._allowed_users = frozenset(u.strip().lower() for u in allowed_users if u.strip())
        self._allow_register = allow_register
        super().__init__(**kwargs)
        self._token_validator = _AllowedUsersVerifier(
            self._token_validator, self._allowed_users
        )

    @property
    def allow_register(self) -> bool:
        return self._allow_register

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        if not self._allow_register:
            raise RegistrationError(
                "invalid_client_metadata",
                "Dynamic client registration is closed.",
            )
        await super().register_client(client_info)

    async def load_access_token(self, token: str) -> AccessToken | None:
        access = await super().load_access_token(token)
        if access is None:
            return None
        login = str(access.claims.get("login") or "").strip().lower()
        if not login or login not in self._allowed_users:
            logger.warning("Denied access token for unauthorized GitHub user")
            return None
        return access


class RegistrationGateMiddleware:
    """Rejects POST /register at the HTTP layer when registration is closed."""

    def __init__(self, app: ASGIApp, *, allow_register: bool) -> None:
        self.app = app
        self.allow_register = allow_register

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and not self.allow_register:
            path = scope.get("path", "").rstrip("/")
            method = scope.get("method", "").upper()
            if path == "/register" and method == "POST":
                response = JSONResponse(
                    {
                        "error": "registration_closed",
                        "error_description": (
                            "Dynamic client registration is closed. "
                            "Set T3_DISPATCHER_ALLOW_REGISTER=true while pairing a new client."
                        ),
                    },
                    status_code=403,
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def build_auth_provider(settings: Settings) -> AuthProvider | TokenVerifier | None:
    github_provider: GatedGitHubProvider | None = None
    bearer_verifier: StaticBearerTokenVerifier | None = None

    if settings.github_oauth_enabled:
        assert settings.github_client_id is not None
        assert settings.github_client_secret is not None
        assert settings.public_url is not None

        oauth_store_dir = settings.state_dir / "oauth-store"
        oauth_store_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(oauth_store_dir, 0o700)
        except OSError:
            pass

        jwt_key = ensure_jwt_signing_key(settings.state_dir)
        github_provider = GatedGitHubProvider(
            client_id=settings.github_client_id,
            client_secret=settings.github_client_secret,
            base_url=settings.public_url,
            allowed_users=settings.allowed_github_users,
            allow_register=settings.allow_register,
            allowed_client_redirect_uris=(
                list(settings.allowed_redirect_uris)
                if settings.allowed_redirect_uris
                else None
            ),
            client_storage=FileTreeStore(data_directory=oauth_store_dir),
            jwt_signing_key=jwt_key,
            enable_cimd=settings.enable_cimd,
            require_authorization_consent=True,
        )

    if settings.bearer_tokens_file is not None:
        bearer_verifier = StaticBearerTokenVerifier(settings.bearer_tokens_file)

    if github_provider is not None and bearer_verifier is not None:
        return MultiAuth(
            server=github_provider,
            server_source_id=GITHUB_OAUTH_SOURCE_ID,
            verifiers={STATIC_BEARER_SOURCE_ID: bearer_verifier},
            base_url=settings.public_url,
        )
    if github_provider is not None:
        return github_provider
    if bearer_verifier is not None:
        return bearer_verifier
    return None
