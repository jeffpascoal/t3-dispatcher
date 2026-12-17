from __future__ import annotations

import errno
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from dotenv import dotenv_values

from .policy import ClientPolicyRegistry, load_client_policies_file

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def _load_env_file(raw_path: str) -> dict[str, str | None]:
    if not raw_path or not raw_path.strip():
        raise ValueError("T3_DISPATCHER_ENV_FILE must not be empty")
    env_path = Path(raw_path).expanduser()
    try:
        fd = os.open(
            env_path,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
        )
    except FileNotFoundError:
        raise FileNotFoundError(
            f"T3_DISPATCHER_ENV_FILE does not exist: {env_path}"
        ) from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(
                f"T3_DISPATCHER_ENV_FILE must not be a symlink: {env_path}"
            ) from None
        raise

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(
                f"T3_DISPATCHER_ENV_FILE must be a regular file: {env_path}"
            )
        mode = stat.S_IMODE(st.st_mode)
        if mode & 0o077 != 0:
            raise PermissionError(
                f"T3_DISPATCHER_ENV_FILE {env_path} must be mode 0600 or stricter "
                f"(found {oct(mode)})"
            )
        handle = os.fdopen(fd, "r", encoding="utf-8")
        fd = -1
        with handle:
            return dict(dotenv_values(stream=handle))
    finally:
        if fd >= 0:
            os.close(fd)


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(raw: str | None, *, lower: bool = False) -> tuple[str, ...]:
    if not raw:
        return ()
    items = [item.strip() for item in raw.split(",") if item.strip()]
    if lower:
        items = [item.lower() for item in items]
    return tuple(dict.fromkeys(items))


def _expand_path(raw: str) -> Path:
    return Path(raw).expanduser().resolve()


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    public_url: str | None
    t3_home: Path
    t3_bin: Path | None
    state_dir: Path
    allowed_root: Path
    deny_patterns: tuple[str, ...]
    deny_providers: tuple[str, ...]
    allowed_providers: tuple[str, ...]
    default_provider: str | None
    default_model: str | None
    max_message_bytes: int
    cli_timeout_seconds: int
    github_client_id: str | None
    github_client_secret: str | None
    allowed_github_users: frozenset[str]
    allow_register: bool
    enable_cimd: bool
    allowed_redirect_uris: tuple[str, ...]
    bearer_tokens_file: Path | None
    insecure_no_auth: bool
    client_policies_file: Path | None = None
    client_policies: ClientPolicyRegistry | None = None

    @property
    def github_oauth_enabled(self) -> bool:
        return bool(self.github_client_id or self.github_client_secret)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        merged: dict[str, str] = {}
        source = os.environ if env is None else env
        env_file = source.get("T3_DISPATCHER_ENV_FILE")
        if env_file and env_file.strip():
            loaded = _load_env_file(env_file)
            for key, value in loaded.items():
                if value is not None:
                    merged[key] = value
        merged.update(source)

        def get(name: str, default: str | None = None) -> str | None:
            val = merged.get(name)
            if val is None or val == "":
                return default
            return val

        raw_allowed_root = get("T3_DISPATCHER_ALLOWED_ROOT")
        if not raw_allowed_root:
            raise ValueError("T3_DISPATCHER_ALLOWED_ROOT is required")
        allowed_root = _expand_path(raw_allowed_root)

        host = get("T3_DISPATCHER_HOST", "127.0.0.1") or "127.0.0.1"
        port = int(get("T3_DISPATCHER_PORT", "3780") or "3780")
        if not (1 <= port <= 65535):
            raise ValueError(f"Invalid T3_DISPATCHER_PORT: {port}")

        public_url = get("T3_DISPATCHER_PUBLIC_URL")
        if public_url:
            public_url = public_url.rstrip("/")

        t3_home = _expand_path(get("T3_DISPATCHER_T3_HOME", "~/.t3") or "~/.t3")
        raw_t3_bin = get("T3_DISPATCHER_T3_BIN")
        t3_bin = _expand_path(raw_t3_bin) if raw_t3_bin else None
        state_dir = _expand_path(
            get("T3_DISPATCHER_STATE_DIR", "~/.local/state/t3-dispatcher")
            or "~/.local/state/t3-dispatcher"
        )

        deny_patterns = _parse_csv(get("T3_DISPATCHER_DENY_PATTERNS"), lower=True)
        deny_providers = _parse_csv(get("T3_DISPATCHER_DENY_PROVIDERS"), lower=True)
        allowed_providers = _parse_csv(
            get("T3_DISPATCHER_ALLOWED_PROVIDERS"), lower=True
        )
        default_provider = get("T3_DISPATCHER_DEFAULT_PROVIDER")
        default_model = get("T3_DISPATCHER_DEFAULT_MODEL")
        default_provider = default_provider.strip() if default_provider else None
        default_model = default_model.strip() if default_model else None
        max_message_bytes = int(
            get("T3_DISPATCHER_MAX_MESSAGE_BYTES", "32768") or "32768"
        )
        cli_timeout_seconds = int(
            get("T3_DISPATCHER_CLI_TIMEOUT_SECONDS", "60") or "60"
        )
        if max_message_bytes < 64:
            raise ValueError("T3_DISPATCHER_MAX_MESSAGE_BYTES must be >= 64")
        if cli_timeout_seconds < 5:
            raise ValueError("T3_DISPATCHER_CLI_TIMEOUT_SECONDS must be >= 5")

        github_client_id = get("T3_DISPATCHER_GITHUB_CLIENT_ID")
        github_client_secret = get("T3_DISPATCHER_GITHUB_CLIENT_SECRET")
        allowed_github_users = frozenset(
            _parse_csv(get("T3_DISPATCHER_ALLOWED_GITHUB_USERS"), lower=True)
        )
        allow_register = _parse_bool(get("T3_DISPATCHER_ALLOW_REGISTER"), default=False)
        enable_cimd = _parse_bool(get("T3_DISPATCHER_ENABLE_CIMD"), default=True)
        allowed_redirect_uris = _parse_csv(get("T3_DISPATCHER_ALLOWED_REDIRECT_URIS"))

        raw_tokens_file = get("T3_DISPATCHER_BEARER_TOKENS_FILE")
        bearer_tokens_file = _expand_path(raw_tokens_file) if raw_tokens_file else None
        insecure_no_auth = _parse_bool(
            get("T3_DISPATCHER_INSECURE_NO_AUTH"), default=False
        )

        raw_client_policies_file = merged.get("T3_DISPATCHER_CLIENT_POLICIES_FILE")
        client_policies_file: Path | None = None
        client_policies: ClientPolicyRegistry | None = None
        if raw_client_policies_file is not None and raw_client_policies_file != "":
            if not raw_client_policies_file.strip():
                raise ValueError(
                    "T3_DISPATCHER_CLIENT_POLICIES_FILE must not be whitespace-only"
                )
            client_policies_file = Path(raw_client_policies_file).expanduser()
            client_policies = load_client_policies_file(raw_client_policies_file)

        settings = cls(
            host=host,
            port=port,
            public_url=public_url,
            t3_home=t3_home,
            t3_bin=t3_bin,
            state_dir=state_dir,
            allowed_root=allowed_root,
            deny_patterns=deny_patterns,
            deny_providers=deny_providers,
            allowed_providers=allowed_providers,
            default_provider=default_provider or None,
            default_model=default_model or None,
            max_message_bytes=max_message_bytes,
            cli_timeout_seconds=cli_timeout_seconds,
            github_client_id=github_client_id,
            github_client_secret=github_client_secret,
            allowed_github_users=allowed_github_users,
            allow_register=allow_register,
            enable_cimd=enable_cimd,
            allowed_redirect_uris=allowed_redirect_uris,
            bearer_tokens_file=bearer_tokens_file,
            insecure_no_auth=insecure_no_auth,
            client_policies_file=client_policies_file,
            client_policies=client_policies,
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if bool(self.default_provider) != bool(self.default_model):
            raise ValueError(
                "T3_DISPATCHER_DEFAULT_PROVIDER and T3_DISPATCHER_DEFAULT_MODEL "
                "must be set together"
            )
        if self.default_provider:
            lowered = self.default_provider.lower()
            if any(d and d in lowered for d in self.deny_providers):
                raise ValueError(
                    "T3_DISPATCHER_DEFAULT_PROVIDER matches T3_DISPATCHER_DENY_PROVIDERS"
                )
            if self.allowed_providers and lowered not in self.allowed_providers:
                raise ValueError(
                    "T3_DISPATCHER_DEFAULT_PROVIDER is not in T3_DISPATCHER_ALLOWED_PROVIDERS"
                )

        if self.github_oauth_enabled:
            if not (self.github_client_id and self.github_client_secret):
                raise ValueError(
                    "Both T3_DISPATCHER_GITHUB_CLIENT_ID and "
                    "T3_DISPATCHER_GITHUB_CLIENT_SECRET must be set"
                )
            if not self.public_url:
                raise ValueError(
                    "T3_DISPATCHER_PUBLIC_URL is required when GitHub OAuth is enabled"
                )
            if not self.allowed_github_users:
                raise ValueError(
                    "T3_DISPATCHER_ALLOWED_GITHUB_USERS is required when GitHub OAuth is enabled"
                )

        has_auth = self.github_oauth_enabled or self.bearer_tokens_file is not None
        if not has_auth:
            if not self.insecure_no_auth:
                raise ValueError(
                    "No authentication configured. Enable GitHub OAuth, set "
                    "T3_DISPATCHER_BEARER_TOKENS_FILE, or set "
                    "T3_DISPATCHER_INSECURE_NO_AUTH=true on loopback only."
                )
            if self.host not in LOOPBACK_HOSTS:
                raise ValueError(
                    "T3_DISPATCHER_INSECURE_NO_AUTH=true is only allowed on loopback hosts"
                )

        if self.client_policies_file is not None and self.client_policies is None:
            raise ValueError(
                "client_policies must be loaded when client_policies_file is set"
            )
        if self.insecure_no_auth and (
            self.client_policies_file is not None or self.client_policies is not None
        ):
            raise ValueError(
                "T3_DISPATCHER_CLIENT_POLICIES_FILE cannot be combined with "
                "T3_DISPATCHER_INSECURE_NO_AUTH=true"
            )
