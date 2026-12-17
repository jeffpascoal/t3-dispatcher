from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
import errno
import json
import os
from pathlib import Path
import stat
from types import MappingProxyType
from typing import Any

CLIENT_POLICIES_SCHEMA_VERSION = 1
MAX_CLIENT_POLICIES_BYTES = 65_536
MAX_CLIENT_ID_LEN = 128
MAX_PROJECT_ID_LEN = 256
_FORBIDDEN_PROJECT_ID_CHARS = frozenset({"*", "?", "/", "\\"})


class PolicyError(PermissionError):
    """Raised when an operation violates workspace or provider boundaries."""


@dataclass(frozen=True)
class ScopePolicy:
    allowed_root: Path
    deny_patterns: tuple[str, ...] = ()
    deny_providers: tuple[str, ...] = ()
    allowed_providers: tuple[str, ...] = ()
    default_provider: str | None = None
    default_model: str | None = None
    max_message_bytes: int = 32768

    def _matches_deny(self, text: str) -> str | None:
        lowered = text.lower()
        for pattern in self.deny_patterns:
            if pattern and pattern in lowered:
                return pattern
        return None

    def is_project_allowed(self, workspace_root: str | Path, title: str = "") -> bool:
        try:
            self.assert_project_allowed(workspace_root, title=title)
            return True
        except PolicyError:
            return False

    def assert_project_allowed(
        self, workspace_root: str | Path, title: str = ""
    ) -> Path:
        raw = str(workspace_root).strip()
        if not raw:
            raise PolicyError("Project workspace root is empty")
        resolved = Path(raw).expanduser().resolve()
        root = self.allowed_root.resolve()
        if not resolved.is_relative_to(root):
            raise PolicyError("Workspace path is outside T3_DISPATCHER_ALLOWED_ROOT")
        if self._matches_deny(str(resolved)) is not None:
            raise PolicyError("Workspace path matches a denied pattern")
        if title and self._matches_deny(title) is not None:
            raise PolicyError("Project title matches a denied pattern")
        return resolved

    def resolve_new_project_path(self, raw_path: str, title: str = "") -> Path:
        cleaned = raw_path.strip()
        if not cleaned:
            raise PolicyError("Project path is required")
        candidate = Path(cleaned).expanduser()
        root = self.allowed_root.resolve()
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve()
        if resolved == root:
            raise PolicyError(
                "New project path must be a subdirectory inside T3_DISPATCHER_ALLOWED_ROOT"
            )
        return self.assert_project_allowed(resolved, title=title)

    def _check_provider(self, provider: str) -> None:
        lowered = provider.strip().lower()
        for denied in self.deny_providers:
            if denied and denied in lowered:
                raise PolicyError(f"Provider '{provider}' is not allowed")
        if self.allowed_providers and lowered not in self.allowed_providers:
            raise PolicyError(f"Provider '{provider}' is not in the allowed list")

    def resolve_provider(
        self,
        provider: str | None,
        model: str | None,
        options: list[str] | None = None,
    ) -> tuple[str | None, str | None]:
        """Return the (provider, model) pair a new thread must run with.

        Fail-closed: when an allowlist is configured, the T3 project/global
        default is never trusted. The configured default pair applies only
        when the caller sends neither provider, model nor options; any
        partial pair is denied.
        """
        provider = provider.strip() if provider else None
        model = model.strip() if model else None
        if options and not (provider and model):
            # Options are model-specific: never apply them to a default the caller did not pick.
            raise PolicyError("`options` requires explicit `provider` and `model`")
        if not provider:
            if model:
                raise PolicyError("`model` requires `provider`")
            if self.default_provider:
                return self.default_provider, self.default_model
            if self.allowed_providers:
                raise PolicyError(
                    "provider is required when T3_DISPATCHER_ALLOWED_PROVIDERS is set"
                )
            return None, None
        self._check_provider(provider)
        if not model:
            raise PolicyError(f"`provider` '{provider}' requires `model`")
        if self.default_provider and provider.lower() == self.default_provider.lower():
            # T3 resolves provider instances by exact id: use the canonical spelling.
            return self.default_provider, model
        return provider, model

    def validate_thread_provider(self, provider: str | None) -> None:
        """Check the provider an existing thread runs on before writing to it."""
        if not provider or not provider.strip():
            if self.allowed_providers:
                raise PolicyError(
                    "Thread provider is unknown; refusing under T3_DISPATCHER_ALLOWED_PROVIDERS"
                )
            return
        self._check_provider(provider)

    def validate_message(self, message: str) -> bytes:
        if not message or not message.strip():
            raise PolicyError("Message must not be empty")
        encoded = message.encode("utf-8")
        if len(encoded) > self.max_message_bytes:
            raise PolicyError(
                f"Message exceeds maximum size of {self.max_message_bytes} bytes"
            )
        return encoded


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in value)


def _validate_client_id(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Client policy client_id must be a non-empty string")
    if len(value) > MAX_CLIENT_ID_LEN:
        raise ValueError(
            f"Client policy client_id exceeds maximum length of {MAX_CLIENT_ID_LEN}"
        )
    if _has_control_chars(value):
        raise ValueError("Client policy client_id must not contain control characters")
    if any(ch.isspace() for ch in value):
        raise ValueError("Client policy client_id must not contain whitespace")
    if ":" in value:
        raise ValueError("Client policy client_id must not contain ':'")
    if value.startswith("#"):
        raise ValueError("Client policy client_id must not start with '#'")
    return value


def _validate_allowed_project_id(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("allowed_project_ids entries must be non-empty strings")
    if len(value) > MAX_PROJECT_ID_LEN:
        raise ValueError(
            f"allowed_project_ids entry exceeds maximum length of {MAX_PROJECT_ID_LEN}"
        )
    if _has_control_chars(value):
        raise ValueError("allowed_project_ids entry must not contain control characters")
    if any(ch.isspace() for ch in value):
        raise ValueError("allowed_project_ids entry must not contain whitespace")
    if value.startswith("-"):
        raise ValueError("allowed_project_ids entry must not start with '-'")
    if any(ch in _FORBIDDEN_PROJECT_ID_CHARS for ch in value):
        raise ValueError(
            "allowed_project_ids entry must not contain wildcards or path separators"
        )
    return value


@dataclass(frozen=True)
class ClientPolicy:
    allowed_project_ids: frozenset[str]
    allow_create_project: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.allow_create_project, bool):
            raise ValueError("allow_create_project must be a boolean")
        if not isinstance(self.allowed_project_ids, frozenset):
            raise ValueError("allowed_project_ids must be a frozenset of strings")
        for project_id in self.allowed_project_ids:
            _validate_allowed_project_id(project_id)

    def is_project_allowed(self, project_id: str) -> bool:
        return isinstance(project_id, str) and project_id in self.allowed_project_ids

    def assert_project_allowed(self, project_id: str) -> None:
        if not self.is_project_allowed(project_id):
            raise PolicyError("Client is not authorized for this project")

    def assert_create_project_allowed(self) -> None:
        if not self.allow_create_project:
            raise PolicyError("Client is not authorized to create projects")


@dataclass(frozen=True)
class ClientPolicyRegistry:
    clients: Mapping[str, ClientPolicy]

    def __post_init__(self) -> None:
        if not isinstance(self.clients, Mapping):
            raise ValueError("clients must be a mapping")
        copied: dict[str, ClientPolicy] = {}
        for client_id, client_policy in self.clients.items():
            validated_id = _validate_client_id(client_id)
            if not isinstance(client_policy, ClientPolicy):
                raise ValueError(
                    f"Client policy for '{validated_id}' must be a ClientPolicy"
                )
            copied[validated_id] = client_policy
        object.__setattr__(self, "clients", MappingProxyType(copied))

    def resolve_for_identity(
        self,
        *,
        auth_method: str,
        client_id: str | None,
    ) -> ClientPolicy | None:
        if auth_method == "github_oauth":
            return None
        if auth_method == "bearer":
            if not isinstance(client_id, str) or not client_id:
                raise PolicyError("Bearer client is not authorized by client policy")
            client_policy = self.clients.get(client_id)
            if client_policy is None:
                raise PolicyError("Bearer client is not authorized by client policy")
            return client_policy
        raise PolicyError("Authentication method is not authorized under client policies")


def _o_path_flag() -> int:
    flag: object = getattr(os, "O_PATH", 0)
    return flag if isinstance(flag, int) and not isinstance(flag, bool) else 0


def _open_parent_dir_nofollow(parent: Path) -> int:
    """Open immediate parent directory without following symlinks on Linux and gVisor.

    Mirrors jstack.core.safefs._open_dir_nofollow: probes with
    O_PATH|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC first (avoiding gVisor's O_RDONLY+O_DIRECTORY
    symlink bug), opens with O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC, validates S_ISDIR
    and (st_dev, st_ino) identity against TOCTOU swap, and closes safely under EIO.
    """
    o_path = _o_path_flag()
    if not o_path:
        raise RuntimeError("O_PATH is unavailable on this platform")

    probe_fd: int | None = None
    dir_fd: int | None = None
    try:
        try:
            probe_fd = os.open(
                parent,
                o_path | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            )
        except FileNotFoundError:
            raise FileNotFoundError(
                f"T3_DISPATCHER_CLIENT_POLICIES_FILE parent directory does not exist: {parent}"
            ) from None
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise PermissionError(
                    f"T3_DISPATCHER_CLIENT_POLICIES_FILE parent directory must not be a symlink or non-directory: {parent}"
                ) from None
            raise

        probe_st = os.fstat(probe_fd)
        if not stat.S_ISDIR(probe_st.st_mode):
            raise PermissionError(
                f"T3_DISPATCHER_CLIENT_POLICIES_FILE parent must be a directory: {parent}"
            )

        try:
            dir_fd = os.open(
                parent,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            )
        except FileNotFoundError:
            raise FileNotFoundError(
                f"T3_DISPATCHER_CLIENT_POLICIES_FILE parent directory does not exist: {parent}"
            ) from None
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise PermissionError(
                    f"T3_DISPATCHER_CLIENT_POLICIES_FILE parent directory must not be a symlink or non-directory: {parent}"
                ) from None
            raise

        dir_st = os.fstat(dir_fd)
        if not stat.S_ISDIR(dir_st.st_mode):
            raise PermissionError(
                f"T3_DISPATCHER_CLIENT_POLICIES_FILE parent must be a directory: {parent}"
            )
        if (dir_st.st_dev, dir_st.st_ino) != (probe_st.st_dev, probe_st.st_ino):
            raise PermissionError(
                f"T3_DISPATCHER_CLIENT_POLICIES_FILE parent directory changed during open: {parent}"
            )

        to_close = probe_fd
        probe_fd = None
        os.close(to_close)

        result = dir_fd
        dir_fd = None
        return result
    except BaseException:
        if dir_fd is not None:
            with suppress(OSError):
                os.close(dir_fd)
        raise
    finally:
        if probe_fd is not None:
            with suppress(OSError):
                os.close(probe_fd)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key in client policies: {key!r}")
        obj[key] = value
    return obj


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Invalid JSON constant in client policies: {constant}")


def _parse_client_policies_payload(data: Any) -> ClientPolicyRegistry:
    if not isinstance(data, dict):
        raise ValueError("Client policies root must be a JSON object")
    expected_top_keys = {"version", "clients"}
    actual_top_keys = set(data.keys())
    unknown_top = actual_top_keys - expected_top_keys
    if unknown_top:
        raise ValueError(
            f"Unknown top-level keys in client policies: {sorted(unknown_top)}"
        )
    missing_top = expected_top_keys - actual_top_keys
    if missing_top:
        raise ValueError(
            f"Missing required top-level keys in client policies: {sorted(missing_top)}"
        )

    version = data["version"]
    if type(version) is not int or version != CLIENT_POLICIES_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported client policies version: {version!r} "
            f"(expected integer {CLIENT_POLICIES_SCHEMA_VERSION})"
        )

    raw_clients = data["clients"]
    if not isinstance(raw_clients, dict):
        raise ValueError("Client policies 'clients' must be a JSON object")

    parsed_clients: dict[str, ClientPolicy] = {}
    allowed_entry_keys = {"allowed_project_ids", "allow_create_project"}
    for raw_client_id, raw_entry in raw_clients.items():
        client_id = _validate_client_id(raw_client_id)
        if not isinstance(raw_entry, dict):
            raise ValueError(
                f"Client policy entry for '{client_id}' must be a JSON object"
            )
        entry_keys = set(raw_entry.keys())
        unknown_entry = entry_keys - allowed_entry_keys
        if unknown_entry:
            raise ValueError(
                f"Unknown keys in client policy for '{client_id}': {sorted(unknown_entry)}"
            )
        if "allowed_project_ids" not in raw_entry:
            raise ValueError(
                f"Missing required 'allowed_project_ids' for client '{client_id}'"
            )

        raw_projects = raw_entry["allowed_project_ids"]
        if not isinstance(raw_projects, list):
            raise ValueError(
                f"'allowed_project_ids' for client '{client_id}' must be a list"
            )
        seen_projects: set[str] = set()
        for raw_proj in raw_projects:
            proj_id = _validate_allowed_project_id(raw_proj)
            if proj_id in seen_projects:
                raise ValueError(
                    f"Duplicate project id '{proj_id}' in client policy for '{client_id}'"
                )
            seen_projects.add(proj_id)

        if "allow_create_project" in raw_entry:
            allow_create_project = raw_entry["allow_create_project"]
            if not isinstance(allow_create_project, bool):
                raise ValueError(
                    f"'allow_create_project' for client '{client_id}' must be a boolean"
                )
        else:
            allow_create_project = False

        parsed_clients[client_id] = ClientPolicy(
            allowed_project_ids=frozenset(seen_projects),
            allow_create_project=allow_create_project,
        )

    return ClientPolicyRegistry(clients=parsed_clients)


def load_client_policies_file(raw_path: str | Path) -> ClientPolicyRegistry:
    if isinstance(raw_path, str):
        if not raw_path or not raw_path.strip():
            raise ValueError("T3_DISPATCHER_CLIENT_POLICIES_FILE must not be empty")
        policy_path = Path(raw_path).expanduser()
    elif isinstance(raw_path, Path):
        raw_str = str(raw_path)
        if not raw_str or not raw_str.strip():
            raise ValueError("T3_DISPATCHER_CLIENT_POLICIES_FILE must not be empty")
        policy_path = raw_path.expanduser()
    else:
        raise TypeError("T3_DISPATCHER_CLIENT_POLICIES_FILE must be a str or Path")

    name = policy_path.name
    if not name or name in {".", ".."}:
        raise PermissionError(
            f"T3_DISPATCHER_CLIENT_POLICIES_FILE must point to a regular file: {policy_path}"
        )

    parent = policy_path.parent
    dir_fd = _open_parent_dir_nofollow(parent)
    fd = -1
    try:
        try:
            fd = os.open(
                name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                dir_fd=dir_fd,
            )
        except FileNotFoundError:
            raise FileNotFoundError(
                f"T3_DISPATCHER_CLIENT_POLICIES_FILE does not exist: {policy_path}"
            ) from None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise PermissionError(
                    f"T3_DISPATCHER_CLIENT_POLICIES_FILE must not be a symlink: {policy_path}"
                ) from None
            if exc.errno == errno.EISDIR:
                raise PermissionError(
                    f"T3_DISPATCHER_CLIENT_POLICIES_FILE must be a regular file: {policy_path}"
                ) from None
            raise
    finally:
        with suppress(OSError):
            os.close(dir_fd)

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(
                f"T3_DISPATCHER_CLIENT_POLICIES_FILE must be a regular file: {policy_path}"
            )
        if st.st_nlink != 1:
            raise PermissionError(
                f"T3_DISPATCHER_CLIENT_POLICIES_FILE must not be a hard link: {policy_path}"
            )
        if st.st_uid != os.geteuid():
            raise PermissionError(
                f"T3_DISPATCHER_CLIENT_POLICIES_FILE must be owned by current user: {policy_path}"
            )
        mode = stat.S_IMODE(st.st_mode)
        if mode not in (0o600, 0o400):
            raise PermissionError(
                f"T3_DISPATCHER_CLIENT_POLICIES_FILE {policy_path} must be mode 0600 or 0400 "
                f"(found {oct(mode)})"
            )
        if st.st_size > MAX_CLIENT_POLICIES_BYTES:
            raise ValueError(
                f"T3_DISPATCHER_CLIENT_POLICIES_FILE exceeds maximum size of "
                f"{MAX_CLIENT_POLICIES_BYTES} bytes"
            )
        handle = os.fdopen(fd, "rb")
        fd = -1
        with handle:
            raw_bytes = handle.read(MAX_CLIENT_POLICIES_BYTES + 1)
    finally:
        if fd >= 0:
            with suppress(OSError):
                os.close(fd)

    if len(raw_bytes) > MAX_CLIENT_POLICIES_BYTES:
        raise ValueError(
            f"T3_DISPATCHER_CLIENT_POLICIES_FILE exceeds maximum size of "
            f"{MAX_CLIENT_POLICIES_BYTES} bytes"
        )

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "T3_DISPATCHER_CLIENT_POLICIES_FILE must be valid UTF-8"
        ) from exc

    try:
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except ValueError as exc:
        raise ValueError(
            f"Invalid JSON in T3_DISPATCHER_CLIENT_POLICIES_FILE: {exc}"
        ) from exc

    return _parse_client_policies_payload(data)
