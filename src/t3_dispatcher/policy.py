from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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
