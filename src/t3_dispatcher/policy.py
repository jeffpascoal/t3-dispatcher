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

    def validate_provider(self, provider: str | None) -> None:
        if not provider:
            return
        lowered = provider.strip().lower()
        if not lowered:
            return
        for denied in self.deny_providers:
            if denied and denied in lowered:
                raise PolicyError(f"Provider '{provider}' is not allowed")
        if self.allowed_providers and lowered not in self.allowed_providers:
            raise PolicyError(f"Provider '{provider}' is not in the allowed list")

    def validate_message(self, message: str) -> bytes:
        if not message or not message.strip():
            raise PolicyError("Message must not be empty")
        encoded = message.encode("utf-8")
        if len(encoded) > self.max_message_bytes:
            raise PolicyError(
                f"Message exceeds maximum size of {self.max_message_bytes} bytes"
            )
        return encoded
