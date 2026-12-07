from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("t3_dispatcher.audit")


def message_digest(message: str | None) -> tuple[str | None, int | None]:
    if message is None:
        return None, None
    raw = message.encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), len(raw)


class AuditLogger:
    """Append-only JSONL audit logger that never records secrets or raw message bodies."""

    def __init__(self, state_dir: Path) -> None:
        self._state_dir = state_dir
        self._audit_path = state_dir / "audit.jsonl"
        self._ensure_dir()

    def _ensure_dir(self) -> None:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._state_dir, 0o700)
        except OSError:
            pass

    @property
    def path(self) -> Path:
        return self._audit_path

    def record(
        self,
        *,
        tool: str,
        actor: str,
        auth_method: str,
        decision: str,
        duration_ms: int,
        project_id: str | None = None,
        thread_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        reason: str | None = None,
        message: str | None = None,
    ) -> dict[str, Any]:
        digest, size = message_digest(message)
        entry: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "tool": tool,
            "actor": actor,
            "auth_method": auth_method,
            "decision": decision,
            "duration_ms": duration_ms,
        }
        if project_id is not None:
            entry["project_id"] = project_id
        if thread_id is not None:
            entry["thread_id"] = thread_id
        if provider is not None:
            entry["provider"] = provider
        if model is not None:
            entry["model"] = model
        if reason is not None:
            entry["reason"] = reason
        if digest is not None:
            entry["message_sha256"] = digest
            entry["message_bytes"] = size

        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        self._ensure_dir()
        fd = os.open(
            self._audit_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        try:
            os.write(fd, (line + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        logger.info(line)
        return entry
