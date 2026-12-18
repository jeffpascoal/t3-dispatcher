"""Append-only JSONL audit logging with fail-closed file safety and secret redaction.

Concurrency & durability contract:
- Cooperative serialization: writes acquire an exclusive advisory lock
  (``fcntl.flock(..., LOCK_EX)``) on the opened file descriptor before appending
  and release it in ``finally``. This serializes cooperating threads and
  processes using ``AuditLogger`` on a local filesystem; it is advisory (does
  not block non-cooperating external writers) and relies on local ``flock``
  semantics.
- Partial writes & interruption: ``record()`` loops over ``os.write()`` via
  ``memoryview`` until the full JSONL line and trailing newline are written,
  raising ``OSError`` on zero/short failures. Writes are not fsynced or
  transactional, so an abrupt crash (``SIGKILL``), ``ENOSPC``, or mid-write I/O
  failure can leave a truncated trailing line. Mutating handlers must run
  ``ensure_ready()`` beforehand and surface ``AuditPostExecutionError`` if
  recording fails after a mutation has already executed.
- Record size limit: ``AuditLogger`` enforces no hard per-record byte cap on
  serialized JSONL lines or ``reason`` strings (raw message bodies are never
  stored—only their SHA-256 digest and byte length; message size limits are
  enforced upstream by ``ScopePolicy.max_message_bytes``). Records larger than
  single-write atomic buffers rely on the ``flock`` critical section and write
  loop to avoid interleaving.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import logging
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("t3_dispatcher.audit")

# Possessive quantifiers prevent backtracking on adversarial/long error strings.
_URL_CREDENTIALS_RE = re.compile(r"(://)[^\s/@]++@")
_COOKIE_HEADER_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])((?:set-)?cookie[ \t]*+[:=][ \t]*+)[^\r\n]++"
)
_AUTHORIZATION_RE = re.compile(
    r"(?i)\b(authorization[ \t]*+:[ \t]*+)(?:[a-z][a-z0-9_-]*+[ \t]++)?[^\s,;\"']++"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer(?![ \t]*+[:=])[ \t]++)[^\s,;\"']++")
_BEARER_KV_VAL_RE = re.compile(
    r"(?i)\b(bearer[ \t]*+[:=][ \t]*+)"
    r"(?:\"[^\"\r\n]*+\"?|'[^'\r\n]*+'?|[^\s,;&]++)"
)
_JWT_RUN_RE = re.compile(r"[A-Za-z0-9_.-]+")
_KNOWN_TOKEN_RES = (
    re.compile(r"github_pat_[A-Za-z0-9_]++"),
    re.compile(r"gh[pousr]_[A-Za-z0-9_]++"),
    re.compile(r"\bsk-(?:ant|proj|live|test|svcacct)-[^\s\"'`]++"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}+"),
    re.compile(r"AIza[A-Za-z0-9_-]{16,}+"),
    re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
)
_KEY_VALUE_RE = re.compile(
    r"(?i)\b(client_secret|api[_-]?key|token|secret|password)"
    r"([ \t]*+[:=][ \t]*+)"
    r"(?:\"[^\"\r\n]*+\"?|'[^'\r\n]*+'?|[^\s,;&]++)"
)
_MAX_AUTH_SOURCE_LEN = 64
_MAX_CLIENT_ID_LEN = 128
_MAX_AUDIT_ID_LEN = 256
_AUTH_SOURCE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", re.ASCII)
_BEARER_KV_RE = re.compile(r"(?i)\bbearer[ \t]*+[:=]")


def _redact_jwt_in_run(match: re.Match[str]) -> str:
    run = match.group(0)
    if "eyJ" not in run or run.count(".") < 2:
        return run
    segs = run.split(".")
    n = len(segs)
    out: list[str] = []
    changed = False
    i = 0
    while i < n:
        if i + 2 < n and len(segs[i + 1]) >= 4:
            seg = segs[i]
            pos = seg.find("eyJ")
            if pos != -1 and len(seg) - pos >= 7:
                out.append(seg[:pos] + "[REDACTED_TOKEN]")
                changed = True
                i += 3
                continue
        out.append(segs[i])
        i += 1
    return ".".join(out) if changed else run


def _redact_jwt(text: str) -> str:
    if "eyJ" not in text or text.count(".") < 2:
        return text
    return _JWT_RUN_RE.sub(_redact_jwt_in_run, text)


def _contains_jwt(text: str) -> bool:
    if "eyJ" not in text or text.count(".") < 2:
        return False
    for match in _JWT_RUN_RE.finditer(text):
        run = match.group(0)
        if "eyJ" not in run or run.count(".") < 2:
            continue
        segs = run.split(".")
        for i in range(len(segs) - 2):
            if len(segs[i + 1]) >= 4:
                seg = segs[i]
                pos = seg.find("eyJ")
                if pos != -1 and len(seg) - pos >= 7:
                    return True
    return False


def message_digest(message: str | None) -> tuple[str | None, int | None]:
    if message is None:
        return None, None
    raw = message.encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), len(raw)


def _redact_reason_once(text: str) -> str:
    """Apply a single linear redaction pass over a free-form audit reason."""
    redacted = _COOKIE_HEADER_RE.sub(r"\1[REDACTED]", text)
    redacted = _URL_CREDENTIALS_RE.sub(r"\1[REDACTED]@", redacted)
    redacted = _BEARER_RE.sub(r"\1[REDACTED]", redacted)
    if ":" in redacted or "=" in redacted:
        redacted = _BEARER_KV_VAL_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _AUTHORIZATION_RE.sub(r"\1[REDACTED]", redacted)
    for pattern in _KNOWN_TOKEN_RES:
        redacted = pattern.sub("[REDACTED_TOKEN]", redacted)
    redacted = _redact_jwt(redacted)
    redacted = _KEY_VALUE_RE.sub(r"\1\2[REDACTED]", redacted)
    return redacted


def redact_reason(text: str) -> str:
    """Redact credentials from a free-form audit reason linearly to a fixed point."""
    cur = text
    for _ in range(5):
        nxt = _redact_reason_once(cur)
        if nxt == cur:
            return cur
        cur = nxt
    return "[REDACTED]"


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in value)


def contains_secret_pattern(value: str) -> bool:
    return (
        redact_reason(value) != value
        or _contains_jwt(value)
        or _BEARER_KV_RE.search(value) is not None
    )


def _is_safe_audit_id(value: object, *, max_len: int = _MAX_AUDIT_ID_LEN) -> bool:
    if not isinstance(value, str) or not value or len(value) > max_len:
        return False
    if _has_control_chars(value) or any(ch.isspace() for ch in value):
        return False
    return not contains_secret_pattern(value)


def is_safe_logical_client_id(value: object) -> bool:
    return _is_safe_audit_id(value, max_len=_MAX_CLIENT_ID_LEN)


def _sanitize_auth_source(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("auth_source must be a string or None")
    if (
        not value
        or _has_control_chars(value)
        or len(value) > _MAX_AUTH_SOURCE_LEN
        or _AUTH_SOURCE_RE.fullmatch(value) is None
    ):
        raise ValueError("auth_source must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    if contains_secret_pattern(value):
        raise ValueError("auth_source must not contain credentials or tokens")
    return value


class AuditPostExecutionError(RuntimeError):
    """Raised when a mutating operation already executed but final audit logging failed."""

    def __init__(
        self,
        *,
        tool: str,
        audit_error: Exception,
        project_id: str | None = None,
        thread_id: str | None = None,
    ) -> None:
        self.tool = tool
        self.executed = True
        self.audit_failed = True
        self.project_id = project_id
        self.thread_id = thread_id
        self.audit_error = audit_error
        safe_err = redact_reason(str(audit_error))
        self.details: dict[str, Any] = {
            "tool": tool,
            "executed": True,
            "audit_failed": True,
            "error": safe_err,
        }
        parts = ["executed=True", "audit_failed=True"]
        if project_id is not None:
            self.details["project_id"] = project_id
            parts.append(f"project_id={project_id}")
        if thread_id is not None:
            self.details["thread_id"] = thread_id
            parts.append(f"thread_id={thread_id}")
        meta = ", ".join(parts)
        super().__init__(
            f"Post-execution audit failure for {tool}: operation already executed, "
            f"do not retry blindly ({meta}): {safe_err}"
        )


class AuditLogger:
    """Append-only JSONL audit logger that never records secrets or raw message bodies.

    Uses ``O_NOFOLLOW`` + ``fstat`` validation (regular file, ``st_nlink == 1``,
    current-user ownership, mode ``0600`` or stricter) and cooperative
    ``fcntl.flock`` locking with a full-write loop; see module docstring for
    interruption and record-size guarantees.
    """

    def __init__(self, state_dir: Path) -> None:
        self._state_dir = state_dir
        self._audit_path = state_dir / "audit.jsonl"
        self._ensure_dir()

    def _ensure_dir(self) -> None:
        if self._state_dir.is_symlink():
            raise PermissionError(
                f"Audit state directory must not be a symlink: {self._state_dir}"
            )
        self._state_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._state_dir, 0o700)
        except OSError:
            pass

    @property
    def path(self) -> Path:
        return self._audit_path

    def _open_audit_file(self) -> int:
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_APPEND
            | os.O_NOFOLLOW
            | os.O_NONBLOCK
            | os.O_CLOEXEC
        )
        try:
            fd = os.open(self._audit_path, flags, 0o600)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise PermissionError(
                    f"Audit log must not be a symlink: {self._audit_path}"
                ) from exc
            if exc.errno == errno.EISDIR:
                raise PermissionError(
                    f"Audit log must be a regular file: {self._audit_path}"
                ) from exc
            raise

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(
                    f"Audit log must be a regular file: {self._audit_path}"
                )
            if st.st_nlink != 1:
                raise PermissionError(
                    f"Audit log must not be a hard link: {self._audit_path}"
                )
            if st.st_uid != os.geteuid():
                raise PermissionError(
                    f"Audit log must be owned by current user: {self._audit_path}"
                )
            mode = stat.S_IMODE(st.st_mode)
            if mode & ~0o600 != 0:
                raise PermissionError(
                    f"Audit log {self._audit_path} must be mode 0600 or stricter "
                    f"(found {oct(mode)})"
                )
        except BaseException:
            os.close(fd)
            raise
        return fd

    def ensure_ready(self) -> None:
        """Fail-closed preflight validating the audit directory and log before mutations."""
        self._ensure_dir()
        fd = self._open_audit_file()
        os.close(fd)

    def record(
        self,
        *,
        tool: str,
        actor: str,
        auth_method: str,
        decision: str,
        duration_ms: int,
        client_id: str | None = None,
        auth_source: str | None = None,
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
        if client_id is not None and is_safe_logical_client_id(client_id):
            entry["client_id"] = client_id
        if auth_source is not None:
            entry["auth_source"] = _sanitize_auth_source(auth_source)
        if project_id is not None and _is_safe_audit_id(project_id):
            entry["project_id"] = project_id
        if thread_id is not None and _is_safe_audit_id(thread_id):
            entry["thread_id"] = thread_id
        if provider is not None:
            entry["provider"] = provider
        if model is not None:
            entry["model"] = model
        if reason is not None:
            entry["reason"] = redact_reason(reason)
        if digest is not None:
            entry["message_sha256"] = digest
            entry["message_bytes"] = size

        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        payload = (line + "\n").encode("utf-8")
        self._ensure_dir()
        fd = self._open_audit_file()
        locked = False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("short write to audit log")
                view = view[written:]
        finally:
            if locked:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)
        logger.info(line)
        return entry
