from __future__ import annotations

import asyncio
import copy
import errno
import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from .audit import redact_reason
from .policy import PolicyError

_IDEMPOTENCY_KEY_MAX_LEN = 128
_IDEMPOTENCY_KEY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", re.ASCII)
_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
_VALID_RECORD_STATUSES: frozenset[str] = frozenset({"in_flight", "completed", "aborted"})
_COMMON_RECORD_FIELDS = (
    "schema_version",
    "ts_utc",
    "actor",
    "idempotency_key",
    "project_id",
    "request_sha256",
)
# Structured identifiers and metadata fields that must never be mangled by
# free-text message redaction.
_STRUCTURED_THREAD_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "threadId",
        "projectId",
        "status",
        "link",
        "providerInstanceId",
        "model",
        "createdAt",
        "updatedAt",
    }
)
# Free-text metadata fields that may echo user prompt content and must be redacted.
_FREE_TEXT_THREAD_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "title",
    }
)
_SAFE_THREAD_METADATA_KEYS: frozenset[str] = (
    _STRUCTURED_THREAD_METADATA_KEYS | _FREE_TEXT_THREAD_METADATA_KEYS
)


class IdempotencyError(PolicyError):
    """Raised when an idempotency key is invalid or cannot be accepted."""


class IdempotencyConflictError(IdempotencyError):
    """Raised when an idempotency key is reused with a different project or payload."""


class IdempotencyInFlightError(IdempotencyError):
    """Raised fail-closed when an idempotency key is already in_flight and needs reconciliation."""


class IdempotencyStoreCorruptedError(RuntimeError):
    """Raised fail-closed when the idempotency JSONL store is corrupted or has invalid transitions."""


class IdempotencyRollbackError(OSError):
    """Raised when both persistence/fsync and ftruncate rollback fail, leaving disk state uncertain."""

    rollback_failed: bool = True


class IdempotencyPreEffectError(RuntimeError):
    """Raised when a failure is proven to have occurred before any backend side effect."""

    before_effect: bool = True


class IdempotencyUncertainExecutionError(RuntimeError):
    """Raised when execution failed with uncertain side-effect state and reservation stays in_flight."""

    def __init__(
        self,
        *,
        tool: str,
        idempotency_key: str,
        execution_error: BaseException,
        project_id: str | None = None,
        message: str | None = None,
    ) -> None:
        self.tool = tool
        self.idempotency_key = idempotency_key
        self.uncertain = True
        self.project_id = project_id
        safe_err = _redact_message_text(
            redact_reason(str(execution_error)),
            message,
            allow_short_substrings=True,
        )
        self.details: dict[str, Any] = {
            "tool": tool,
            "idempotency_key": idempotency_key,
            "uncertain": True,
            "error": safe_err,
        }
        parts = [
            "uncertain=True",
            f"idempotency_key={idempotency_key}",
        ]
        if project_id is not None:
            self.details["project_id"] = project_id
            parts.append(f"project_id={project_id}")
        meta = ", ".join(parts)
        super().__init__(
            f"Uncertain execution state for {tool}: backend failed before returning a "
            f"confirmed result and reservation remains in_flight fail-closed; "
            f"do not retry blindly without reconciliation ({meta}): {safe_err}"
        )


class IdempotencyPostExecutionError(RuntimeError):
    """Raised when a mutating operation already executed but final idempotency persistence failed."""

    def __init__(
        self,
        *,
        tool: str,
        idempotency_key: str,
        persistence_error: Exception,
        project_id: str | None = None,
        thread_id: str | None = None,
        message: str | None = None,
    ) -> None:
        self.tool = tool
        self.idempotency_key = idempotency_key
        self.executed = True
        self.persistence_failed = True
        self.rollback_failed = getattr(persistence_error, "rollback_failed", False) is True
        self.project_id = project_id
        self.thread_id = thread_id
        self.persistence_error = persistence_error
        safe_err = _redact_message_text(
            redact_reason(str(persistence_error)),
            message,
            allow_short_substrings=True,
        )
        self.details: dict[str, Any] = {
            "tool": tool,
            "idempotency_key": idempotency_key,
            "executed": True,
            "persistence_failed": True,
            "error": safe_err,
        }
        if self.rollback_failed:
            self.details["rollback_failed"] = True
        parts = [
            "executed=True",
            "persistence_failed=True",
            f"idempotency_key={idempotency_key}",
        ]
        if self.rollback_failed:
            parts.append("rollback_failed=True")
        if project_id is not None:
            self.details["project_id"] = project_id
            parts.append(f"project_id={project_id}")
        if thread_id is not None:
            self.details["thread_id"] = thread_id
            parts.append(f"thread_id={thread_id}")
        meta = ", ".join(parts)
        if self.rollback_failed:
            super().__init__(
                f"Post-execution idempotency persistence failure for {tool}: "
                f"operation already executed, persistence sync and rollback both failed, "
                f"and on-disk reservation state is uncertain; "
                f"do not retry blindly without reconciliation ({meta}): {safe_err}"
            )
        else:
            super().__init__(
                f"Post-execution idempotency persistence failure for {tool}: "
                f"operation already executed and reservation remains in_flight; "
                f"do not retry blindly without reconciliation ({meta}): {safe_err}"
            )


def validate_idempotency_key(key: str) -> str:
    """Strictly validate an idempotency key without normalizing or stripping whitespace."""
    if not isinstance(key, str):
        raise IdempotencyError("idempotency_key must be a string")
    if not key or len(key) > _IDEMPOTENCY_KEY_MAX_LEN:
        raise IdempotencyError(
            f"idempotency_key must be between 1 and {_IDEMPOTENCY_KEY_MAX_LEN} characters"
        )
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in key):
        raise IdempotencyError("idempotency_key must not contain control characters")
    if "/" in key or "\\" in key or ".." in key:
        raise IdempotencyError(
            "idempotency_key must not contain path separators or '..'"
        )
    if not _IDEMPOTENCY_KEY_RE.fullmatch(key):
        raise IdempotencyError(
            "idempotency_key must match ^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
        )
    return key


def build_idempotency_scope(*, client_id: str | None, actor: str) -> str:
    """Build a collision-free canonical scope string isolating by (client_id, actor)."""
    if not isinstance(actor, str) or not actor:
        raise IdempotencyError("actor must be a non-empty string")
    if client_id is not None and not isinstance(client_id, str):
        raise IdempotencyError("client_id must be a string or None")
    return json.dumps(
        {"actor": actor, "client_id": client_id},
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )


def compute_start_thread_fingerprint(
    project_id: str,
    message: str,
    title: str | None = None,
    generate_title: bool = False,
    provider: str | None = None,
    model: str | None = None,
    options: list[str] | None = None,
    worktree: str | None = None,
    branch: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 hex digest for t3_start_thread parameters."""
    message_sha256 = hashlib.sha256(message.encode("utf-8")).hexdigest()
    payload = {
        "project_id": project_id,
        "message_sha256": message_sha256,
        "title": title,
        "generate_title": generate_title,
        "provider": provider,
        "model": model,
        "options": list(options) if options is not None else None,
        "worktree": worktree,
        "branch": branch,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_REDACTED_PLACEHOLDER_RE = re.compile(r"(\[REDACTED_TOKEN\]|\[REDACTED\])")


def _tokenize_with_placeholders(text: str) -> list[str]:
    """Split text into atomic tokens where placeholders are indivisible units."""
    tokens: list[str] = []
    for idx, part in enumerate(_REDACTED_PLACEHOLDER_RE.split(text)):
        if idx % 2 == 1:
            tokens.append(part)
        elif part:
            tokens.extend(part)
    return tokens


def _build_lps(pattern: list[str]) -> list[int]:
    """Build standard KMP longest-prefix-suffix table in O(|pattern|)."""
    lps = [0] * len(pattern)
    length = 0
    for i in range(1, len(pattern)):
        while length > 0 and pattern[i] != pattern[length]:
            length = lps[length - 1]
        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
    return lps


def _replace_tokens_linear(
    text: str,
    needle: str,
    replacement: str = "[REDACTED]",
) -> str:
    """Replace needle in text via Stack-KMP over atomic placeholder tokens in O(|text| + |needle|)."""
    if not needle or not text:
        return text
    pattern = _tokenize_with_placeholders(needle)
    if not pattern or pattern == [replacement]:
        return text
    lps = _build_lps(pattern)
    m = len(pattern)
    out_tokens: list[str] = []
    out_states: list[int] = [0]
    for tok in _tokenize_with_placeholders(text):
        pending = [tok]
        while pending:
            t = pending.pop()
            j = out_states[-1]
            while j > 0 and pattern[j] != t:
                j = lps[j - 1]
            if pattern[j] == t:
                j += 1
            out_tokens.append(t)
            out_states.append(j)
            if j == m:
                del out_tokens[-m:]
                del out_states[-m:]
                pending.append(replacement)
    return "".join(out_tokens)


def _contains_tokens_linear(text: str, needle: str) -> bool:
    """Check whether atomic-token needle occurs in text via KMP in O(|text| + |needle|)."""
    if not needle or not text:
        return False
    pattern = _tokenize_with_placeholders(needle)
    if not pattern or pattern == ["[REDACTED]"]:
        return False
    lps = _build_lps(pattern)
    m = len(pattern)
    j = 0
    for tok in _tokenize_with_placeholders(text):
        while j > 0 and pattern[j] != tok:
            j = lps[j - 1]
        if pattern[j] == tok:
            j += 1
            if j == m:
                return True
    return False


def _redact_message_text(
    value: str,
    message: str | None,
    *,
    allow_short_substrings: bool = False,
) -> str:
    if not message:
        return value
    redacted = value
    if redacted == message:
        return "[REDACTED]"
    min_sub_len = 1 if allow_short_substrings else 4
    if len(message) >= min_sub_len and message != "[REDACTED]":
        redacted = _replace_tokens_linear(redacted, message)
    stripped = message.strip()
    if stripped and stripped != message:
        if redacted == stripped:
            return "[REDACTED]"
        if len(stripped) >= min_sub_len and stripped != "[REDACTED]":
            redacted = _replace_tokens_linear(redacted, stripped)
    return redacted


def _redact_free_text(
    value: str,
    message: str | None = None,
    *,
    allow_short_substrings: bool = True,
) -> str:
    """Redact credentials/tokens and any echoed message body linearly to a fixed point."""
    if not message:
        return redact_reason(value)
    stripped = message.strip()
    if value == message or (stripped and value == stripped):
        return "[REDACTED]"

    min_sub_len = 1 if allow_short_substrings else 4
    red_msg = redact_reason(message)
    all_needles: list[str] = []
    seen: set[str] = set()
    for candidate in (message, stripped, red_msg, red_msg.strip()):
        if (
            len(candidate) >= min_sub_len
            and candidate != "[REDACTED]"
            and candidate not in seen
        ):
            seen.add(candidate)
            all_needles.append(candidate)

    cur = redact_reason(value)
    if cur == message or (stripped and cur == stripped):
        return "[REDACTED]"
    for needle in all_needles:
        cur = _replace_tokens_linear(cur, needle)
    cur = redact_reason(cur)

    if cur == message or (stripped and cur == stripped):
        return "[REDACTED]"
    if any(_contains_tokens_linear(cur, needle) for needle in all_needles):
        for needle in all_needles:
            cur = _replace_tokens_linear(cur, needle)
        cur = redact_reason(cur)
        if (
            cur == message
            or (stripped and cur == stripped)
            or any(_contains_tokens_linear(cur, needle) for needle in all_needles)
        ):
            return "[REDACTED]"
    return cur


def _redact_free_text_value(
    value: Any,
    *,
    message: str | None = None,
) -> Any:
    """Recursively redact strings inside free-text metadata values without mutating input."""
    if isinstance(value, str):
        return _redact_free_text(
            value,
            message,
            allow_short_substrings=True,
        )
    if isinstance(value, list):
        return [_redact_free_text_value(item, message=message) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_free_text_value(item, message=message) for item in value)
    if isinstance(value, dict):
        return {
            (
                _redact_free_text(k, message, allow_short_substrings=True)
                if isinstance(k, str)
                else k
            ): _redact_free_text_value(v, message=message)
            for k, v in value.items()
        }
    return value


def _redact_free_text_metadata_tokens(
    response: dict[str, Any],
    *,
    message: str | None = None,
) -> dict[str, Any]:
    """Apply token (and optional echoed-message) redaction to free-text metadata fields without altering structured keys."""
    cleaned = copy.deepcopy(response)

    def _redact_mapping(mapping: dict[str, Any], *, allow_nested_thread: bool) -> None:
        for key, val in mapping.items():
            if key == "thread" and allow_nested_thread and isinstance(val, dict):
                _redact_mapping(val, allow_nested_thread=False)
            elif key in _FREE_TEXT_THREAD_METADATA_KEYS:
                mapping[key] = _redact_free_text_value(val, message=message)

    _redact_mapping(cleaned, allow_nested_thread=True)
    return cleaned


def sanitize_start_thread_response(
    response: dict[str, Any],
    *,
    message: str | None = None,
) -> dict[str, Any]:
    """Keep only safe thread metadata fields and redact echoed message bodies and tokens in free text."""
    if not isinstance(response, dict):
        raise TypeError("response must be a dict")

    def _clean_mapping(mapping: dict[str, Any], *, allow_nested_thread: bool) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for key, val in mapping.items():
            if key == "thread" and allow_nested_thread and isinstance(val, dict):
                cleaned["thread"] = _clean_mapping(val, allow_nested_thread=False)
                continue
            if key not in _SAFE_THREAD_METADATA_KEYS:
                continue
            if isinstance(val, str):
                if key in _FREE_TEXT_THREAD_METADATA_KEYS:
                    cleaned[key] = _redact_free_text(
                        val,
                        message,
                        allow_short_substrings=True,
                    )
                else:
                    cleaned[key] = val
            elif val is None or isinstance(val, (bool, int, float)):
                cleaned[key] = val
        return cleaned

    return _clean_mapping(response, allow_nested_thread=True)


@dataclass
class _KeyLockEntry:
    lock: asyncio.Lock
    refcount: int = 0


@dataclass(frozen=True)
class ReserveResult:
    status: Literal["reserved", "replayed"]
    reservation_id: str | None = None
    response: dict[str, Any] | None = None


class IdempotencyStore:
    """Fail-closed append-only JSONL idempotency store scoped by (scope_key, idempotency_key)."""

    def __init__(self, state_dir: Path) -> None:
        self._state_dir = Path(state_dir)
        self._path = self._state_dir / "idempotency.jsonl"
        self._key_locks: dict[tuple[str, str], _KeyLockEntry] = {}

    @property
    def path(self) -> Path:
        return self._path

    def _validate_dir_stat(self, st: os.stat_result) -> None:
        if stat.S_ISLNK(st.st_mode):
            raise PermissionError(
                f"Idempotency state_dir must not be a symlink: {self._state_dir}"
            )
        if not stat.S_ISDIR(st.st_mode):
            raise PermissionError(
                f"Idempotency state_dir is not a directory: {self._state_dir}"
            )
        if st.st_uid != os.geteuid():
            raise PermissionError(
                f"Idempotency state_dir must be owned by current user: {self._state_dir}"
            )
        mode = stat.S_IMODE(st.st_mode)
        if mode & ~0o700 != 0:
            raise PermissionError(
                f"Idempotency state_dir must be mode 0700 or stricter (found {oct(mode)}): {self._state_dir}"
            )

    def _ensure_dir(self) -> None:
        if os.path.islink(self._state_dir):
            raise PermissionError(
                f"Idempotency state_dir must not be a symlink: {self._state_dir}"
            )
        try:
            st = os.lstat(self._state_dir)
        except FileNotFoundError:
            self._state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(self._state_dir, 0o700)
            st = os.lstat(self._state_dir)
        self._validate_dir_stat(st)

    def _open_store_fd(self, *, create: bool = True) -> int | None:
        if create:
            self._ensure_dir()
        else:
            if os.path.islink(self._state_dir):
                raise PermissionError(
                    f"Idempotency state_dir must not be a symlink: {self._state_dir}"
                )
            try:
                dir_st = os.lstat(self._state_dir)
            except FileNotFoundError:
                return None
            self._validate_dir_stat(dir_st)

        try:
            dir_fd = os.open(
                self._state_dir,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            )
        except FileNotFoundError:
            if not create:
                return None
            raise
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise PermissionError(
                    f"Unsafe idempotency state_dir: {self._state_dir}"
                ) from None
            raise

        try:
            dir_fd_st = os.fstat(dir_fd)
            self._validate_dir_stat(dir_fd_st)
            if create:
                flags = (
                    os.O_RDWR
                    | os.O_CREAT
                    | os.O_NOFOLLOW
                    | os.O_NONBLOCK
                    | os.O_CLOEXEC
                )
                fd = os.open(self._path.name, flags, 0o600, dir_fd=dir_fd)
            else:
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
                fd = os.open(self._path.name, flags, dir_fd=dir_fd)
        except FileNotFoundError:
            if not create:
                return None
            raise
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EISDIR, errno.ENXIO):
                raise PermissionError(
                    f"Unsafe idempotency store path: {self._path}"
                ) from None
            raise
        finally:
            os.close(dir_fd)

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(
                    f"Idempotency store must be a regular file: {self._path}"
                )
            if st.st_nlink != 1:
                raise PermissionError(
                    f"Idempotency store must not be hard-linked (nlink={st.st_nlink}): {self._path}"
                )
            if st.st_uid != os.geteuid():
                raise PermissionError(
                    f"Idempotency store must be owned by current user: {self._path}"
                )
            mode = stat.S_IMODE(st.st_mode)
            if mode & ~0o600 != 0:
                raise PermissionError(
                    f"Idempotency store must be mode 0600 or stricter (found {oct(mode)}): {self._path}"
                )
        except BaseException:
            os.close(fd)
            raise
        return fd

    @contextmanager
    def _locked_fd(self, *, create: bool) -> Iterator[int | None]:
        fd = self._open_store_fd(create=create)
        if fd is None:
            yield None
            return
        locked = False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
            yield fd
        finally:
            if locked:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)
            else:
                os.close(fd)

    @staticmethod
    def _read_all_bytes(fd: int) -> bytes:
        os.lseek(fd, 0, os.SEEK_SET)
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)

    @staticmethod
    def _write_all_bytes(fd: int, data: bytes) -> None:
        prev_size = os.fstat(fd).st_size
        os.lseek(fd, prev_size, os.SEEK_SET)
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("Short write (0 bytes) while writing idempotency store")
                view = view[written:]
            os.fsync(fd)
        except OSError as write_exc:
            try:
                os.ftruncate(fd, prev_size)
            except OSError as trunc_exc:
                safe_write = redact_reason(str(write_exc))
                safe_trunc = redact_reason(str(trunc_exc))
                raise IdempotencyRollbackError(
                    "Idempotency store write/fsync failed and ftruncate rollback also failed; "
                    "on-disk state is uncertain and requires reconciliation "
                    f"(write_error={safe_write}; rollback_error={safe_trunc})"
                ) from None
            try:
                os.fsync(fd)
            except OSError:
                pass
            raise

    def _append_entry_locked(self, fd: int, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=True, separators=(",", ":")) + "\n"
        self._write_all_bytes(fd, line.encode("utf-8"))

    def _load_records_locked(
        self, fd: int
    ) -> tuple[dict[tuple[str, str], dict[str, Any]], bytes]:
        raw = self._read_all_bytes(fd)
        if not raw:
            return {}, raw
        if not raw.endswith(b"\n"):
            raise IdempotencyStoreCorruptedError(
                f"Corrupted idempotency store ({self._path}): truncated record missing trailing LF"
            )

        records: dict[tuple[str, str], dict[str, Any]] = {}
        for lineno, raw_line in enumerate(raw[:-1].split(b"\n"), start=1):
            if not raw_line:
                raise IdempotencyStoreCorruptedError(
                    f"Corrupted idempotency store ({self._path}) at line {lineno}: empty line"
                )
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError:
                raise IdempotencyStoreCorruptedError(
                    f"Corrupted idempotency store ({self._path}) at line {lineno}: invalid UTF-8"
                ) from None
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                raise IdempotencyStoreCorruptedError(
                    f"Corrupted idempotency store ({self._path}) at line {lineno}: invalid JSON"
                ) from None
            if not isinstance(parsed, dict):
                raise IdempotencyStoreCorruptedError(
                    f"Corrupted idempotency store ({self._path}) at line {lineno}: entry must be a JSON object"
                )
            for field in _COMMON_RECORD_FIELDS:
                if field not in parsed:
                    raise IdempotencyStoreCorruptedError(
                        f"Corrupted idempotency store ({self._path}) at line {lineno}: missing '{field}'"
                    )

            rec_status = parsed.get("status", "completed")
            if not isinstance(rec_status, str) or rec_status not in _VALID_RECORD_STATUSES:
                raise IdempotencyStoreCorruptedError(
                    f"Corrupted idempotency store ({self._path}) at line {lineno}: invalid status"
                )

            rec_version = parsed["schema_version"]
            rec_ts = parsed["ts_utc"]
            rec_actor = parsed["actor"]
            rec_key = parsed["idempotency_key"]
            rec_project_id = parsed["project_id"]
            rec_sha = parsed["request_sha256"]
            if (
                rec_version != "1.0"
                or not isinstance(rec_ts, str)
                or not rec_ts.strip()
                or not isinstance(rec_actor, str)
                or not rec_actor
                or not isinstance(rec_key, str)
                or not isinstance(rec_project_id, str)
                or not rec_project_id
                or not isinstance(rec_sha, str)
                or not _SHA256_HEX_RE.fullmatch(rec_sha)
            ):
                raise IdempotencyStoreCorruptedError(
                    f"Corrupted idempotency store ({self._path}) at line {lineno}: invalid field types or values"
                )

            try:
                validate_idempotency_key(rec_key)
            except IdempotencyError:
                raise IdempotencyStoreCorruptedError(
                    f"Corrupted idempotency store ({self._path}) at line {lineno}: invalid idempotency_key"
                ) from None

            rec_res_id = parsed.get("reservation_id")
            if rec_status == "completed":
                if "response" not in parsed:
                    raise IdempotencyStoreCorruptedError(
                        f"Corrupted idempotency store ({self._path}) at line {lineno}: missing 'response'"
                    )
                if not isinstance(parsed["response"], dict):
                    raise IdempotencyStoreCorruptedError(
                        f"Corrupted idempotency store ({self._path}) at line {lineno}: invalid field types or values"
                    )
                if rec_res_id is not None and (
                    not isinstance(rec_res_id, str) or not rec_res_id.strip()
                ):
                    raise IdempotencyStoreCorruptedError(
                        f"Corrupted idempotency store ({self._path}) at line {lineno}: invalid reservation_id"
                    )
            else:
                if not isinstance(rec_res_id, str) or not rec_res_id.strip():
                    raise IdempotencyStoreCorruptedError(
                        f"Corrupted idempotency store ({self._path}) at line {lineno}: missing or invalid reservation_id"
                    )
                if parsed.get("response") is not None:
                    raise IdempotencyStoreCorruptedError(
                        f"Corrupted idempotency store ({self._path}) at line {lineno}: unexpected response on {rec_status} record"
                    )

            normalized = dict(parsed)
            normalized["status"] = rec_status
            logical_key = (rec_actor, rec_key)
            existing = records.get(logical_key)

            if existing is None or existing["status"] == "aborted":
                if rec_status == "aborted":
                    raise IdempotencyStoreCorruptedError(
                        f"Corrupted idempotency store ({self._path}) at line {lineno}: aborted entry without active in_flight reservation"
                    )
                if rec_status == "completed" and rec_res_id is not None:
                    raise IdempotencyStoreCorruptedError(
                        f"Corrupted idempotency store ({self._path}) at line {lineno}: completed entry with reservation_id without active in_flight reservation"
                    )
                records[logical_key] = normalized
            elif existing["status"] == "in_flight":
                if rec_status == "in_flight":
                    raise IdempotencyStoreCorruptedError(
                        f"Corrupted idempotency store ({self._path}) at line {lineno}: duplicate active in_flight reservation"
                    )
                if (
                    existing["request_sha256"] != rec_sha
                    or existing["project_id"] != rec_project_id
                    or existing.get("reservation_id") != rec_res_id
                ):
                    raise IdempotencyStoreCorruptedError(
                        f"Corrupted idempotency store ({self._path}) at line {lineno}: mismatched transition for in_flight reservation"
                    )
                records[logical_key] = normalized
            else:
                # existing["status"] == "completed" is strictly terminal.
                raise IdempotencyStoreCorruptedError(
                    f"Corrupted idempotency store ({self._path}) at line {lineno}: "
                    f"invalid transition '{rec_status}' after terminal completed state"
                )
        return records, raw

    @staticmethod
    def _validate_scope_and_digest(
        actor: str,
        idempotency_key: str,
        request_sha256: str,
        *,
        project_id: str | None = None,
    ) -> str:
        validated_key = validate_idempotency_key(idempotency_key)
        if not isinstance(actor, str) or not actor:
            raise IdempotencyError("actor must be a non-empty string")
        if project_id is not None and (not isinstance(project_id, str) or not project_id):
            raise ValueError("project_id must be a non-empty string")
        if not isinstance(request_sha256, str) or not _SHA256_HEX_RE.fullmatch(request_sha256):
            raise ValueError("request_sha256 must be a 64-character lowercase hex digest")
        return validated_key

    def lookup(
        self,
        actor: str,
        idempotency_key: str,
        request_sha256: str,
    ) -> dict[str, Any] | None:
        validated_key = self._validate_scope_and_digest(
            actor, idempotency_key, request_sha256
        )
        with self._locked_fd(create=False) as fd:
            if fd is None:
                return None
            records, _ = self._load_records_locked(fd)
            existing = records.get((actor, validated_key))
            if existing is None or existing["status"] == "aborted":
                return None
            if existing["request_sha256"] != request_sha256:
                raise IdempotencyConflictError(
                    "Idempotency key was already used with a different request payload"
                )
            if existing["status"] == "in_flight":
                raise IdempotencyInFlightError(
                    "Idempotency key is currently in_flight or in an uncertain state; "
                    "reconciliation is required before retrying"
                )
            return _redact_free_text_metadata_tokens(existing["response"])

    def reserve(
        self,
        actor: str,
        idempotency_key: str,
        project_id: str,
        request_sha256: str,
    ) -> ReserveResult:
        """Atomically replay a completed key or persist an in_flight reservation under flock."""
        validated_key = self._validate_scope_and_digest(
            actor, idempotency_key, request_sha256, project_id=project_id
        )
        with self._locked_fd(create=True) as fd:
            assert fd is not None
            records, _ = self._load_records_locked(fd)
            existing = records.get((actor, validated_key))
            if existing is not None and existing["status"] != "aborted":
                if existing["request_sha256"] != request_sha256:
                    raise IdempotencyConflictError(
                        "Idempotency key was already used with a different request payload"
                    )
                if existing["status"] == "completed":
                    return ReserveResult(
                        status="replayed",
                        response=_redact_free_text_metadata_tokens(existing["response"]),
                    )
                raise IdempotencyInFlightError(
                    "Idempotency key is currently in_flight or in an uncertain state; "
                    "reconciliation is required before retrying"
                )

            reservation_id = secrets.token_hex(16)
            entry = {
                "schema_version": "1.0",
                "status": "in_flight",
                "reservation_id": reservation_id,
                "ts_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "actor": actor,
                "idempotency_key": validated_key,
                "project_id": project_id,
                "request_sha256": request_sha256,
            }
            self._append_entry_locked(fd, entry)
            return ReserveResult(status="reserved", reservation_id=reservation_id)

    def complete(
        self,
        actor: str,
        idempotency_key: str,
        project_id: str,
        request_sha256: str,
        response: dict[str, Any],
        *,
        reservation_id: str,
    ) -> dict[str, Any]:
        """Atomically transition an active in_flight reservation to completed under flock."""
        validated_key = self._validate_scope_and_digest(
            actor, idempotency_key, request_sha256, project_id=project_id
        )
        if not isinstance(response, dict):
            raise TypeError("response must be a dict")
        if not isinstance(reservation_id, str) or not reservation_id.strip():
            raise ValueError("reservation_id must be a non-empty string")
        with self._locked_fd(create=True) as fd:
            assert fd is not None
            records, _ = self._load_records_locked(fd)
            existing = records.get((actor, validated_key))
            if existing is None:
                raise RuntimeError(
                    "Cannot complete idempotency reservation: no active in_flight entry found"
                )
            if existing["status"] == "completed":
                if (
                    existing["request_sha256"] == request_sha256
                    and existing.get("reservation_id") == reservation_id
                ):
                    return _redact_free_text_metadata_tokens(existing["response"])
                raise RuntimeError(
                    "Cannot complete idempotency reservation: key is already completed with different state"
                )
            if (
                existing["status"] != "in_flight"
                or existing["request_sha256"] != request_sha256
                or existing.get("reservation_id") != reservation_id
            ):
                raise RuntimeError(
                    "Cannot complete idempotency reservation: mismatched active reservation state"
                )

            safe_response = _redact_free_text_metadata_tokens(response)
            entry = {
                "schema_version": "1.0",
                "status": "completed",
                "reservation_id": reservation_id,
                "ts_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "actor": actor,
                "idempotency_key": validated_key,
                "project_id": project_id,
                "request_sha256": request_sha256,
                "response": safe_response,
            }
            self._append_entry_locked(fd, entry)
            return copy.deepcopy(safe_response)

    def abort(
        self,
        actor: str,
        idempotency_key: str,
        project_id: str,
        request_sha256: str,
        *,
        reservation_id: str,
    ) -> None:
        """Atomically release an active in_flight reservation after a pre-effect failure."""
        validated_key = self._validate_scope_and_digest(
            actor, idempotency_key, request_sha256, project_id=project_id
        )
        if not isinstance(reservation_id, str) or not reservation_id.strip():
            raise ValueError("reservation_id must be a non-empty string")
        with self._locked_fd(create=True) as fd:
            assert fd is not None
            records, _ = self._load_records_locked(fd)
            existing = records.get((actor, validated_key))
            if existing is None:
                raise RuntimeError(
                    "Cannot abort idempotency reservation: no active in_flight entry found"
                )
            if (
                existing["status"] == "aborted"
                and existing["request_sha256"] == request_sha256
                and existing.get("reservation_id") == reservation_id
            ):
                return
            if (
                existing["status"] != "in_flight"
                or existing["request_sha256"] != request_sha256
                or existing.get("reservation_id") != reservation_id
            ):
                raise RuntimeError(
                    "Cannot abort idempotency reservation: mismatched active reservation state"
                )

            entry = {
                "schema_version": "1.0",
                "status": "aborted",
                "reservation_id": reservation_id,
                "ts_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "actor": actor,
                "idempotency_key": validated_key,
                "project_id": project_id,
                "request_sha256": request_sha256,
            }
            self._append_entry_locked(fd, entry)

    def record(
        self,
        actor: str,
        idempotency_key: str,
        project_id: str,
        request_sha256: str,
        response: dict[str, Any],
    ) -> dict[str, Any]:
        validated_key = self._validate_scope_and_digest(
            actor, idempotency_key, request_sha256, project_id=project_id
        )
        if not isinstance(response, dict):
            raise TypeError("response must be a dict")
        with self._locked_fd(create=True) as fd:
            assert fd is not None
            records, _ = self._load_records_locked(fd)
            existing = records.get((actor, validated_key))
            if existing is not None and existing["status"] != "aborted":
                if existing["request_sha256"] != request_sha256:
                    raise IdempotencyConflictError(
                        "Idempotency key was already used with a different request payload"
                    )
                if existing["status"] == "in_flight":
                    raise IdempotencyInFlightError(
                        "Idempotency key is currently in_flight or in an uncertain state; "
                        "reconciliation is required before retrying"
                    )
                return _redact_free_text_metadata_tokens(existing["response"])

            safe_response = _redact_free_text_metadata_tokens(response)
            entry = {
                "schema_version": "1.0",
                "status": "completed",
                "ts_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "actor": actor,
                "idempotency_key": validated_key,
                "project_id": project_id,
                "request_sha256": request_sha256,
                "response": safe_response,
            }
            self._append_entry_locked(fd, entry)
            return copy.deepcopy(safe_response)

    @asynccontextmanager
    async def key_lock(self, actor: str, idempotency_key: str) -> AsyncIterator[None]:
        validated_key = validate_idempotency_key(idempotency_key)
        if not isinstance(actor, str) or not actor:
            raise IdempotencyError("actor must be a non-empty string")
        lock_key = (actor, validated_key)
        entry = self._key_locks.get(lock_key)
        if entry is None:
            entry = _KeyLockEntry(lock=asyncio.Lock())
            self._key_locks[lock_key] = entry
        entry.refcount += 1
        acquired = False
        try:
            await entry.lock.acquire()
            acquired = True
            yield
        finally:
            if acquired:
                entry.lock.release()
            entry.refcount -= 1
            if entry.refcount == 0 and self._key_locks.get(lock_key) is entry:
                del self._key_locks[lock_key]
