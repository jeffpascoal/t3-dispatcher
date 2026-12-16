from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from t3_dispatcher.audit import AuditLogger, redact_reason


def _record(
    audit: AuditLogger,
    *,
    tool: str = "t3_start_thread",
    actor: str = "tester",
    auth_method: str = "none",
    decision: str = "allow",
    duration_ms: int = 5,
    project_id: str | None = None,
    thread_id: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    reason: str | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    return audit.record(
        tool=tool,
        actor=actor,
        auth_method=auth_method,
        decision=decision,
        duration_ms=duration_ms,
        project_id=project_id,
        thread_id=thread_id,
        provider=provider,
        model=model,
        reason=reason,
        message=message,
    )


def test_record_writes_valid_jsonl_with_modes_and_digest(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    audit = AuditLogger(state_dir)
    body = "SECRET_BODY_MUST_NOT_APPEAR"

    entry = _record(audit, message=body, reason="allowed")

    assert stat.S_IMODE(os.stat(audit.path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(state_dir).st_mode) == 0o700

    lines = audit.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed == entry
    assert entry["reason"] == "allowed"
    assert entry["message_sha256"] == hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert entry["message_bytes"] == len(body.encode("utf-8"))
    assert body not in audit.path.read_text(encoding="utf-8")


def test_normal_reason_remains_intact(tmp_path: Path) -> None:
    audit = AuditLogger(tmp_path / "state")
    reason = "Workspace path is outside T3_DISPATCHER_ALLOWED_ROOT"

    entry = _record(audit, decision="deny", reason=reason)

    assert entry["reason"] == reason
    parsed = json.loads(audit.path.read_text(encoding="utf-8").splitlines()[0])
    assert parsed["reason"] == reason


def test_credentials_are_redacted_in_return_file_and_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    audit = AuditLogger(tmp_path / "state")
    reason = (
        "Bearer secret123 "
        "Authorization: Basic dXNlcjpwYXNz "
        "https://alice:s3cr3t@example.com/path "
        "sk-ant-api03-abcdef123456 "
        "sk-proj-xyz987654321 "
        "ghp_1234567890abcdef "
        "github_pat_abc123_xyz "
        "AIzaSyD1234567890abcdef1234 "
        "AKIAIOSFODNN7EXAMPLE "
        "api_key=keyval123 "
        "client_secret=topsecret "
        'password="my pass"'
    )

    with caplog.at_level(logging.INFO, logger="t3_dispatcher.audit"):
        entry = _record(audit, decision="deny", reason=reason)

    file_text = audit.path.read_text(encoding="utf-8")
    stored = json.loads(file_text.splitlines()[0])
    assert len(caplog.records) == 1
    log_text = caplog.records[0].getMessage()
    assert json.loads(log_text) == entry

    for text in (str(entry["reason"]), file_text, log_text):
        for secret in (
            "secret123",
            "dXNlcjpwYXNz",
            "alice",
            "s3cr3t",
            "sk-ant-api03-abcdef123456",
            "sk-proj-xyz987654321",
            "ghp_1234567890abcdef",
            "github_pat_abc123_xyz",
            "AIzaSyD1234567890abcdef1234",
            "AKIAIOSFODNN7EXAMPLE",
            "keyval123",
            "topsecret",
            "my pass",
        ):
            assert secret not in text

    assert "Bearer [REDACTED]" in entry["reason"]
    assert "Authorization: [REDACTED]" in entry["reason"]
    assert "https://[REDACTED]@example.com/path" in entry["reason"]
    assert "[REDACTED_TOKEN]" in entry["reason"]
    assert "api_key=[REDACTED]" in entry["reason"]
    assert "client_secret=[REDACTED]" in entry["reason"]
    assert "password=[REDACTED]" in entry["reason"]
    assert stored["reason"] == entry["reason"]


def test_cookie_headers_are_redacted_completely(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    audit = AuditLogger(tmp_path / "state")
    reason = "Cookie: a=cookie_val_1; b=cookie_val_2; session=secret_val\nSet-Cookie: sid=xyz123; HttpOnly; Secure"

    with caplog.at_level(logging.INFO, logger="t3_dispatcher.audit"):
        entry = _record(audit, decision="error", reason=reason)

    file_text = audit.path.read_text(encoding="utf-8")
    assert len(caplog.records) == 1
    log_text = caplog.records[0].getMessage()
    assert json.loads(log_text) == entry

    for text in (str(entry["reason"]), file_text, log_text):
        for secret in ("cookie_val_1", "cookie_val_2", "secret_val", "xyz123", "b="):
            assert secret not in text

    assert entry["reason"] == "Cookie: [REDACTED]\nSet-Cookie: [REDACTED]"


def test_redact_reason_preserves_non_secret_text() -> None:
    text = "Workspace path is outside T3_DISPATCHER_ALLOWED_ROOT"
    assert redact_reason(text) == text


def test_redact_reason_linear_on_large_non_matching_inputs() -> None:
    adversarial = (
        "https://" + ("a:" * 20_000) + "no_at_sign "
        + 'password="' + ("x" * 40_000) + " "
        + "Authorization: " + ("Bearer " * 5_000)
    )
    t0 = time.monotonic()
    out = redact_reason(adversarial)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"redact_reason took too long: {elapsed:.3f}s"
    assert "no_at_sign" in out


def test_partial_os_write_completes_entire_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = AuditLogger(tmp_path / "state")
    real_write = os.write
    calls = 0

    def chunked_write(fd: int, data: bytes | bytearray | memoryview) -> int:
        nonlocal calls
        calls += 1
        return real_write(fd, memoryview(data).tobytes()[:7])

    monkeypatch.setattr(os, "write", chunked_write)
    entry = _record(audit, reason="partial write check")

    assert calls > 1
    lines = audit.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == entry


def test_concurrent_records_are_not_corrupted(tmp_path: Path) -> None:
    audit = AuditLogger(tmp_path / "state")

    def worker(index: int) -> None:
        for batch in range(5):
            _record(
                audit,
                actor=f"worker-{index}",
                reason=f"batch {batch}",
            )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, i) for i in range(8)]
        for future in futures:
            future.result()

    lines = [line for line in audit.path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 40
    entries = [json.loads(line) for line in lines]
    observed = {(e["actor"], e["reason"]) for e in entries}
    expected = {(f"worker-{i}", f"batch {b}") for i in range(8) for b in range(5)}
    assert observed == expected


def test_symlink_audit_log_to_existing_file_is_rejected(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    audit = AuditLogger(state_dir)
    target = tmp_path / "target.txt"
    target.write_text("original", encoding="utf-8")
    os.symlink(target, audit.path)

    with pytest.raises(PermissionError, match="symlink"):
        _record(audit)

    assert target.read_text(encoding="utf-8") == "original"


def test_dangling_symlink_audit_log_is_rejected(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    audit = AuditLogger(state_dir)
    target = tmp_path / "missing-target.txt"
    os.symlink(target, audit.path)

    with pytest.raises(PermissionError, match="symlink"):
        _record(audit)

    assert not target.exists()


def test_symlink_state_dir_is_rejected(tmp_path: Path) -> None:
    target_dir = tmp_path / "real-state"
    target_dir.mkdir()
    link_dir = tmp_path / "state-link"
    os.symlink(target_dir, link_dir)

    with pytest.raises(PermissionError, match="symlink"):
        AuditLogger(link_dir)


def test_hard_link_audit_log_is_rejected(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    audit = AuditLogger(state_dir)
    target = tmp_path / "other-link.txt"
    target.write_text("untouched", encoding="utf-8")
    os.link(target, audit.path)

    with pytest.raises(PermissionError, match="hard link"):
        _record(audit)

    assert target.read_text(encoding="utf-8") == "untouched"


def test_insecure_audit_log_mode_is_rejected(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    audit = AuditLogger(state_dir)
    audit.path.write_text("", encoding="utf-8")
    os.chmod(audit.path, 0o644)

    with pytest.raises(PermissionError, match="0600"):
        _record(audit)

    assert audit.path.read_text(encoding="utf-8") == ""


def test_directory_named_audit_log_is_rejected(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    audit = AuditLogger(state_dir)
    audit.path.mkdir()

    with pytest.raises(PermissionError, match="regular file"):
        _record(audit)
