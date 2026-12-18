from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import stat
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from t3_dispatcher import audit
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


def test_redact_reason_handles_large_adversarial_inputs_deterministically(
    tmp_path: Path,
) -> None:
    url_segment = "https://" + ("a:" * 20_000) + "no_at_sign"
    password_secret = "x" * 40_000
    adversarial = (
        f"{url_segment}\n"
        f'password="{password_secret}\n'
        "Authorization: " + ("Bearer " * 5_000)
    )
    out = redact_reason(adversarial)

    lines_out = out.splitlines()
    assert lines_out[0] == url_segment
    assert lines_out[1] == "password=[REDACTED]"
    assert lines_out[2].startswith("Authorization: [REDACTED]")
    assert password_secret not in out

    audit = AuditLogger(tmp_path / "state")
    entry = _record(audit, decision="error", reason=adversarial)
    stored_lines = audit.path.read_text(encoding="utf-8").splitlines()
    assert len(stored_lines) == 1
    parsed = json.loads(stored_lines[0])
    assert parsed == entry
    assert parsed["reason"] == out
    assert password_secret not in audit.path.read_text(encoding="utf-8")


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


def _multiprocess_audit_worker(state_dir_str: str, worker_id: int, count: int) -> None:
    audit = AuditLogger(Path(state_dir_str))
    padding = "p" * 256
    for seq in range(count):
        _record(
            audit,
            actor=f"proc-{worker_id}",
            reason=f"seq-{seq}:{padding}",
        )


def test_multiprocess_concurrent_records_are_not_corrupted(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    audit = AuditLogger(state_dir)
    ctx = multiprocessing.get_context("fork")
    num_procs = 6
    per_proc = 10
    procs = [
        ctx.Process(
            target=_multiprocess_audit_worker,
            args=(str(state_dir), worker_id, per_proc),
        )
        for worker_id in range(num_procs)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0

    lines = [line for line in audit.path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == num_procs * per_proc
    entries = [json.loads(line) for line in lines]
    padding = "p" * 256
    observed = {(e["actor"], e["reason"]) for e in entries}
    expected = {
        (f"proc-{worker_id}", f"seq-{seq}:{padding}")
        for worker_id in range(num_procs)
        for seq in range(per_proc)
    }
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


@pytest.mark.parametrize("bad_mode", [0o700, 0o644, 0o620, 0o604, 0o100])
def test_modes_outside_0600_are_rejected_while_0600_and_stricter_accepted(
    tmp_path: Path, bad_mode: int
) -> None:
    state_dir = tmp_path / "state"
    audit = AuditLogger(state_dir)
    audit.path.write_text("", encoding="utf-8")
    os.chmod(audit.path, bad_mode)

    with pytest.raises(PermissionError):
        audit.ensure_ready()
    with pytest.raises(PermissionError):
        _record(audit)
    assert os.stat(audit.path).st_size == 0

    os.chmod(audit.path, 0o600)
    audit.ensure_ready()
    entry = _record(audit, reason="ok-0600")
    lines = audit.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == entry

    os.chmod(audit.path, 0o200)
    audit.ensure_ready()
    _record(audit, reason="ok-0200")
    os.chmod(audit.path, 0o600)
    assert len(audit.path.read_text(encoding="utf-8").splitlines()) == 2


def test_ensure_ready_validates_symlink_hard_link_and_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "state-symlink"
    audit = AuditLogger(state_dir)
    target = tmp_path / "target.txt"
    target.write_text("orig", encoding="utf-8")
    os.symlink(target, audit.path)
    with pytest.raises(PermissionError, match="symlink"):
        audit.ensure_ready()

    hl_dir = tmp_path / "state-hardlink"
    hl_audit = AuditLogger(hl_dir)
    hl_target = tmp_path / "hl-target.txt"
    hl_target.write_text("orig", encoding="utf-8")
    os.link(hl_target, hl_audit.path)
    with pytest.raises(PermissionError, match="hard link"):
        hl_audit.ensure_ready()

    owner_dir = tmp_path / "state-owner"
    owner_audit = AuditLogger(owner_dir)
    owner_audit.ensure_ready()
    real_uid = os.stat(owner_audit.path).st_uid
    monkeypatch.setattr(os, "geteuid", lambda: real_uid + 1)
    with pytest.raises(PermissionError, match="owned"):
        owner_audit.ensure_ready()


def test_redact_reason_redacts_generic_sk_tokens_without_false_positives(
    tmp_path: Path,
) -> None:
    assert redact_reason("sk-1234567890abcdef") == "[REDACTED_TOKEN]"
    assert redact_reason("task-1234567890abcdef") == "task-1234567890abcdef"

    reason = (
        "generic=sk-9876543210fedcba "
        "plain sk-genericsecret1234 "
        "(sk-abcdef1234567890). "
        '"sk-test-abcdef123456" '
        "sk-ant-api03-abcdef123456 "
        "sk-proj-xyz987654321 "
        "sk-live-secret123 "
        "sk-svcacct-secret123 "
        "keep task-1 disk-1 task-1234567890abcdef disk-123456789012 "
        "task-test-999999888888 sk-1 sk-SK sk-dev"
    )
    redacted = redact_reason(reason)

    for secret in (
        "sk-9876543210fedcba",
        "sk-genericsecret1234",
        "sk-abcdef1234567890",
        "sk-test-abcdef123456",
        "sk-ant-api03-abcdef123456",
        "sk-proj-xyz987654321",
        "sk-live-secret123",
        "sk-svcacct-secret123",
    ):
        assert secret not in redacted

    assert "generic=[REDACTED_TOKEN]" in redacted
    assert "plain [REDACTED_TOKEN]" in redacted
    assert "([REDACTED_TOKEN])." in redacted
    assert '"[REDACTED_TOKEN]"' in redacted

    for safe in (
        "task-1",
        "disk-1",
        "task-1234567890abcdef",
        "disk-123456789012",
        "task-test-999999888888",
        "sk-1",
        "sk-SK",
        "sk-dev",
    ):
        assert safe in redacted

    audit = AuditLogger(tmp_path / "state-generic-sk")
    entry = _record(audit, decision="error", reason=reason)
    file_text = audit.path.read_text(encoding="utf-8")
    assert entry["reason"] == redacted
    assert "sk-9876543210fedcba" not in file_text
    assert "sk-genericsecret1234" not in file_text
    assert "task-1234567890abcdef" in file_text
    assert "disk-123456789012" in file_text


@pytest.mark.parametrize(
    ("raw", "expected", "forbidden"),
    [
        (
            'password="secret")',
            "password=[REDACTED]",
            ("secret",),
        ),
        (
            '://password="a b"@example.com',
            "://[REDACTED]@example.com",
            ("a b", "password="),
        ),
        (
            'https://password="a b"@example.com/api',
            "https://[REDACTED]@example.com/api",
            ("a b", "password="),
        ),
        (
            "AKIA1234567890123456cookie: secret_cookie=123",
            "[REDACTED_TOKEN]cookie: [REDACTED]",
            ("AKIA1234567890123456", "secret_cookie", "123"),
        ),
        (
            "AKIA1234567890123456bearer topsecret_tok",
            "[REDACTED_TOKEN]bearer [REDACTED]",
            ("AKIA1234567890123456", "topsecret_tok"),
        ),
        (
            "AKIA1234567890123456authorization: Bearer topsecret_auth",
            "[REDACTED_TOKEN]authorization: [REDACTED]",
            ("AKIA1234567890123456", "topsecret_auth"),
        ),
        (
            'https://AKIA1234567890123456password="a b"@example.com/path',
            "https://[REDACTED]@example.com/path",
            ("AKIA1234567890123456", "a b", "password="),
        ),
    ],
)
def test_redact_reason_converges_to_idempotent_fixed_point(
    tmp_path: Path,
    raw: str,
    expected: str,
    forbidden: tuple[str, ...],
) -> None:
    once = redact_reason(raw)
    twice = redact_reason(once)

    assert once == expected
    assert twice == once
    for secret in forbidden:
        assert secret not in once

    audit = AuditLogger(tmp_path / "state-idempotent")
    entry = _record(audit, decision="error", reason=raw)
    assert entry["reason"] == once
    assert redact_reason(entry["reason"]) == entry["reason"]
    file_text = audit.path.read_text(encoding="utf-8")
    for secret in forbidden:
        assert secret not in file_text


def test_redact_reason_fails_closed_when_iteration_limit_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert redact_reason("[REDACTED]") == "[REDACTED]"

    monkeypatch.setattr(audit, "_redact_reason_once", lambda s: s + "!")
    result = redact_reason("secret")
    assert result == "[REDACTED]"

    monkeypatch.undo()
    assert redact_reason(result) == "[REDACTED]"


def test_record_client_id_included_when_provided_and_omitted_when_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    logger_instance = AuditLogger(tmp_path / "state-client-id")

    with caplog.at_level(logging.INFO, logger="t3_dispatcher.audit"):
        omitted = logger_instance.record(
            tool="t3_list_projects",
            actor="local-unauthenticated",
            auth_method="none",
            decision="allow",
            duration_ms=2,
        )
        explicit_none = logger_instance.record(
            tool="t3_list_projects",
            actor="local-unauthenticated",
            auth_method="none",
            client_id=None,
            decision="allow",
            duration_ms=3,
        )
        present = logger_instance.record(
            tool="t3_list_projects",
            actor="aquiles",
            auth_method="bearer",
            client_id="aquiles",
            decision="deny",
            reason="Bearer client is not authorized by client policy",
            duration_ms=4,
        )

    assert "client_id" not in omitted
    assert "client_id" not in explicit_none
    assert present["client_id"] == "aquiles"

    stored = [
        json.loads(line)
        for line in logger_instance.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(stored) == 3
    assert "client_id" not in stored[0]
    assert "client_id" not in stored[1]
    assert stored[2]["client_id"] == "aquiles"
    assert len(caplog.records) == 3
    assert json.loads(caplog.records[2].getMessage())["client_id"] == "aquiles"


def test_record_auth_source_included_when_valid_and_omitted_when_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    logger_instance = AuditLogger(tmp_path / "state-auth-source")

    with caplog.at_level(logging.INFO, logger="t3_dispatcher.audit"):
        omitted = logger_instance.record(
            tool="t3_list_projects",
            actor="aquiles",
            auth_method="bearer",
            client_id="aquiles",
            decision="allow",
            duration_ms=2,
        )
        explicit_none = logger_instance.record(
            tool="t3_list_projects",
            actor="aquiles",
            auth_method="bearer",
            client_id="aquiles",
            auth_source=None,
            decision="allow",
            duration_ms=2,
        )
        bearer_src = logger_instance.record(
            tool="t3_list_projects",
            actor="aquiles",
            auth_method="bearer",
            client_id="aquiles",
            auth_source="static_bearer",
            decision="allow",
            duration_ms=3,
        )
        oauth_src = logger_instance.record(
            tool="t3_list_projects",
            actor="jeff",
            auth_method="github_oauth",
            client_id="42",
            auth_source="github_oauth",
            decision="allow",
            duration_ms=4,
        )

    assert "auth_source" not in omitted
    assert "auth_source" not in explicit_none
    assert bearer_src["auth_source"] == "static_bearer"
    assert oauth_src["auth_source"] == "github_oauth"

    stored = [
        json.loads(line)
        for line in logger_instance.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(stored) == 4
    assert "auth_source" not in stored[0]
    assert "auth_source" not in stored[1]
    assert stored[2]["auth_source"] == "static_bearer"
    assert stored[3]["auth_source"] == "github_oauth"
    assert len(caplog.records) == 4
    assert json.loads(caplog.records[2].getMessage())["auth_source"] == "static_bearer"
    assert json.loads(caplog.records[3].getMessage())["auth_source"] == "github_oauth"


@pytest.mark.parametrize(
    "bad_auth_source",
    [
        "",
        "   ",
        "bad\nline",
        "bad\rline",
        "a" * 65,
        "bad:colon",
        "ghp_1234567890abcdef",
        "Bearer secret123",
        "Bearer:secret123",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
        123,
    ],
)
def test_record_auth_source_rejects_invalid_and_secret_values(
    tmp_path: Path, bad_auth_source: Any
) -> None:
    logger_instance = AuditLogger(tmp_path / "state-bad-auth-source")
    with pytest.raises(ValueError):
        logger_instance.record(
            tool="t3_list_projects",
            actor="invalid-identity",
            auth_method="invalid_multiauth",
            auth_source=bad_auth_source,
            decision="deny",
            duration_ms=1,
        )
    assert not logger_instance.path.exists()


def test_record_client_id_redaction_preserves_safe_ids_and_omits_unsafe_or_secret_values(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    logger_instance = AuditLogger(tmp_path / "state-client-id-redaction")
    unsafe_values = (
        "Bearer secret123",
        "Bearer:secret456",
        "ghp_1234567890abcdef",
        "sk-ant-api03-abcdef123456",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
        "bad\nline",
        "ops team",
    )

    with caplog.at_level(logging.INFO, logger="t3_dispatcher.audit"):
        ok_a = logger_instance.record(
            tool="t3_list_projects",
            actor="aquiles",
            auth_method="bearer",
            client_id="aquiles",
            decision="allow",
            duration_ms=1,
        )
        ok_b = logger_instance.record(
            tool="t3_list_projects",
            actor="jeff",
            auth_method="github_oauth",
            client_id="42",
            decision="allow",
            duration_ms=1,
        )
        unsafe_entries = [
            logger_instance.record(
                tool="t3_list_projects",
                actor="invalid-identity",
                auth_method="invalid_multiauth",
                client_id=bad_cid,
                decision="deny",
                duration_ms=1,
            )
            for bad_cid in unsafe_values
        ]

    assert ok_a["client_id"] == "aquiles"
    assert ok_b["client_id"] == "42"
    for entry in unsafe_entries:
        assert "client_id" not in entry

    file_text = logger_instance.path.read_text(encoding="utf-8")
    log_text = "\n".join(r.getMessage() for r in caplog.records)
    for text in (file_text, log_text):
        for secret in (
            "secret123",
            "secret456",
            "ghp_1234567890abcdef",
            "sk-ant-api03-abcdef123456",
            "eyJhbGciOiJIUzI1NiJ9",
            "bad\\nline",
            "ops team",
        ):
            assert secret not in text


def test_redact_reason_parity_with_contains_secret_pattern_for_jwt_and_bearer_kv(
    tmp_path: Path,
) -> None:
    from t3_dispatcher.audit import contains_secret_pattern
    from t3_dispatcher.policy import PolicyError
    from t3_dispatcher.server import _audit_policy_reason

    samples = (
        ("Bearer secret123", ("secret123",)),
        ("Bearer:secret456", ("secret456",)),
        ("Bearer=secret789", ("secret789",)),
        ("Bearer : secret000", ("secret000",)),
        ('Bearer: "my secret val"', ("my secret val",)),
        ("ghp_1234567890abcdef", ("ghp_1234567890abcdef",)),
        ("sk-ant-api03-abcdef123456", ("sk-ant-api03-abcdef123456",)),
        (
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
            ("eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxIn0"),
        ),
        (
            "eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0.",
            ("eyJhbGciOiJub25lIn0", "eyJzdWIiOiIxIn0"),
        ),
    )

    # Degenerate Bearer KV forms continue to be rejected by contains_secret_pattern.
    assert contains_secret_pattern("Bearer:") is True
    assert contains_secret_pattern("Bearer:[REDACTED]") is True

    logger_instance = AuditLogger(tmp_path / "state-parity")
    all_forbidden: list[str] = []
    for sample, forbidden in samples:
        assert contains_secret_pattern(sample) is True
        once = redact_reason(sample)
        assert once != sample
        assert redact_reason(once) == once
        for secret in forbidden:
            assert secret not in once
            all_forbidden.append(secret)

        reason = _audit_policy_reason(PolicyError(f"Denied detail: {sample}"))
        entry = logger_instance.record(
            tool="t3_start_thread",
            actor="aquiles",
            auth_method="bearer",
            client_id="aquiles",
            decision="deny",
            reason=reason,
            duration_ms=1,
        )
        assert redact_reason(entry["reason"]) == entry["reason"]
        for secret in forbidden:
            assert secret not in entry["reason"]

    file_text = logger_instance.path.read_text(encoding="utf-8")
    for secret in all_forbidden:
        assert secret not in file_text


def test_record_omits_unsafe_or_secret_thread_id_and_project_id(
    tmp_path: Path,
) -> None:
    logger_instance = AuditLogger(tmp_path / "state-safe-ids")
    unsafe_ids = (
        "ghp_testfixtureonly",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
        "eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0.",
        "Bearer:secret456",
        "bad id",
        "bad\nid",
        "bad\x00id",
        "x" * 257,
    )

    for bad_id in unsafe_ids:
        entry = logger_instance.record(
            tool="t3_get_thread",
            actor="aquiles",
            auth_method="bearer",
            client_id="aquiles",
            project_id=bad_id,
            thread_id=bad_id,
            decision="deny",
            duration_ms=1,
        )
        assert "project_id" not in entry
        assert "thread_id" not in entry

    valid_pairs = (
        ("p-bruno-only", "th-bruno"),
        ("proj:creator-new", "a" * 256),
    )
    for pid, tid in valid_pairs:
        entry = logger_instance.record(
            tool="t3_get_thread",
            actor="aquiles",
            auth_method="bearer",
            client_id="aquiles",
            project_id=pid,
            thread_id=tid,
            decision="allow",
            duration_ms=1,
        )
        assert entry["project_id"] == pid
        assert entry["thread_id"] == tid

    file_text = logger_instance.path.read_text(encoding="utf-8")
    for secret in (
        "ghp_testfixtureonly",
        "eyJhbGciOiJIUzI1NiJ9",
        "eyJhbGciOiJub25lIn0",
        "secret456",
        "bad id",
        "bad\\nid",
        "bad\\u0000id",
        "x" * 257,
    ):
        assert secret not in file_text

    records = [
        json.loads(line)
        for line in file_text.splitlines()
        if line.strip()
    ]
    assert len(records) == len(unsafe_ids) + len(valid_pairs)
    for rec in records[: len(unsafe_ids)]:
        assert "project_id" not in rec
        assert "thread_id" not in rec
    assert records[-2]["project_id"] == "p-bruno-only"
    assert records[-2]["thread_id"] == "th-bruno"
    assert records[-1]["project_id"] == "proj:creator-new"
    assert records[-1]["thread_id"] == "a" * 256


def test_redact_reason_composite_bearer_kv_and_identity_errors(tmp_path: Path) -> None:
    from t3_dispatcher.audit import contains_secret_pattern
    from t3_dispatcher.policy import PolicyError
    from t3_dispatcher.server import _IDENTITY_POLICY_ERRORS, _audit_policy_reason

    composite_samples = (
        ("token:Bearer :SECRET123", ("SECRET123",)),
        ("token:Bearer : SECRET123", ("SECRET123",)),
        ("token:Bearer:SECRET123", ("SECRET123",)),
        ("token:Bearer=SECRET123", ("SECRET123",)),
        ("token:Bearer SECRET123", ("SECRET123",)),
        ('token:Bearer: "my secret val"', ("my secret val",)),
        ("secret=Bearer :SECRET123", ("SECRET123",)),
        ("Authorization: Bearer :SECRET123", ("SECRET123",)),
        ("Authorization: Bearer : SECRET123", ("SECRET123",)),
        ('Authorization: Bearer: "my secret val"', ("my secret val",)),
        ("Bearer : secret000", ("secret000",)),
        ("Bearer:secret456", ("secret456",)),
        ("Bearer=secret789", ("secret789",)),
        ("Bearer secret123", ("secret123",)),
        (
            "AKIA1234567890123456bearer:secret999",
            ("AKIA1234567890123456", "secret999"),
        ),
        ("Bearer Authorization: Basic dXNlcjpwYXNz", ("dXNlcjpwYXNz",)),
        ("Bearer: Authorization: Basic dXNlcjpwYXNz", ("dXNlcjpwYXNz",)),
        ("upstream rejected Bearer Authorization: SECRET123", ("SECRET123",)),
        ("Bearer token: SECRET123", ("SECRET123",)),
        ("Bearer: token: SECRET123", ("SECRET123",)),
        ("Bearer password=SECRET123", ("SECRET123",)),
        ("Authorization: token=SECRET123", ("SECRET123",)),
        ("Cookie: session=abc; Bearer :SECRET123", ("session=abc", "SECRET123")),
        ("token=https://user:SECRET123@example.com", ("SECRET123",)),
        ("Bearer https://user:SECRET123@example.com", ("SECRET123",)),
        ("Bearer: Bearer= SECRET123", ("SECRET123",)),
        ("token: secret= SECRET123", ("SECRET123",)),
        ("Authorization: Authorization: Basic SECRET123", ("SECRET123",)),
        ("Authorization: Basic Authorization:Basic SECRET123", ("SECRET123",)),
        ("Bearer Bearer SECRET123", ("SECRET123",)),
        ('https://password="foo@example.com SECRET123"', ("foo@example.com", "SECRET123")),
        ('https://bearer:"foo@example.com SECRET123"', ("foo@example.com", "SECRET123")),
        ("https://cookie:a@example.com; session=SECRET123", ("SECRET123",)),
        (
            "https://token=foo@example.com/path?password=SECRET123",
            ("token=foo", "SECRET123"),
        ),
    )

    assert redact_reason("Bearer Authorization: Basic dXNlcjpwYXNz") == (
        "Bearer [REDACTED] [REDACTED]"
    )
    assert redact_reason("Bearer: Authorization: Basic dXNlcjpwYXNz") == (
        "Bearer: [REDACTED] [REDACTED]"
    )
    assert redact_reason("https://token=foo@example.com/path?password=SECRET123") == (
        "https://[REDACTED]@example.com/path?password=[REDACTED]"
    )

    logger_instance = AuditLogger(tmp_path / "state-composite-bearer")
    all_forbidden: list[str] = []
    for raw, forbidden in composite_samples:
        assert contains_secret_pattern(raw) is True
        once = redact_reason(raw)
        assert once != raw
        assert redact_reason(once) == once
        for secret in forbidden:
            assert secret not in once, f"leaked {secret!r} from {raw!r} -> {once!r}"
            all_forbidden.append(secret)

        entry = logger_instance.record(
            tool="t3_start_thread",
            actor="aquiles",
            auth_method="bearer",
            client_id="aquiles",
            decision="error",
            reason=f"upstream rejected {raw}",
            duration_ms=1,
        )
        assert redact_reason(entry["reason"]) == entry["reason"]
        for secret in forbidden:
            assert secret not in entry["reason"]

    file_text = logger_instance.path.read_text(encoding="utf-8")
    for secret in all_forbidden:
        assert secret not in file_text

    assert len(_IDENTITY_POLICY_ERRORS) == 5
    for err in sorted(_IDENTITY_POLICY_ERRORS):
        assert _audit_policy_reason(PolicyError(err), message="authorized") == err
        assert redact_reason(err) == err
        entry = logger_instance.record(
            tool="t3_start_thread",
            actor="invalid-identity",
            auth_method="invalid_multiauth",
            decision="deny",
            reason=_audit_policy_reason(PolicyError(err), message="authorized"),
            message="authorized",
            duration_ms=1,
        )
        assert entry["reason"] == err


def test_linear_jwt_redaction_edge_cases_and_large_adversarial_inputs() -> None:
    from t3_dispatcher.audit import contains_secret_pattern, is_safe_logical_client_id

    jwt_1 = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig1"
    jwt_2 = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIyIn0.sig2"
    jwt_nosig = "eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0."

    positive_cases = (
        ("c.eyJaaaa.eyJbbbb.sig", "c.[REDACTED_TOKEN]", ("eyJaaaa", "eyJbbbb")),
        ("eyJaaaa.bbbb.sig", "[REDACTED_TOKEN]", ("eyJaaaa", "bbbb", "sig")),
        (
            f"bot_{jwt_1}",
            "bot_[REDACTED_TOKEN]",
            ("eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxIn0", "sig1"),
        ),
        (
            jwt_nosig,
            "[REDACTED_TOKEN]",
            ("eyJhbGciOiJub25lIn0", "eyJzdWIiOiIxIn0"),
        ),
        (
            f"{jwt_1}.extra",
            "[REDACTED_TOKEN].extra",
            ("eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxIn0", "sig1"),
        ),
        (
            "eyJeyJaaaa.eyJbbbb.sig",
            "[REDACTED_TOKEN]",
            ("eyJeyJaaaa", "eyJbbbb"),
        ),
        (
            f"({jwt_1})",
            "([REDACTED_TOKEN])",
            ("eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxIn0", "sig1"),
        ),
        (
            f'"{jwt_1}"',
            '"[REDACTED_TOKEN]"',
            ("eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxIn0", "sig1"),
        ),
        (
            f"first={jwt_1} second={jwt_2}",
            "first=[REDACTED_TOKEN] second=[REDACTED_TOKEN]",
            ("eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxIn0", "eyJzdWIiOiIyIn0", "sig1", "sig2"),
        ),
    )
    for raw, expected, forbidden in positive_cases:
        assert contains_secret_pattern(raw) is True
        once = redact_reason(raw)
        assert once == expected
        assert redact_reason(once) == once
        for secret in forbidden:
            assert secret not in once

    assert is_safe_logical_client_id("eyJaaaa.bbbb.sig") is False

    # Header shorter than 7 chars ("eyJ" + 3 chars) or 2nd segment shorter than 4 chars is not a JWT.
    for false_jwt in ("eyJaaa.eyJbbbb.sig", "eyJaaaa.bbb.sig"):
        assert contains_secret_pattern(false_jwt) is False
        assert redact_reason(false_jwt) == false_jwt
        assert is_safe_logical_client_id(false_jwt) is True

    def _median_process_ns(fn: Any, payload: str, rounds: int = 5) -> float:
        fn(payload)
        samples: list[int] = []
        for _ in range(rounds):
            t0 = time.process_time_ns()
            fn(payload)
            samples.append(time.process_time_ns() - t0)
        return float(statistics.median(samples))

    builders = (
        ("eyJaaaa*", lambda n: "eyJaaaa" * (n // 7)),
        ("eyJ*", lambda n: "eyJ" * (n // 3)),
        ("eyJaaaa.+eyJaaaa*", lambda n: "eyJaaaa." + ("eyJaaaa" * ((n - 8) // 7))),
        ("eyJaaa.*", lambda n: "eyJaaa." * (n // 7)),
    )
    for label, build in builders:
        in_16k = build(16_384)
        in_64k = build(65_536)
        assert redact_reason(in_64k) == in_64k
        assert contains_secret_pattern(in_64k) is False

        for fn_name, fn in (
            ("redact_reason", redact_reason),
            ("contains_secret_pattern", contains_secret_pattern),
        ):
            med_16k = _median_process_ns(fn, in_16k)
            med_64k = _median_process_ns(fn, in_64k)
            elapsed_64k_s = med_64k / 1e9
            ratio_64k_16k = med_64k / max(med_16k, 1.0)
            assert elapsed_64k_s < 0.5, (
                f"{fn_name} took {elapsed_64k_s:.3f}s for 64 KiB {label}"
            )
            assert ratio_64k_16k < 8.0, (
                f"{fn_name} scaled super-linearly ({ratio_64k_16k:.2f}x for 4x size) on {label}"
            )


def test_redact_reason_cross_pattern_cartesian_product_has_zero_leaks() -> None:
    from t3_dispatcher.audit import contains_secret_pattern

    kv_prefixes = (
        "Bearer:",
        "Bearer=",
        "token:",
        "secret=",
        "password=",
        "api_key:",
        "client_secret:",
    )
    first_forms: list[str] = ["Bearer ", "Authorization: Basic "]
    for prefix in ("Authorization:", *kv_prefixes):
        first_forms.append(prefix)
        first_forms.append(f"{prefix} ")

    second_forms: list[str] = [
        "Bearer SECRET123",
        "Authorization:SECRET123",
        "Authorization: SECRET123",
        "Authorization:Basic SECRET123",
        "Authorization: Basic SECRET123",
    ]
    for prefix in kv_prefixes:
        for sep in ("", " "):
            for val in ("SECRET123", '"my SECRET123"', "'my SECRET123'"):
                second_forms.append(f"{prefix}{sep}{val}")

    checked = 0
    for p_i in first_forms:
        for p_j in second_forms:
            raw = f"{p_i}{p_j}"
            out = redact_reason(raw)
            assert contains_secret_pattern(raw) is True, f"missed detection for {raw!r}"
            assert "SECRET123" not in out, f"leaked SECRET123 from {raw!r} -> {out!r}"
            assert redact_reason(out) == out, f"non-idempotent for {raw!r} -> {out!r}"
            checked += 1

    assert checked == len(first_forms) * len(second_forms)


def test_redact_reason_adjacent_tokens_and_unmasked_post_token_prefixes(
    tmp_path: Path,
) -> None:
    from t3_dispatcher.audit import contains_secret_pattern

    # QA-R4-1 (M25-adj): back-to-back known tokens keep distinct token placeholders.
    adjacent_akia = ("AKIA" + "1" * 16) * 2
    assert contains_secret_pattern(adjacent_akia) is True
    adj_out = redact_reason(adjacent_akia)
    assert adj_out == "[REDACTED_TOKEN]" * 2
    assert redact_reason(adj_out) == adj_out

    # Monotonicity guards (M27-nonmono): original-text contextual scan must be preserved.
    monotonicity_cases = (
        ('sk-ant-api03-123456;token="a b SECRET123"', "[REDACTED_TOKEN][REDACTED]"),
        ("Authorization: AKIA1234567890123456 SECRET123", "Authorization: [REDACTED]"),
    )
    for raw, expected in monotonicity_cases:
        assert contains_secret_pattern(raw) is True
        once = redact_reason(raw)
        assert once == expected
        assert "SECRET123" not in once
        assert redact_reason(once) == once

    # Four literal Nestor cases (M26): unit redaction, idempotence, detection, and JSONL persistence.
    nestor_cases = (
        (
            "secret= token= AKIA1234567890123456Bearer SECRET123",
            "secret= [REDACTED] [REDACTED] [REDACTED]",
        ),
        (
            "token= AKIA1234567890123456Bearer SECRET123",
            "token= [REDACTED] [REDACTED]",
        ),
        (
            "secret= token= SECRET123",
            "secret= [REDACTED] [REDACTED]",
        ),
        (
            "AKIA1234567890123456Bearer SECRET123",
            "[REDACTED_TOKEN]Bearer [REDACTED]",
        ),
    )
    logger_instance = AuditLogger(tmp_path / "state-nestor-r5")
    for raw, expected in nestor_cases:
        assert contains_secret_pattern(raw) is True
        once = redact_reason(raw)
        assert once == expected
        assert redact_reason(once) == once
        assert "SECRET123" not in once
        assert "AKIA1234567890123456" not in once

        entry = logger_instance.record(
            tool="t3_start_thread",
            actor="aquiles",
            auth_method="bearer",
            client_id="aquiles",
            decision="error",
            reason=f"upstream rejected {raw}",
            duration_ms=1,
        )
        assert redact_reason(entry["reason"]) == entry["reason"]
        assert "SECRET123" not in entry["reason"]
        assert "AKIA1234567890123456" not in entry["reason"]

    file_text = logger_instance.path.read_text(encoding="utf-8")
    assert "SECRET123" not in file_text
    assert "AKIA1234567890123456" not in file_text

    # Adjacent token x post-token contextual prefix x outer KV matrix.
    tokens = (
        "AKIA1234567890123456",
        "ASIA1234567890123456",
        "sk-ant-api03-123456;",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig;",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig.",
    )
    prefixes = (
        "Bearer SECRET123",
        "Bearer:SECRET123",
        "Bearer=SECRET123",
        "Bearer : SECRET123",
        "Authorization: Basic SECRET123",
        "token=SECRET123",
        'password="a b SECRET123"',
        "Cookie: session=SECRET123",
    )
    outers = ("", "token= ", "secret= token= ")

    checked = 0
    for outer in outers:
        for tok in tokens:
            for prefix in prefixes:
                raw = f"{outer}{tok}{prefix}"
                assert contains_secret_pattern(raw) is True, f"missed detection for {raw!r}"
                out = redact_reason(raw)
                assert "SECRET123" not in out, f"leaked SECRET123 from {raw!r} -> {out!r}"
                assert redact_reason(out) == out, f"non-idempotent for {raw!r} -> {out!r}"
                checked += 1

    assert checked == len(outers) * len(tokens) * len(prefixes)
