from __future__ import annotations

import asyncio
import copy
import json
import os
import stat
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import t3_dispatcher.idempotency as idempotency_mod
from t3_dispatcher.idempotency import (
    IdempotencyConflictError,
    IdempotencyError,
    IdempotencyInFlightError,
    IdempotencyPostExecutionError,
    IdempotencyPreEffectError,
    IdempotencyRollbackError,
    IdempotencyStore,
    IdempotencyStoreCorruptedError,
    IdempotencyUncertainExecutionError,
    _redact_free_text,
    _redact_free_text_metadata_tokens,
    _redact_message_text,
    build_idempotency_scope,
    compute_start_thread_fingerprint,
    sanitize_start_thread_response,
    validate_idempotency_key,
)
from t3_dispatcher.policy import PolicyError


def test_exception_hierarchy() -> None:
    assert issubclass(IdempotencyError, PolicyError)
    assert issubclass(IdempotencyConflictError, IdempotencyError)
    assert issubclass(IdempotencyInFlightError, IdempotencyError)
    assert issubclass(IdempotencyPostExecutionError, RuntimeError)
    assert issubclass(IdempotencyStoreCorruptedError, RuntimeError)
    assert issubclass(IdempotencyRollbackError, OSError)
    assert IdempotencyRollbackError.rollback_failed is True
    assert issubclass(IdempotencyPreEffectError, RuntimeError)
    assert IdempotencyPreEffectError.before_effect is True
    assert issubclass(IdempotencyUncertainExecutionError, RuntimeError)


@pytest.mark.parametrize(
    "key",
    [
        "req-1",
        "job_2026:1.2",
        "0",
        "A" * 128,
        "a1.b2_c3:d4-e5",
    ],
)
def test_validate_idempotency_key_accepts_valid_keys(key: str) -> None:
    assert validate_idempotency_key(key) == key


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        " ",
        " key",
        "key ",
        "key\t",
        "key\n",
        "key\r",
        "key with space",
        "key\x00",
        "key\x1f",
        "key\x7f",
        "../escape",
        "a..b",
        "a/b",
        "a\\b",
        ".hidden",
        "-dash",
        "_under",
        ":colon",
        "a" * 129,
        "café",
        None,
        123,
        b"req-1",
    ],
)
def test_validate_idempotency_key_rejects_invalid_keys(bad_key: Any) -> None:
    with pytest.raises(IdempotencyError):
        validate_idempotency_key(bad_key)


def test_replay_returns_isolated_copy_without_duplicating_lines_and_keeps_modes(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    store = IdempotencyStore(state_dir)
    secret_message = "TOP_SECRET_MESSAGE_BODY_NEVER_PERSIST"
    fp = compute_start_thread_fingerprint(
        project_id="p-1",
        message=secret_message,
        title="Build",
        generate_title=False,
        provider="claudeAgent_team",
        model="claude-opus-5-5",
        options=["effort=medium"],
        worktree=None,
        branch="main",
    )

    assert store.lookup("actor-a", "req-1", fp) is None
    assert not store.path.exists()

    original_response = {
        "threadId": "thread-1",
        "projectId": "p-1",
        "nested": {"items": [1, 2]},
    }
    recorded = store.record("actor-a", "req-1", "p-1", fp, original_response)
    assert recorded == original_response

    # Mutating caller's input or returned dict must not affect subsequent replays.
    original_response["nested"]["items"].append(99)
    recorded["nested"]["items"].append(100)

    replayed_1 = store.lookup("actor-a", "req-1", fp)
    assert replayed_1 == {
        "threadId": "thread-1",
        "projectId": "p-1",
        "nested": {"items": [1, 2]},
    }
    replayed_1["nested"]["items"].append(200)

    replayed_2 = store.lookup("actor-a", "req-1", fp)
    assert replayed_2 == {
        "threadId": "thread-1",
        "projectId": "p-1",
        "nested": {"items": [1, 2]},
    }

    # Recording the same (actor, key, fingerprint) again does not append a duplicate line.
    recorded_again = store.record(
        "actor-a", "req-1", "p-1", fp, {"threadId": "thread-should-not-replace"}
    )
    assert recorded_again == {
        "threadId": "thread-1",
        "projectId": "p-1",
        "nested": {"items": [1, 2]},
    }

    raw_text = store.path.read_text(encoding="utf-8")
    assert secret_message not in raw_text
    lines = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["schema_version"] == "1.0"
    assert lines[0]["actor"] == "actor-a"
    assert lines[0]["idempotency_key"] == "req-1"
    assert lines[0]["project_id"] == "p-1"
    assert lines[0]["request_sha256"] == fp
    assert "ts_utc" in lines[0]

    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    ("field", "override"),
    [
        ("project_id", "p-other"),
        ("message", "different prompt"),
        ("title", "Different title"),
        ("generate_title", True),
        ("provider", "other-provider"),
        ("model", "other-model"),
        ("options", ["effort=high"]),
        ("worktree", "wt-2"),
        ("branch", "feat/other"),
    ],
)
def test_conflict_detected_on_any_changed_field(
    tmp_path: Path, field: str, override: Any
) -> None:
    store = IdempotencyStore(tmp_path / "state")
    base_kwargs: dict[str, Any] = {
        "project_id": "p-1",
        "message": "original prompt",
        "title": "Title",
        "generate_title": False,
        "provider": "claudeAgent_team",
        "model": "claude-opus-5-5",
        "options": ["effort=medium"],
        "worktree": "wt-1",
        "branch": "main",
    }
    base_fp = compute_start_thread_fingerprint(**base_kwargs)
    store.record("actor-a", "req-conflict", "p-1", base_fp, {"threadId": "th-1"})

    changed_kwargs = dict(base_kwargs)
    changed_kwargs[field] = override
    changed_fp = compute_start_thread_fingerprint(**changed_kwargs)
    assert changed_fp != base_fp

    with pytest.raises(IdempotencyConflictError):
        store.lookup("actor-a", "req-conflict", changed_fp)

    with pytest.raises(IdempotencyConflictError):
        store.record(
            "actor-a",
            "req-conflict",
            changed_kwargs["project_id"],
            changed_fp,
            {"threadId": "th-2"},
        )


def test_actor_isolation_prevents_collision_and_cross_actor_leak(tmp_path: Path) -> None:
    store = IdempotencyStore(tmp_path / "state")
    fp_a = compute_start_thread_fingerprint(project_id="p-a", message="actor a secret")
    fp_b = compute_start_thread_fingerprint(project_id="p-b", message="actor b secret")

    store.record("actor-a", "shared-key", "p-a", fp_a, {"threadId": "th-a"})

    # Actor B does not see Actor A's entry and does not hit conflict with Actor A's fingerprint.
    assert store.lookup("actor-b", "shared-key", fp_b) is None
    assert store.lookup("actor-b", "shared-key", fp_a) is None

    store.record("actor-b", "shared-key", "p-b", fp_b, {"threadId": "th-b"})

    assert store.lookup("actor-a", "shared-key", fp_a) == {"threadId": "th-a"}
    assert store.lookup("actor-b", "shared-key", fp_b) == {"threadId": "th-b"}


def test_filesystem_security_rejects_state_dir_symlink(tmp_path: Path) -> None:
    real_dir = tmp_path / "real-state"
    real_dir.mkdir(mode=0o700)
    symlink_dir = tmp_path / "link-state"
    symlink_dir.symlink_to(real_dir)

    store = IdempotencyStore(symlink_dir)
    fp = compute_start_thread_fingerprint(project_id="p-1", message="hi")

    with pytest.raises(PermissionError):
        store.lookup("actor-a", "req-1", fp)
    with pytest.raises(PermissionError):
        store.record("actor-a", "req-1", "p-1", fp, {"threadId": "th-1"})

    # Dangling state_dir symlink must also be rejected.
    dangling_dir = tmp_path / "dangling-state"
    dangling_dir.symlink_to(tmp_path / "nonexistent-dir")
    dangling_store = IdempotencyStore(dangling_dir)
    with pytest.raises(PermissionError):
        dangling_store.lookup("actor-a", "req-1", fp)
    with pytest.raises(PermissionError):
        dangling_store.record("actor-a", "req-1", "p-1", fp, {"threadId": "th-1"})


def test_filesystem_security_rejects_store_symlink_dangling_hardlink_modes_and_dir(
    tmp_path: Path,
) -> None:
    fp = compute_start_thread_fingerprint(project_id="p-1", message="hi")

    # 1. Symlink to existing 0600 file.
    state_sym = tmp_path / "state-sym"
    state_sym.mkdir(mode=0o700)
    target_file = tmp_path / "target.jsonl"
    target_file.write_text("", encoding="utf-8")
    os.chmod(target_file, 0o600)
    (state_sym / "idempotency.jsonl").symlink_to(target_file)
    store_sym = IdempotencyStore(state_sym)
    with pytest.raises(PermissionError):
        store_sym.lookup("actor-a", "req-1", fp)
    with pytest.raises(PermissionError):
        store_sym.record("actor-a", "req-1", "p-1", fp, {"threadId": "th-1"})

    # 2. Dangling symlink.
    state_dangling = tmp_path / "state-dangling"
    state_dangling.mkdir(mode=0o700)
    dangling_target = tmp_path / "should-never-be-created.jsonl"
    (state_dangling / "idempotency.jsonl").symlink_to(dangling_target)
    store_dangling = IdempotencyStore(state_dangling)
    with pytest.raises(PermissionError):
        store_dangling.lookup("actor-a", "req-1", fp)
    with pytest.raises(PermissionError):
        store_dangling.record("actor-a", "req-1", "p-1", fp, {"threadId": "th-1"})
    assert not dangling_target.exists()

    # 3. Hard link (st_nlink > 1).
    state_hl = tmp_path / "state-hl"
    state_hl.mkdir(mode=0o700)
    hl_file = state_hl / "idempotency.jsonl"
    hl_file.write_text("", encoding="utf-8")
    os.chmod(hl_file, 0o600)
    os.link(hl_file, tmp_path / "hardlink-copy.jsonl")
    store_hl = IdempotencyStore(state_hl)
    with pytest.raises(PermissionError):
        store_hl.lookup("actor-a", "req-1", fp)
    with pytest.raises(PermissionError):
        store_hl.record("actor-a", "req-1", "p-1", fp, {"threadId": "th-1"})

    # 4. Insecure modes 0644 and 0640.
    for bad_mode in (0o644, 0o640):
        state_mode = tmp_path / f"state-mode-{oct(bad_mode)}"
        state_mode.mkdir(mode=0o700)
        mode_file = state_mode / "idempotency.jsonl"
        mode_file.write_text("", encoding="utf-8")
        os.chmod(mode_file, bad_mode)
        store_mode = IdempotencyStore(state_mode)
        with pytest.raises(PermissionError):
            store_mode.lookup("actor-a", "req-1", fp)
        with pytest.raises(PermissionError):
            store_mode.record("actor-a", "req-1", "p-1", fp, {"threadId": "th-1"})

    # 5. Directory named idempotency.jsonl.
    state_dir_as_file = tmp_path / "state-dir-as-file"
    state_dir_as_file.mkdir(mode=0o700)
    (state_dir_as_file / "idempotency.jsonl").mkdir(mode=0o700)
    store_dir_as_file = IdempotencyStore(state_dir_as_file)
    with pytest.raises(PermissionError):
        store_dir_as_file.lookup("actor-a", "req-1", fp)
    with pytest.raises(PermissionError):
        store_dir_as_file.record("actor-a", "req-1", "p-1", fp, {"threadId": "th-1"})


@pytest.mark.parametrize(
    "corrupt_content",
    [
        "{not valid json\n",
        "[]\n",
        json.dumps({"actor": "a", "idempotency_key": "k", "request_sha256": "h"}) + "\n",
        json.dumps({"actor": "a", "idempotency_key": "k", "response": {}}) + "\n",
        json.dumps(
            {
                "actor": "a",
                "idempotency_key": "k",
                "request_sha256": "h",
                "response": "not-a-dict",
            }
        )
        + "\n",
    ],
)
def test_corrupted_store_fails_closed_with_runtime_error(
    tmp_path: Path, corrupt_content: str
) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir(mode=0o700)
    store_file = state_dir / "idempotency.jsonl"
    store_file.write_text(corrupt_content, encoding="utf-8")
    os.chmod(store_file, 0o600)

    store = IdempotencyStore(state_dir)
    fp = compute_start_thread_fingerprint(project_id="p-1", message="hi")

    with pytest.raises(RuntimeError):
        store.lookup("actor-a", "req-1", fp)
    with pytest.raises(RuntimeError):
        store.record("actor-a", "req-1", "p-1", fp, {"threadId": "th-1"})


def test_multithread_record_integrity_distinct_and_same_keys(tmp_path: Path) -> None:
    store = IdempotencyStore(tmp_path / "state")
    errors: list[BaseException] = []
    same_key_results: list[dict[str, Any]] = []
    results_lock = threading.Lock()
    barrier = threading.Barrier(8)

    shared_fp = compute_start_thread_fingerprint(project_id="p-1", message="shared")

    def worker(idx: int) -> None:
        try:
            barrier.wait()
            distinct_fp = compute_start_thread_fingerprint(
                project_id="p-1", message=f"unique-message-{idx}"
            )
            store.record(
                "actor-mt",
                f"distinct-{idx}",
                "p-1",
                distinct_fp,
                {"threadId": f"th-distinct-{idx}"},
            )
            shared_res = store.record(
                "actor-mt",
                "shared-same-key",
                "p-1",
                shared_fp,
                {"threadId": f"th-shared-{idx}"},
            )
            with results_lock:
                same_key_results.append(shared_res)
        except BaseException as exc:  # pragma: no cover - captured for assertion
            with results_lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
        assert not t.is_alive()

    assert errors == []
    assert len(same_key_results) == 8
    # All 8 threads racing on the same key must observe the single winning threadId.
    winner_ids = {r["threadId"] for r in same_key_results}
    assert len(winner_ids) == 1

    raw_lines = [
        line for line in store.path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    # 8 distinct keys + 1 shared key = 9 valid JSONL entries, zero corruption.
    assert len(raw_lines) == 9
    parsed = [json.loads(line) for line in raw_lines]
    keys = [entry["idempotency_key"] for entry in parsed]
    assert len(set(keys)) == 9
    assert "shared-same-key" in keys


@pytest.mark.asyncio
async def test_key_lock_serializes_same_key_allows_distinct_and_cleans_up(
    tmp_path: Path,
) -> None:
    store = IdempotencyStore(tmp_path / "state")
    events: list[str] = []

    async def hold_same_key(label: str, delay: float) -> None:
        async with store.key_lock("actor-a", "same-key"):
            events.append(f"enter:{label}")
            await asyncio.sleep(delay)
            events.append(f"exit:{label}")

    await asyncio.gather(
        hold_same_key("first", 0.04),
        hold_same_key("second", 0.01),
    )
    # Serialized: the first holder must exit before the second enters.
    assert events in (
        ["enter:first", "exit:first", "enter:second", "exit:second"],
        ["enter:second", "exit:second", "enter:first", "exit:first"],
    )
    assert store._key_locks == {}

    # Distinct keys must run concurrently without blocking each other.
    both_inside = asyncio.Event()
    entered_count = 0

    async def hold_distinct(key: str) -> None:
        nonlocal entered_count
        async with store.key_lock("actor-a", key):
            entered_count += 1
            if entered_count == 2:
                both_inside.set()
            await asyncio.wait_for(both_inside.wait(), timeout=1.0)

    await asyncio.gather(hold_distinct("key-1"), hold_distinct("key-2"))
    assert store._key_locks == {}

    # Cleanup also occurs when an exception is raised inside the lock.
    with pytest.raises(ValueError, match="boom"):
        async with store.key_lock("actor-a", "err-key"):
            raise ValueError("boom")
    assert store._key_locks == {}

    # Cleanup also occurs when a waiting task is cancelled before acquiring the lock.
    holder_entered = asyncio.Event()
    release_holder = asyncio.Event()

    async def holder() -> None:
        async with store.key_lock("actor-a", "cancel-key"):
            holder_entered.set()
            await release_holder.wait()

    async def waiter() -> None:
        async with store.key_lock("actor-a", "cancel-key"):
            pass  # pragma: no cover - cancelled before acquiring

    holder_task = asyncio.create_task(holder())
    await holder_entered.wait()
    waiter_task = asyncio.create_task(waiter())
    await asyncio.sleep(0)
    waiter_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter_task
    release_holder.set()
    await holder_task
    assert store._key_locks == {}


def test_partial_os_write_completes_full_jsonl_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = IdempotencyStore(tmp_path / "state")
    real_write = os.write
    write_calls = 0

    def chunked_write(fd: int, data: Any) -> int:
        nonlocal write_calls
        write_calls += 1
        return real_write(fd, bytes(data)[:7])

    monkeypatch.setattr(os, "write", chunked_write)

    fp = compute_start_thread_fingerprint(project_id="p-1", message="partial write test")
    recorded = store.record("actor-a", "partial-1", "p-1", fp, {"threadId": "th-p1"})
    assert recorded == {"threadId": "th-p1"}
    assert write_calls > 1
    assert store.lookup("actor-a", "partial-1", fp) == {"threadId": "th-p1"}


def test_store_rejects_missing_trailing_lf_and_incomplete_or_bad_digest_records(
    tmp_path: Path,
) -> None:
    fp = compute_start_thread_fingerprint(project_id="p-1", message="hello")
    valid_entry = {
        "schema_version": "1.0",
        "ts_utc": "2026-12-16T00:00:00.000+00:00",
        "actor": "actor-a",
        "idempotency_key": "req-1",
        "project_id": "p-1",
        "request_sha256": fp,
        "response": {"threadId": "th-1"},
    }

    bad_payloads = [
        # Missing trailing LF (truncated write).
        json.dumps(valid_entry, separators=(",", ":")),
        # Missing schema_version, ts_utc, project_id, and invalid digest.
        json.dumps(
            {
                "actor": "actor-a",
                "idempotency_key": "req-1",
                "request_sha256": "h",
                "response": {},
            }
        )
        + "\n",
        # Missing project_id.
        json.dumps({k: v for k, v in valid_entry.items() if k != "project_id"}) + "\n",
        # Missing schema_version.
        json.dumps({k: v for k, v in valid_entry.items() if k != "schema_version"}) + "\n",
        # Unsupported schema_version.
        json.dumps({**valid_entry, "schema_version": "2.0"}) + "\n",
        # Missing ts_utc.
        json.dumps({k: v for k, v in valid_entry.items() if k != "ts_utc"}) + "\n",
        # Non-hex / short request_sha256.
        json.dumps({**valid_entry, "request_sha256": "not-a-sha256"}) + "\n",
        # Invalid idempotency_key stored on disk.
        json.dumps({**valid_entry, "idempotency_key": "../bad"}) + "\n",
        # Empty line in the middle of the JSONL file.
        json.dumps(valid_entry, separators=(",", ":")) + "\n\n",
    ]

    for idx, content in enumerate(bad_payloads):
        state_dir = tmp_path / f"bad-{idx}"
        state_dir.mkdir(mode=0o700)
        store_file = state_dir / "idempotency.jsonl"
        store_file.write_text(content, encoding="utf-8")
        os.chmod(store_file, 0o600)
        store = IdempotencyStore(state_dir)
        with pytest.raises(RuntimeError):
            store.lookup("actor-a", "req-1", fp)
        with pytest.raises(RuntimeError):
            store.record("actor-a", "req-2", "p-1", fp, {"threadId": "th-2"})


def test_store_preserves_unicode_line_separators_roundtrip_and_raw_utf8(
    tmp_path: Path,
) -> None:
    store = IdempotencyStore(tmp_path / "state-unicode")
    fp = compute_start_thread_fingerprint(project_id="p-1", message="unicode")
    resp = {"threadId": "th-u1", "title": "A\u2028B\u2029C\x85D"}
    recorded = store.record("actor-a", "u-key-1", "p-1", fp, resp)
    assert recorded == resp
    assert store.lookup("actor-a", "u-key-1", fp) == resp

    # Also verify a pre-existing file containing literal UTF-8 U+2028/U+2029 (not escaped)
    # is parsed strictly by LF and never split on Unicode separators.
    raw_dir = tmp_path / "state-raw-unicode"
    raw_dir.mkdir(mode=0o700)
    raw_file = raw_dir / "idempotency.jsonl"
    raw_entry = {
        "schema_version": "1.0",
        "ts_utc": "2026-12-16T00:00:00.000+00:00",
        "actor": "actor-a",
        "idempotency_key": "u-key-2",
        "project_id": "p-1",
        "request_sha256": fp,
        "response": {"threadId": "th-u2", "title": "X\u2028Y\u2029Z"},
    }
    raw_file.write_bytes(
        (json.dumps(raw_entry, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
    )
    os.chmod(raw_file, 0o600)
    raw_store = IdempotencyStore(raw_dir)
    assert raw_store.lookup("actor-a", "u-key-2", fp) == {
        "threadId": "th-u2",
        "title": "X\u2028Y\u2029Z",
    }


def test_lookup_and_record_reject_permissive_state_dir_mode(tmp_path: Path) -> None:
    state_dir = tmp_path / "state-perm"
    store = IdempotencyStore(state_dir)
    fp = compute_start_thread_fingerprint(project_id="p-1", message="perm")
    store.record("actor-a", "req-1", "p-1", fp, {"threadId": "th-1"})

    for bad_mode in (0o755, 0o750):
        os.chmod(state_dir, bad_mode)
        with pytest.raises(PermissionError, match="0700"):
            store.lookup("actor-a", "req-1", fp)
        assert stat.S_IMODE(os.lstat(state_dir).st_mode) == bad_mode
        with pytest.raises(PermissionError, match="0700"):
            store.record("actor-a", "req-2", "p-1", fp, {"threadId": "th-2"})
        assert stat.S_IMODE(os.lstat(state_dir).st_mode) == bad_mode


def test_reserve_complete_abort_lifecycle_across_independent_stores(tmp_path: Path) -> None:
    state_dir = tmp_path / "state-reserve"
    store_1 = IdempotencyStore(state_dir)
    store_2 = IdempotencyStore(state_dir)

    fp_a = compute_start_thread_fingerprint(project_id="p-1", message="payload a")
    fp_b = compute_start_thread_fingerprint(project_id="p-1", message="payload b")

    # Reserve writes in_flight under flock + fsync.
    res = store_1.reserve("scope-1", "k-1", "p-1", fp_a)
    assert res.status == "reserved"
    assert res.reservation_id is not None

    # Independent store sees in_flight: same payload -> IdempotencyInFlightError, different -> conflict.
    with pytest.raises(IdempotencyInFlightError):
        store_2.reserve("scope-1", "k-1", "p-1", fp_a)
    with pytest.raises(IdempotencyInFlightError):
        store_2.lookup("scope-1", "k-1", fp_a)
    with pytest.raises(IdempotencyConflictError):
        store_2.reserve("scope-1", "k-1", "p-1", fp_b)
    with pytest.raises(IdempotencyConflictError):
        store_2.lookup("scope-1", "k-1", fp_b)

    # Complete transitions to completed; independent store now replays immediately.
    completed = store_1.complete(
        "scope-1",
        "k-1",
        "p-1",
        fp_a,
        {"threadId": "thread-1", "projectId": "p-1"},
        reservation_id=res.reservation_id,
    )
    assert completed == {"threadId": "thread-1", "projectId": "p-1"}

    replayed = store_2.reserve("scope-1", "k-1", "p-1", fp_a)
    assert replayed.status == "replayed"
    assert replayed.response == {"threadId": "thread-1", "projectId": "p-1"}

    # Abort releases an active in_flight reservation so a subsequent reserve succeeds.
    res_abort = store_1.reserve("scope-1", "k-abort", "p-1", fp_a)
    assert res_abort.reservation_id is not None
    store_1.abort("scope-1", "k-abort", "p-1", fp_a, reservation_id=res_abort.reservation_id)
    assert store_2.lookup("scope-1", "k-abort", fp_a) is None

    res_retry = store_2.reserve("scope-1", "k-abort", "p-1", fp_a)
    assert res_retry.status == "reserved"
    assert res_retry.reservation_id != res_abort.reservation_id


def test_store_rejects_foreign_uid_owner_for_dir_and_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "state-uid"
    store = IdempotencyStore(state_dir)
    fp = compute_start_thread_fingerprint(project_id="p-1", message="uid check")
    store.record("actor-a", "req-1", "p-1", fp, {"threadId": "th-1"})

    real_geteuid = os.geteuid
    monkeypatch.setattr(os, "geteuid", lambda: real_geteuid() + 1)

    with pytest.raises(PermissionError, match="owned by current user"):
        store.lookup("actor-a", "req-1", fp)
    with pytest.raises(PermissionError, match="owned by current user"):
        store.reserve("actor-a", "req-2", "p-1", fp)

    # Also verify file-level uid check independently when directory uid matches.
    monkeypatch.undo()
    real_fstat = os.fstat

    def fake_file_uid_fstat(fd: int) -> Any:
        st = real_fstat(fd)
        if stat.S_ISREG(st.st_mode):
            vals = list(st)
            vals[4] = real_geteuid() + 1  # st_uid
            return os.stat_result(vals)
        return st

    monkeypatch.setattr(os, "fstat", fake_file_uid_fstat)
    with pytest.raises(PermissionError, match="owned by current user"):
        store.lookup("actor-a", "req-1", fp)
    with pytest.raises(PermissionError, match="owned by current user"):
        store.reserve("actor-a", "req-2", "p-1", fp)


def test_store_rejects_corrupted_state_transitions(tmp_path: Path) -> None:
    fp_a = compute_start_thread_fingerprint(project_id="p-1", message="msg-a")
    fp_b = compute_start_thread_fingerprint(project_id="p-1", message="msg-b")
    base = {
        "schema_version": "1.0",
        "ts_utc": "2026-12-16T00:00:00.000+00:00",
        "actor": "actor-a",
        "idempotency_key": "req-1",
        "project_id": "p-1",
        "request_sha256": fp_a,
    }
    in_flight = {**base, "status": "in_flight", "reservation_id": "res-1"}
    completed = {
        **base,
        "status": "completed",
        "reservation_id": "res-1",
        "response": {"threadId": "th-1"},
    }
    aborted = {**base, "status": "aborted", "reservation_id": "res-1"}

    corrupt_sequences = [
        # Orphan aborted without prior in_flight.
        [aborted],
        # Duplicate active in_flight.
        [in_flight, {**base, "status": "in_flight", "reservation_id": "res-2"}],
        # Completed with wrong reservation_id.
        [in_flight, {**completed, "reservation_id": "res-wrong"}],
        # Aborted with wrong request_sha256.
        [in_flight, {**aborted, "request_sha256": fp_b}],
        # Invalid transition back to in_flight after completed.
        [in_flight, completed, {**base, "status": "in_flight", "reservation_id": "res-2"}],
        # Invalid status value.
        [{**base, "status": "unknown", "reservation_id": "res-1"}],
        # in_flight missing reservation_id.
        [{**base, "status": "in_flight"}],
        # in_flight with unexpected response payload.
        [{**in_flight, "response": {"threadId": "th-1"}}],
    ]

    for idx, seq in enumerate(corrupt_sequences):
        state_dir = tmp_path / f"corrupt-seq-{idx}"
        state_dir.mkdir(mode=0o700)
        store_file = state_dir / "idempotency.jsonl"
        content = "".join(json.dumps(item, separators=(",", ":")) + "\n" for item in seq)
        store_file.write_text(content, encoding="utf-8")
        os.chmod(store_file, 0o600)
        store = IdempotencyStore(state_dir)
        with pytest.raises(RuntimeError):
            store.lookup("actor-a", "req-1", fp_a)
        with pytest.raises(RuntimeError):
            store.reserve("actor-a", "req-2", "p-1", fp_a)


def test_sanitize_start_thread_response_preserves_structured_ids_and_redacts_title() -> None:
    raw = {
        "threadId": "thread-1",
        "projectId": "thread-proj",
        "status": "running",
        "link": "https://example.local/threads/thread-1",
        "providerInstanceId": "thread_provider",
        "model": "thread-model-1",
        "createdAt": "2026-12-16T00:00:00Z",
        "updatedAt": "2026-12-16T00:01:00Z",
        "title": "Fix thread issue",
        "echoMessage": "thread",
        "thread": {
            "threadId": "thread-1",
            "projectId": "thread-proj",
            "title": "thread",
        },
    }
    cleaned = sanitize_start_thread_response(raw, message="thread")
    assert cleaned["threadId"] == "thread-1"
    assert cleaned["projectId"] == "thread-proj"
    assert cleaned["status"] == "running"
    assert cleaned["link"] == "https://example.local/threads/thread-1"
    assert cleaned["providerInstanceId"] == "thread_provider"
    assert cleaned["model"] == "thread-model-1"
    assert cleaned["title"] == "Fix [REDACTED] issue"
    assert cleaned["thread"]["threadId"] == "thread-1"
    assert cleaned["thread"]["projectId"] == "thread-proj"
    assert cleaned["thread"]["title"] == "[REDACTED]"
    assert "echoMessage" not in cleaned


def test_build_idempotency_scope_isolates_client_and_actor_without_delimiter_collision() -> None:
    s1 = build_idempotency_scope(client_id="client-a", actor="jeff")
    s2 = build_idempotency_scope(client_id="client-b", actor="jeff")
    assert s1 != s2

    # Delimiter collisions are impossible.
    assert build_idempotency_scope(client_id="a:b", actor="c") != build_idempotency_scope(
        client_id="a", actor="b:c"
    )
    # Unauthenticated None client_id is distinct from literal "None" or empty string.
    assert build_idempotency_scope(client_id=None, actor="local") != build_idempotency_scope(
        client_id="None", actor="local"
    )
    assert build_idempotency_scope(client_id=None, actor="local") != build_idempotency_scope(
        client_id="", actor="local"
    )


def test_post_execution_error_redacts_secrets_and_prompt_text() -> None:
    err = IdempotencyPostExecutionError(
        tool="t3_start_thread",
        idempotency_key="k-1",
        persistence_error=OSError("disk full for SECRET_PROMPT token=ghp_1234567890"),
        project_id="p-1",
        thread_id="thread-1",
        message="SECRET_PROMPT",
    )
    msg = str(err)
    assert "executed=True" in msg
    assert "persistence_failed=True" in msg
    assert "thread_id=thread-1" in msg
    assert "reconciliation" in msg.lower()
    assert "SECRET_PROMPT" not in msg
    assert "ghp_1234567890" not in msg


def test_f6_fsync_failure_in_abort_rolls_back_and_keeps_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = IdempotencyStore(tmp_path / "state-f6-abort")
    fp = compute_start_thread_fingerprint(project_id="p-1", message="abort sync fail")
    res = store.reserve("scope-1", "k-f6-abort", "p-1", fp)
    assert res.reservation_id is not None

    real_fsync = os.fsync

    def failing_fsync(fd: int) -> None:
        raise OSError("sync failed")

    monkeypatch.setattr(os, "fsync", failing_fsync)
    with pytest.raises(OSError, match="sync failed"):
        store.abort("scope-1", "k-f6-abort", "p-1", fp, reservation_id=res.reservation_id)

    monkeypatch.setattr(os, "fsync", real_fsync)
    records = [
        json.loads(line)
        for line in store.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["status"] for r in records] == ["in_flight"]
    with pytest.raises(IdempotencyInFlightError):
        store.reserve("scope-1", "k-f6-abort", "p-1", fp)
    with pytest.raises(IdempotencyInFlightError):
        store.lookup("scope-1", "k-f6-abort", fp)


def test_f6_fsync_failure_in_complete_rolls_back_and_keeps_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = IdempotencyStore(tmp_path / "state-f6-complete")
    fp = compute_start_thread_fingerprint(project_id="p-1", message="complete sync fail")
    res = store.reserve("scope-1", "k-f6-complete", "p-1", fp)
    assert res.reservation_id is not None

    real_fsync = os.fsync

    def failing_fsync(fd: int) -> None:
        raise OSError("sync failed")

    monkeypatch.setattr(os, "fsync", failing_fsync)
    with pytest.raises(OSError, match="sync failed"):
        store.complete(
            "scope-1",
            "k-f6-complete",
            "p-1",
            fp,
            {"threadId": "thread-1", "projectId": "p-1"},
            reservation_id=res.reservation_id,
        )

    monkeypatch.setattr(os, "fsync", real_fsync)
    records = [
        json.loads(line)
        for line in store.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["status"] for r in records] == ["in_flight"]
    with pytest.raises(IdempotencyInFlightError):
        store.reserve("scope-1", "k-f6-complete", "p-1", fp)
    with pytest.raises(IdempotencyInFlightError):
        store.lookup("scope-1", "k-f6-complete", fp)


def test_f6_fsync_failure_in_reserve_rolls_back_and_does_not_lock_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = IdempotencyStore(tmp_path / "state-f6-reserve")
    fp = compute_start_thread_fingerprint(project_id="p-1", message="reserve sync fail")

    real_fsync = os.fsync

    def failing_fsync(fd: int) -> None:
        raise OSError("sync failed")

    monkeypatch.setattr(os, "fsync", failing_fsync)
    with pytest.raises(OSError, match="sync failed"):
        store.reserve("scope-1", "k-f6-reserve", "p-1", fp)

    monkeypatch.setattr(os, "fsync", real_fsync)
    assert store.path.read_text(encoding="utf-8") == ""
    assert store.lookup("scope-1", "k-f6-reserve", fp) is None

    res = store.reserve("scope-1", "k-f6-reserve", "p-1", fp)
    assert res.status == "reserved"
    assert res.reservation_id is not None


def test_f6_fsync_and_ftruncate_both_fail_reports_uncertain_rollback_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = IdempotencyStore(tmp_path / "state-f6-double")
    fp = compute_start_thread_fingerprint(project_id="p-1", message="double fail")
    res_complete = store.reserve("scope-1", "k-f6-double-complete", "p-1", fp)
    res_abort = store.reserve("scope-1", "k-f6-double-abort", "p-1", fp)
    assert res_complete.reservation_id is not None
    assert res_abort.reservation_id is not None

    def failing_fsync(fd: int) -> None:
        raise OSError("sync failed")

    def failing_ftruncate(fd: int, length: int) -> None:
        raise OSError("truncate failed")

    monkeypatch.setattr(os, "fsync", failing_fsync)
    monkeypatch.setattr(os, "ftruncate", failing_ftruncate)

    with pytest.raises(IdempotencyRollbackError) as exc_info:
        store.complete(
            "scope-1",
            "k-f6-double-complete",
            "p-1",
            fp,
            {"threadId": "thread-1", "projectId": "p-1"},
            reservation_id=res_complete.reservation_id,
        )
    msg = str(exc_info.value).lower()
    assert "rollback" in msg
    assert "uncertain" in msg
    assert "reconcil" in msg
    assert "remains in_flight" not in msg

    post_err = IdempotencyPostExecutionError(
        tool="t3_start_thread",
        idempotency_key="k-f6-double-complete",
        persistence_error=exc_info.value,
        project_id="p-1",
        thread_id="thread-1",
        message="double fail",
    )
    post_msg = str(post_err).lower()
    assert post_err.rollback_failed is True
    assert "rollback" in post_msg
    assert "uncertain" in post_msg
    assert "remains in_flight" not in post_msg

    # Verify abort() double failure on a fresh store also raises IdempotencyRollbackError.
    store_abort = IdempotencyStore(tmp_path / "state-f6-double-abort")
    monkeypatch.undo()
    res_a = store_abort.reserve("scope-1", "k-f6-double-abort", "p-1", fp)
    assert res_a.reservation_id is not None
    monkeypatch.setattr(os, "fsync", failing_fsync)
    monkeypatch.setattr(os, "ftruncate", failing_ftruncate)
    with pytest.raises(IdempotencyRollbackError) as abort_exc_info:
        store_abort.abort(
            "scope-1",
            "k-f6-double-abort",
            "p-1",
            fp,
            reservation_id=res_a.reservation_id,
        )
    abort_msg = str(abort_exc_info.value).lower()
    assert "rollback" in abort_msg
    assert "uncertain" in abort_msg
    assert "remains in_flight" not in abort_msg


def test_f8_parser_rejects_contradictory_and_duplicate_completed_entries(
    tmp_path: Path,
) -> None:
    fp = compute_start_thread_fingerprint(project_id="p-1", message="f8 payload")
    base = {
        "schema_version": "1.0",
        "ts_utc": "2026-12-16T00:00:00.000+00:00",
        "actor": "actor-a",
        "idempotency_key": "req-f8",
        "project_id": "p-1",
        "request_sha256": fp,
    }
    in_flight = {**base, "status": "in_flight", "reservation_id": "res-1"}
    completed_1 = {
        **base,
        "status": "completed",
        "reservation_id": "res-1",
        "response": {"threadId": "thread-1"},
    }
    completed_contradictory = {
        **base,
        "status": "completed",
        "reservation_id": "res-2",
        "response": {"threadId": "thread-2"},
    }
    legacy_completed_1 = {**base, "status": "completed", "response": {"threadId": "thread-1"}}
    legacy_completed_2 = {**base, "status": "completed", "response": {"threadId": "thread-2"}}

    corrupt_cases = [
        # Second completed with same fingerprint, different reservation_id and different threadId.
        [in_flight, completed_1, completed_contradictory],
        # Exact duplicate completed entry after terminal completed.
        [in_flight, completed_1, completed_1],
        # Duplicate legacy completed entries with same fingerprint.
        [legacy_completed_1, legacy_completed_2],
        # Aborted transition after terminal completed.
        [in_flight, completed_1, {**base, "status": "aborted", "reservation_id": "res-1"}],
        # Orphan completed entry with reservation_id and no preceding active in_flight.
        [completed_1],
    ]

    for idx, seq in enumerate(corrupt_cases):
        state_dir = tmp_path / f"f8-corrupt-{idx}"
        state_dir.mkdir(mode=0o700)
        store_file = state_dir / "idempotency.jsonl"
        store_file.write_text(
            "".join(json.dumps(item, separators=(",", ":")) + "\n" for item in seq),
            encoding="utf-8",
        )
        os.chmod(store_file, 0o600)
        store = IdempotencyStore(state_dir)
        with pytest.raises(IdempotencyStoreCorruptedError, match="completed"):
            store.lookup("actor-a", "req-f8", fp)
        with pytest.raises(IdempotencyStoreCorruptedError, match="completed"):
            store.reserve("actor-a", "req-f8", "p-1", fp)


def test_sanitize_start_thread_response_redacts_tokens_in_free_text_and_keeps_structured_ids() -> None:
    raw = {
        "threadId": "thread-1",
        "projectId": "p-allowed-a",
        "status": "running",
        "link": "https://example.local/threads/thread-1",
        "providerInstanceId": "claudeAgent_team",
        "model": "claude-sonnet-5-5",
        "title": "Build ghp_1234567890abcdef Bearer supersecret-token",
        "thread": {
            "threadId": "thread-1",
            "projectId": "p-allowed-a",
            "title": "Nested sk-ant-secret999 token=inline-secret",
        },
    }
    cleaned = sanitize_start_thread_response(raw, message="deploy")
    assert cleaned["threadId"] == "thread-1"
    assert cleaned["projectId"] == "p-allowed-a"
    assert cleaned["status"] == "running"
    assert cleaned["link"] == "https://example.local/threads/thread-1"
    assert cleaned["providerInstanceId"] == "claudeAgent_team"
    assert cleaned["model"] == "claude-sonnet-5-5"
    assert cleaned["thread"]["threadId"] == "thread-1"
    assert cleaned["thread"]["projectId"] == "p-allowed-a"
    serialized = json.dumps(cleaned)
    for secret in ("ghp_1234567890abcdef", "supersecret-token", "sk-ant-secret999", "inline-secret"):
        assert secret not in serialized

    # Also ensure prompt+token combinations and prefix-matching short prompts never leak tokens.
    combo = sanitize_start_thread_response(
        {
            "threadId": "thread-2",
            "projectId": "p-allowed-a",
            "title": "Task: use ghp_1234567890abcdef now",
        },
        message="use ghp_1234567890abcdef now",
    )
    assert combo["title"] == "Task: [REDACTED]"
    assert "ghp_1234567890abcdef" not in combo["title"]

    short_prefix = sanitize_start_thread_response(
        {
            "threadId": "thread-3",
            "projectId": "p-allowed-a",
            "title": "Bearer supersecret-token",
        },
        message="Bearer",
    )
    assert "supersecret-token" not in short_prefix["title"]
    assert "Bearer" not in short_prefix["title"]


def test_store_complete_and_record_redact_tokens_in_free_text_metadata_before_persisting(
    tmp_path: Path,
) -> None:
    store = IdempotencyStore(tmp_path / "state-token-redact")
    fp_complete = compute_start_thread_fingerprint(project_id="p-allowed-a", message="deploy")
    res = store.reserve("scope-1", "k-complete-redact", "p-allowed-a", fp_complete)
    assert res.reservation_id is not None

    completed = store.complete(
        "scope-1",
        "k-complete-redact",
        "p-allowed-a",
        fp_complete,
        {
            "threadId": "thread-1",
            "projectId": "p-allowed-a",
            "title": "Build ghp_1234567890abcdef Bearer supersecret-token",
            "thread": {
                "threadId": "thread-1",
                "projectId": "p-allowed-a",
                "title": "Nested ghp_1234567890abcdef Bearer supersecret-token",
            },
        },
        reservation_id=res.reservation_id,
    )
    assert completed["threadId"] == "thread-1"
    assert completed["projectId"] == "p-allowed-a"
    assert completed["thread"]["threadId"] == "thread-1"
    assert completed["thread"]["projectId"] == "p-allowed-a"

    replayed = store.reserve("scope-1", "k-complete-redact", "p-allowed-a", fp_complete)
    assert replayed.status == "replayed"
    assert replayed.response == completed

    fp_record = compute_start_thread_fingerprint(project_id="p-allowed-a", message="deploy-2")
    recorded = store.record(
        "scope-1",
        "k-record-redact",
        "p-allowed-a",
        fp_record,
        {
            "threadId": "thread-2",
            "projectId": "p-allowed-a",
            "title": "Build ghp_1234567890abcdef Bearer supersecret-token",
        },
    )
    assert recorded["threadId"] == "thread-2"
    assert recorded["projectId"] == "p-allowed-a"

    store_text = store.path.read_text(encoding="utf-8")
    for blob in (json.dumps(completed), json.dumps(replayed.response), json.dumps(recorded), store_text):
        assert "ghp_1234567890abcdef" not in blob
        assert "supersecret-token" not in blob


def test_generic_sk_tokens_redacted_in_sanitize_store_replay_jsonl_and_errors(
    tmp_path: Path,
) -> None:
    # Structured identifiers (threadId/projectId) must never be altered even if sk-prefixed,
    # while free-text titles redact generic sk-... tokens and keep innocent words intact.
    structured_check = sanitize_start_thread_response(
        {
            "threadId": "sk-threadid1234567890",
            "projectId": "sk-projectid1234567890",
            "status": "running",
            "title": "Run sk-1234567890abcdef for task-1234567890abcdef",
            "thread": {
                "threadId": "sk-threadid1234567890",
                "projectId": "sk-projectid1234567890",
                "title": "Nested sk-genericsecret1234 on disk-123456789012 task-1",
            },
        },
        message="deploy",
    )
    assert structured_check["threadId"] == "sk-threadid1234567890"
    assert structured_check["projectId"] == "sk-projectid1234567890"
    assert structured_check["thread"]["threadId"] == "sk-threadid1234567890"
    assert structured_check["thread"]["projectId"] == "sk-projectid1234567890"
    assert structured_check["title"] == "Run [REDACTED_TOKEN] for task-1234567890abcdef"
    assert (
        structured_check["thread"]["title"]
        == "Nested [REDACTED_TOKEN] on disk-123456789012 task-1"
    )

    store = IdempotencyStore(tmp_path / "state-generic-sk")
    fp = compute_start_thread_fingerprint(project_id="p-allowed-a", message="deploy")
    res = store.reserve("scope-1", "k-generic-sk", "p-allowed-a", fp)
    assert res.reservation_id is not None

    completed = store.complete(
        "scope-1",
        "k-generic-sk",
        "p-allowed-a",
        fp,
        {
            "threadId": "thread-1",
            "projectId": "p-allowed-a",
            "title": "Run sk-9876543210fedcba sk-genericsecret1234 task-1234567890abcdef",
            "thread": {
                "threadId": "thread-1",
                "projectId": "p-allowed-a",
                "title": "Nested sk-abcdef1234567890 sk-test-abcdef123456 disk-123456789012",
            },
        },
        reservation_id=res.reservation_id,
    )
    replayed = store.reserve("scope-1", "k-generic-sk", "p-allowed-a", fp)
    assert replayed.status == "replayed"
    assert replayed.response == completed

    fp_rec = compute_start_thread_fingerprint(project_id="p-allowed-a", message="deploy-rec")
    recorded = store.record(
        "scope-1",
        "k-generic-sk-rec",
        "p-allowed-a",
        fp_rec,
        {
            "threadId": "thread-2",
            "projectId": "p-allowed-a",
            "title": "Direct sk-9876543210fedcba task-1234567890abcdef",
        },
    )

    assert completed["title"] == "Run [REDACTED_TOKEN] [REDACTED_TOKEN] task-1234567890abcdef"
    assert (
        completed["thread"]["title"]
        == "Nested [REDACTED_TOKEN] [REDACTED_TOKEN] disk-123456789012"
    )
    assert recorded["title"] == "Direct [REDACTED_TOKEN] task-1234567890abcdef"

    store_text = store.path.read_text(encoding="utf-8")
    for blob in (
        json.dumps(completed),
        json.dumps(replayed.response),
        json.dumps(recorded),
        store_text,
    ):
        for secret in (
            "sk-9876543210fedcba",
            "sk-genericsecret1234",
            "sk-abcdef1234567890",
            "sk-test-abcdef123456",
        ):
            assert secret not in blob
        assert "task-1234567890abcdef" in blob

    uncertain = IdempotencyUncertainExecutionError(
        tool="t3_start_thread",
        idempotency_key="k-err",
        execution_error=RuntimeError("CLI failed with sk-9876543210fedcba on task-1234567890abcdef"),
        project_id="p-allowed-a",
    )
    post_err = IdempotencyPostExecutionError(
        tool="t3_start_thread",
        idempotency_key="k-err",
        persistence_error=OSError("write failed sk-genericsecret1234 disk-123456789012"),
        project_id="p-allowed-a",
        thread_id="thread-1",
    )
    assert "sk-9876543210fedcba" not in str(uncertain)
    assert "[REDACTED_TOKEN]" in str(uncertain)
    assert "task-1234567890abcdef" in str(uncertain)
    assert "sk-genericsecret1234" not in str(post_err)
    assert "[REDACTED_TOKEN]" in str(post_err)
    assert "disk-123456789012" in str(post_err)


def test_legacy_completed_jsonl_record_is_redacted_on_reserve_and_lookup_without_mutating_file(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state-legacy-replay"
    state_dir.mkdir(mode=0o700)
    os.chmod(state_dir, 0o700)
    store = IdempotencyStore(state_dir)

    scope_key = build_idempotency_scope(client_id=None, actor="local-unauthenticated")
    fp = compute_start_thread_fingerprint(project_id="sk-projectid1234567890", message="deploy")
    legacy_entry = {
        "schema_version": "1.0",
        "status": "completed",
        "ts_utc": "2026-01-01T00:00:00.000+00:00",
        "actor": scope_key,
        "idempotency_key": "legacy-completed-1",
        "project_id": "sk-projectid1234567890",
        "request_sha256": fp,
        "response": {
            "threadId": "sk-threadid1234567890",
            "projectId": "sk-projectid1234567890",
            "status": "running",
            "title": (
                "Legacy ghp_1234567890abcdef Bearer supersecret-token "
                "sk-9876543210fedcba task-test-1234 task-1234567890abcdef"
            ),
            "thread": {
                "threadId": "sk-threadid1234567890",
                "projectId": "sk-projectid1234567890",
                "status": "running",
                "title": (
                    "Nested ghp_abcdef1234567890 Bearer nested-secret-tok "
                    "sk-genericsecret1234 task-test-5678 task-1234567890abcdef"
                ),
            },
        },
    }
    store.path.write_text(
        json.dumps(legacy_entry, ensure_ascii=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.chmod(store.path, 0o600)
    raw_before = store.path.read_bytes()

    looked_up = store.lookup(scope_key, "legacy-completed-1", fp)
    replayed = store.reserve(scope_key, "legacy-completed-1", "sk-projectid1234567890", fp)
    recorded = store.record(
        scope_key,
        "legacy-completed-1",
        "sk-projectid1234567890",
        fp,
        {"threadId": "should-not-replace"},
    )

    assert looked_up is not None
    assert replayed.status == "replayed"
    assert replayed.response is not None
    assert looked_up == replayed.response == recorded

    expected_top_title = (
        "Legacy [REDACTED_TOKEN] Bearer [REDACTED] "
        "[REDACTED_TOKEN] task-test-1234 task-1234567890abcdef"
    )
    expected_nested_title = (
        "Nested [REDACTED_TOKEN] Bearer [REDACTED] "
        "[REDACTED_TOKEN] task-test-5678 task-1234567890abcdef"
    )
    for payload in (looked_up, replayed.response, recorded):
        assert payload["threadId"] == "sk-threadid1234567890"
        assert payload["projectId"] == "sk-projectid1234567890"
        assert payload["thread"]["threadId"] == "sk-threadid1234567890"
        assert payload["thread"]["projectId"] == "sk-projectid1234567890"
        assert payload["title"] == expected_top_title
        assert payload["thread"]["title"] == expected_nested_title
        blob = json.dumps(payload)
        for secret in (
            "ghp_1234567890abcdef",
            "supersecret-token",
            "sk-9876543210fedcba",
            "ghp_abcdef1234567890",
            "nested-secret-tok",
            "sk-genericsecret1234",
        ):
            assert secret not in blob
        assert "task-test-1234" in blob
        assert "task-test-5678" in blob
        assert "task-1234567890abcdef" in blob

    # Legacy JSONL file must NOT be mutated in-place during read/replay.
    assert store.path.read_bytes() == raw_before


@pytest.mark.parametrize(
    ("text", "message", "expected"),
    [
        ("xx[", "x[", "x[REDACTED]"),
        ("go [REDACTED]", "go [", "go [REDACTED]"),
        ("go [REDACTED_TOKEN]", "go [", "go [REDACTED_TOKEN]"),
        (
            "RED [REDACTED] [REDACTED_TOKEN] RED",
            "RED",
            "[REDACTED] [REDACTED] [REDACTED_TOKEN] [REDACTED]",
        ),
        (
            "TOKEN [REDACTED_TOKEN] TOKEN",
            "TOKEN",
            "[REDACTED] [REDACTED_TOKEN] [REDACTED]",
        ),
        (
            "[ [REDACTED] [REDACTED_TOKEN] [",
            "[",
            "[REDACTED] [REDACTED] [REDACTED_TOKEN] [REDACTED]",
        ),
        (
            "Task: use ghp_1234567890abcdef now",
            "use ghp_1234567890abcdef now",
            "Task: [REDACTED]",
        ),
        (
            "Task: run sk-9876543210fedcba now",
            "run sk-9876543210fedcba now",
            "Task: [REDACTED]",
        ),
        (
            "ghp_1234567890abcdef [REDACTED]",
            "ghp_1234567890abcdef [",
            "[REDACTED_TOKEN] [REDACTED]",
        ),
        (
            "Run ghp_1234567890abcdef with sk-9876543210fedcba and x[",
            "x[",
            "Run [REDACTED_TOKEN] with [REDACTED_TOKEN] and [REDACTED]",
        ),
        (
            "Task: go [REDACTED] now",
            "go [REDACTED] now",
            "Task: [REDACTED]",
        ),
        (
            "go go [REDACTED]",
            "go [REDACTED]",
            "[REDACTED]",
        ),
        (
            "go go [REDACTED] ghp_demo ghp_demo",
            "go [REDACTED] ghp_demo",
            "[REDACTED]",
        ),
        (
            "MYPROMPTsk-9876543210fedcba foo",
            "MYPROMPT",
            "[REDACTED][REDACTED_TOKEN] foo",
        ),
        (
            "Bearer supersecret-token",
            "Bearer",
            "[REDACTED] [REDACTED]",
        ),
    ],
)
def test_redact_free_text_is_idempotent_and_preserves_placeholders(
    text: str,
    message: str,
    expected: str,
) -> None:
    once = _redact_free_text(text, message=message)
    twice = _redact_free_text(once, message=message)
    assert once == expected
    assert twice == once
    assert "REDACTED]REDACTED]" not in once
    assert "REDACTED]REDACTED]" not in twice


def test_replace_tokens_linear_never_crosses_placeholder_boundaries_and_collapses_nesting() -> None:
    assert not hasattr(idempotency_mod, "_replace_outside_placeholders")
    assert not hasattr(idempotency_mod, "_replace_placeholder_aligned")

    replace_linear = idempotency_mod._replace_tokens_linear
    contains_linear = idempotency_mod._contains_tokens_linear

    first = replace_linear("xx[", "x[")
    assert first == "x[REDACTED]"
    assert replace_linear(first, "x[") == "x[REDACTED]"
    assert replace_linear("go [REDACTED]", "go [") == "go [REDACTED]"
    assert replace_linear("go [REDACTED_TOKEN]", "go [") == "go [REDACTED_TOKEN]"
    assert replace_linear("go go [REDACTED]", "go [REDACTED]") == "[REDACTED]"
    assert replace_linear("go go go [REDACTED]", "go [REDACTED]") == "[REDACTED]"
    assert replace_linear("Task: go [REDACTED] now", "go [REDACTED] now") == "Task: [REDACTED]"
    assert replace_linear("[REDACTED]", "[REDACTED]") == "[REDACTED]"

    assert not contains_linear("go [REDACTED]", "go [")
    assert not contains_linear("Task: [REDACTED]", "[REDACTED]")
    assert contains_linear("Task: go [REDACTED] now", "go [REDACTED] now")
    assert _redact_message_text("Task: go [REDACTED] now", "go [REDACTED] now") == "Task: [REDACTED]"
    assert _redact_message_text("Fix thread issue", "thread") == "Fix [REDACTED] issue"


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("Task: go [REDACTED] now", "go [REDACTED] now"),
        ("go go [REDACTED]", "go [REDACTED]"),
        ("go go go [REDACTED]", "go [REDACTED]"),
        ("go go [REDACTED] ghp_demo ghp_demo", "go [REDACTED] ghp_demo"),
        ("MYPROMPTsk-9876543210fedcba foo", "MYPROMPT"),
        ("MYPROMPTpassword=\"secret\") foo", "MYPROMPT"),
        ("https://password=\"a b\"@example.com MYPROMPT", "MYPROMPT"),
        ("AKIA1234567890123456cookie: secret_val", "secret_val"),
        ("AKIA1234567890123456bearer secret_tok", "MYPROMPT"),
        ("Bearer supersecret-token", "Bearer"),
        ("password=supersecret", "password"),
        ("Cookie: sid=supersecret", "Cookie"),
        ("sk-9876543210fedcba", "sk-9876"),
        (" a a [REDACTED]  ", " a [REDACTED] "),
        ("Fix thread issue", "thread"),
        ("Work on thread now", "thread"),
        ("Nested thread", "thread"),
        ("thread", "thread"),
        ("[REDACTED]", "[REDACTED]"),
        ("Task: [REDACTED]", "[REDACTED]"),
        ("x[REDACTED]y", "x["),
        ("x[REDACTED_TOKEN]y", "x["),
    ],
)
def test_redact_free_text_idempotency_property(value: str, message: str) -> None:
    once = _redact_free_text(value, message=message)
    twice = _redact_free_text(once, message=message)
    thrice = _redact_free_text(twice, message=message)
    assert twice == once
    assert thrice == once


def test_replace_tokens_linear_and_redact_free_text_scale_linearly() -> None:
    replace_linear = idempotency_mod._replace_tokens_linear
    # Adversarial nested pattern with wide placeholder-rich needle:
    # O(n * m) slicing blows up while Stack-KMP runs strictly in O(|text| + |needle|).
    nested_text = ("go " * 10_000) + "[REDACTED]"
    t0 = time.monotonic()
    collapsed = replace_linear(nested_text, "go [REDACTED]")
    t1 = time.monotonic()
    assert collapsed == "[REDACTED]"
    assert (t1 - t0) < 2.0

    wide_needle = ("[REDACTED]a" * 500) + "b"
    wide_text = ("[REDACTED]a" * 10_000) + "c"
    t2 = time.monotonic()
    unchanged = _redact_free_text(wide_text, message=wide_needle)
    t3 = time.monotonic()
    assert unchanged == wide_text
    assert _redact_free_text(unchanged, message=wide_needle) == unchanged
    assert (t3 - t2) < 2.0


def test_redact_free_text_metadata_tokens_sanitizes_nested_title_containers_without_mutation() -> None:
    raw: dict[str, Any] = {
        "threadId": "sk-threadid1234567890",
        "projectId": "sk-projectid1234567890",
        "status": "running",
        "title": [
            "ghp_1234567890abcdef",
            {
                "summary": (
                    "Echo ECHO_PROMPT_R3",
                    "sk-9876543210fedcba",
                    7,
                    True,
                    None,
                )
            },
        ],
        "thread": {
            "threadId": "sk-threadid1234567890",
            "projectId": "sk-projectid1234567890",
            "title": {
                "items": [
                    "Deploy ECHO_PROMPT_R3 with ghp_abcdef1234567890",
                    "task-1234567890abcdef",
                ],
                "count": 2,
                "ok": False,
                "empty": None,
                "ghp_keysecret123456": "sk-genericsecret1234",
            },
        },
    }
    snapshot = copy.deepcopy(raw)

    cleaned = _redact_free_text_metadata_tokens(raw, message="ECHO_PROMPT_R3")

    assert raw == snapshot
    assert cleaned["threadId"] == "sk-threadid1234567890"
    assert cleaned["projectId"] == "sk-projectid1234567890"
    assert cleaned["status"] == "running"
    assert cleaned["thread"]["threadId"] == "sk-threadid1234567890"
    assert cleaned["thread"]["projectId"] == "sk-projectid1234567890"
    assert cleaned["title"] == [
        "[REDACTED_TOKEN]",
        {
            "summary": (
                "Echo [REDACTED]",
                "[REDACTED_TOKEN]",
                7,
                True,
                None,
            )
        },
    ]
    assert cleaned["thread"]["title"] == {
        "items": [
            "Deploy [REDACTED] with [REDACTED_TOKEN]",
            "task-1234567890abcdef",
        ],
        "count": 2,
        "ok": False,
        "empty": None,
        "[REDACTED_TOKEN]": "[REDACTED_TOKEN]",
    }
    assert _redact_free_text_metadata_tokens(cleaned, message="ECHO_PROMPT_R3") == cleaned
    serialized = json.dumps(cleaned)
    for secret in (
        "ECHO_PROMPT_R3",
        "ghp_1234567890abcdef",
        "sk-9876543210fedcba",
        "ghp_abcdef1234567890",
        "ghp_keysecret123456",
        "sk-genericsecret1234",
    ):
        assert secret not in serialized
    assert "task-1234567890abcdef" in serialized


@pytest.mark.asyncio
async def test_multiauth_idempotency_scope_stable_across_public_url_and_isolated_cross_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bloco RED (S5): vinculado a build_auth_provider(settings) + MultiAuth real + t3_start_thread."""
    import httpx
    from fastmcp.server.auth import AccessToken, MultiAuth

    from t3_dispatcher.audit import AuditLogger
    from t3_dispatcher.auth import (
        GatedGitHubProvider,
        build_auth_provider,
        hash_token,
    )
    from t3_dispatcher.config import Settings
    from t3_dispatcher.server import create_http_app
    from t3_dispatcher.t3_client import ProjectInfo

    allowed_dir = tmp_path / "allowed"
    (allowed_dir / "proj-a").mkdir(parents=True)

    tok_aquiles = "tok_s5_aquiles_secret_111"
    tok_bearer_42 = "tok_s5_bearer42_secret_222"
    tok_oauth_42 = "tok_s5_oauth42_secret_333"
    tokens_file = tmp_path / "tokens.sha256"
    tokens_file.write_text(
        f"aquiles:{hash_token(tok_aquiles)}\n"
        f"42:{hash_token(tok_bearer_42)}\n",
        encoding="utf-8",
    )
    os.chmod(tokens_file, 0o600)

    policies_file = tmp_path / "policies.json"
    policies_file.write_text(
        json.dumps(
            {
                "version": 1,
                "clients": {
                    "aquiles": {
                        "allowed_project_ids": ["p-1"],
                        "allow_create_project": False,
                    },
                    "42": {
                        "allowed_project_ids": ["p-1"],
                        "allow_create_project": False,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    os.chmod(policies_file, 0o600)

    base_env = {
        "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_dir),
        "T3_DISPATCHER_GITHUB_CLIENT_ID": "gh-cid",
        "T3_DISPATCHER_GITHUB_CLIENT_SECRET": "gh-csecret",
        "T3_DISPATCHER_ALLOWED_GITHUB_USERS": "42",
        "T3_DISPATCHER_ALLOW_REGISTER": "false",
        "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens_file),
        "T3_DISPATCHER_CLIENT_POLICIES_FILE": str(policies_file),
    }
    settings_a = Settings.from_env(
        {
            **base_env,
            "T3_DISPATCHER_STATE_DIR": str(tmp_path / "state-a"),
            "T3_DISPATCHER_PUBLIC_URL": "https://a.example.ts.net",
        }
    )
    settings_b = Settings.from_env(
        {
            **base_env,
            "T3_DISPATCHER_STATE_DIR": str(tmp_path / "state-b"),
            "T3_DISPATCHER_PUBLIC_URL": "https://b.example.ts.net",
        }
    )

    auth_a = build_auth_provider(settings_a)
    auth_b = build_auth_provider(settings_b)
    assert isinstance(auth_a, MultiAuth)
    assert isinstance(auth_b, MultiAuth)

    async def fake_oauth_verify(_self: GatedGitHubProvider, tok: str) -> AccessToken | None:
        if tok != tok_oauth_42:
            return None
        return AccessToken(
            token=tok,
            client_id="42",
            scopes=["user"],
            subject="42",
            claims={"sub": "42", "login": "42"},
        )

    monkeypatch.setattr(GatedGitHubProvider, "verify_token", fake_oauth_verify)
    assert auth_a.server is not None
    assert auth_b.server is not None

    oauth_a = await auth_a.verify_token(tok_oauth_42)
    oauth_b = await auth_b.verify_token(tok_oauth_42)
    bearer_a = await auth_a.verify_token(tok_bearer_42)
    bearer_b = await auth_b.verify_token(tok_bearer_42)
    assert oauth_a is not None and oauth_b is not None
    assert bearer_a is not None and bearer_b is not None

    assert json.loads(oauth_a.client_id)[0] == "github_oauth"
    assert json.loads(bearer_a.client_id)[0] == "static_bearer"
    assert not oauth_a.client_id.startswith('["configured:')
    assert not bearer_a.client_id.startswith('["configured:')

    scope_oauth_a = build_idempotency_scope(client_id=oauth_a.client_id, actor="42")
    scope_oauth_b = build_idempotency_scope(client_id=oauth_b.client_id, actor="42")
    scope_bearer_a = build_idempotency_scope(client_id=bearer_a.client_id, actor="42")
    scope_bearer_b = build_idempotency_scope(client_id=bearer_b.client_id, actor="42")

    assert scope_oauth_a == scope_oauth_b
    assert scope_bearer_a == scope_bearer_b
    assert scope_oauth_a != scope_bearer_a

    # End-to-end via HTTP/ASGI /mcp: aquiles allowed in t3_start_thread with idempotency_key
    class _MinimalClient:
        def __init__(self) -> None:
            self.projects = [ProjectInfo("p-1", "Proj A", str(allowed_dir / "proj-a"))]
            self.started: list[tuple[str, str]] = []

        def find_project_by_id(self, pid: str, include_archived: bool = True) -> ProjectInfo | None:
            return next((p for p in self.projects if p.project_id == pid), None)

        async def start_thread(self, pid: str, message: str, **_kw: Any) -> dict[str, Any]:
            self.started.append((pid, message))
            return {"threadId": f"th-{len(self.started)}", "projectId": pid, "status": "idle"}

    fake_client = _MinimalClient()
    state_http = tmp_path / "state-http"
    settings_http = Settings.from_env(
        {
            **base_env,
            "T3_DISPATCHER_STATE_DIR": str(state_http),
            "T3_DISPATCHER_PUBLIC_URL": "https://a.example.ts.net",
        }
    )
    audit = AuditLogger(state_http)
    store = IdempotencyStore(state_http)
    app = create_http_app(
        settings_http,
        t3_client=fake_client,  # type: ignore[arg-type]
        audit_logger=audit,
        idempotency_store=store,
    )

    async def _call_start(http: httpx.AsyncClient, token: str, key: str) -> tuple[int, dict[str, Any]]:
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/event-stream",
        }
        init = await http.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "s5", "version": "1"},
                },
            },
        )
        assert init.status_code == 200
        sid = init.headers.get("mcp-session-id")
        if sid:
            headers["mcp-session-id"] = sid
        res = await http.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "t3_start_thread",
                    "arguments": {
                        "project_id": "p-1",
                        "message": "hello-idem",
                        "idempotency_key": key,
                    },
                },
            },
        )
        payload: dict[str, Any] = {}
        for line in res.text.splitlines():
            s = line.strip()
            if s.startswith("data:"):
                s = s[5:].strip()
            if s.startswith("{"):
                payload = json.loads(s)
        return res.status_code, payload

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            code_aq, res_aq = await _call_start(http, tok_aquiles, "aq-idem-1")
            assert code_aq == 200
            assert not res_aq.get("result", {}).get("isError", False), res_aq
            assert res_aq["result"]["structuredContent"]["threadId"] == "th-1"

            # Same key across OAuth(42) and Bearer(42) creates distinct threads
            code_oa, res_oa = await _call_start(http, tok_oauth_42, "shared-42-key")
            assert code_oa == 200 and not res_oa.get("result", {}).get("isError", False)
            tid_oa = res_oa["result"]["structuredContent"]["threadId"]

            code_br, res_br = await _call_start(http, tok_bearer_42, "shared-42-key")
            assert code_br == 200 and not res_br.get("result", {}).get("isError", False)
            tid_br = res_br["result"]["structuredContent"]["threadId"]

            assert tid_oa != tid_br
            assert len(fake_client.started) == 3

    completed_shared_42 = [
        rec
        for line in store.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and (rec := json.loads(line)).get("status") == "completed"
        and rec.get("idempotency_key") == "shared-42-key"
    ]
    assert len(completed_shared_42) == 2
    assert {rec["actor"] for rec in completed_shared_42} == {
        build_idempotency_scope(
            client_id='["github_oauth","42",null,"42"]',
            actor="42",
        ),
        build_idempotency_scope(
            client_id='["static_bearer","42",null,"42"]',
            actor="42",
        ),
    }


@pytest.mark.asyncio
async def test_multiauth_idempotency_two_named_bearer_verifiers_do_not_collide(
    tmp_path: Path,
) -> None:
    """Bloco de Caracterizacao / Invariante (S5): dois verifiers Bearer nomeados com mesmo client_id."""
    from fastmcp.server.auth import MultiAuth

    from t3_dispatcher.auth import StaticBearerTokenVerifier, hash_token

    tok_a = "tok_verifier_a_42_secret"
    tok_b = "tok_verifier_b_42_secret"
    file_a = tmp_path / "tokens_a.sha256"
    file_b = tmp_path / "tokens_b.sha256"
    file_a.write_text(f"42:{hash_token(tok_a)}\n", encoding="utf-8")
    file_b.write_text(f"42:{hash_token(tok_b)}\n", encoding="utf-8")
    os.chmod(file_a, 0o600)
    os.chmod(file_b, 0o600)

    multi = MultiAuth(
        verifiers={
            "bearer_a": StaticBearerTokenVerifier(file_a),
            "bearer_b": StaticBearerTokenVerifier(file_b),
        }
    )
    access_a = await multi.verify_token(tok_a)
    access_b = await multi.verify_token(tok_b)
    assert access_a is not None and access_b is not None
    assert access_a.original_client_id == "42"
    assert access_b.original_client_id == "42"
    assert access_a.client_id != access_b.client_id

    scope_a = build_idempotency_scope(client_id=access_a.client_id, actor="42")
    scope_b = build_idempotency_scope(client_id=access_b.client_id, actor="42")
    assert scope_a != scope_b

    store = IdempotencyStore(tmp_path / "state")
    fp = compute_start_thread_fingerprint(project_id="p-1", message="same payload")
    store.record(scope_a, "shared-key", "p-1", fp, {"threadId": "th-from-a"})
    assert store.lookup(scope_b, "shared-key", fp) is None
    store.record(scope_b, "shared-key", "p-1", fp, {"threadId": "th-from-b"})
    assert store.lookup(scope_a, "shared-key", fp) == {"threadId": "th-from-a"}
    assert store.lookup(scope_b, "shared-key", fp) == {"threadId": "th-from-b"}
