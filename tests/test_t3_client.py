from __future__ import annotations

import asyncio
import errno
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from t3_dispatcher import t3_client as t3_client_mod
from t3_dispatcher.t3_client import T3Client, T3ClientError, resolve_t3_binary


def _seed_state_db(t3_home: Path, rows: list[tuple]) -> None:
    db = t3_home / "userdata" / "statev2.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.execute(
        """
        CREATE TABLE projection_projects (
            project_id TEXT PRIMARY KEY,
            title TEXT,
            workspace_root TEXT,
            default_model_selection_json TEXT,
            archived_at TEXT,
            deleted_at TEXT,
            created_at TEXT,
            updated_at TEXT
        )
        """
    )
    con.executemany(
        "INSERT INTO projection_projects VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.commit()
    con.close()


def _create_fake_t3_cli(path: Path) -> Path:
    script = f"""#!{sys.executable}
import json, sys
args = sys.argv[1:]
# Strip --base-dir <dir>
cleaned = []
i = 0
while i < len(args):
    if args[i] == "--base-dir":
        i += 2
        continue
    cleaned.append(args[i])
    i += 1

if cleaned[:2] == ["project", "add"]:
    print("added", cleaned[-1])
elif cleaned[:2] == ["thread", "list"]:
    print(json.dumps([{{"threadId": "t-1", "projectId": cleaned[cleaned.index("--project") + 1], "status": "completed"}}]))
elif cleaned[:2] == ["thread", "start"]:
    msg = sys.stdin.read()
    print(json.dumps({{"threadId": "t-new", "projectId": cleaned[-2], "echoMessage": msg, "argv": cleaned}}))
elif cleaned[:2] == ["thread", "send"]:
    msg = sys.stdin.read()
    print(json.dumps({{"threadId": cleaned[-2], "sent": msg}}))
elif cleaned[:2] == ["thread", "show"]:
    print(json.dumps({{"thread": {{"threadId": cleaned[-1], "projectId": "proj-1", "title": "Task", "status": "idle", "link": f"https://app.t3.codes/threads/env/{{cleaned[-1]}}"}}, "messages": []}}))
else:
    print("unknown:", cleaned, file=sys.stderr)
    sys.exit(2)
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def test_resolve_t3_binary_prefers_active_version(tmp_path: Path) -> None:
    t3_home = tmp_path / ".t3"
    active_bin = t3_home / "runtime" / "versions" / "0.1.99" / "t3"
    active_bin.parent.mkdir(parents=True)
    active_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    os.chmod(active_bin, 0o755)

    state_file = t3_home / "runtime" / "service-state.json"
    state_file.write_text(json.dumps({"activeVersion": "0.1.99"}), encoding="utf-8")

    assert resolve_t3_binary(t3_home) == active_bin


@pytest.mark.asyncio
async def test_t3_client_reads_sqlite_and_passes_message_via_stdin(tmp_path: Path) -> None:
    t3_home = tmp_path / ".t3"
    ws = tmp_path / "workspace" / "app"
    ws.mkdir(parents=True)
    _seed_state_db(
        t3_home,
        [
            ("proj-1", "App", str(ws), '{"model":"m1"}', None, None, "2026-01-01", "2026-01-02"),
            ("proj-arch", "Old", str(ws), None, "2026-01-03", None, "2026-01-01", "2026-01-01"),
            ("proj-del", "Del", str(ws), None, None, "2026-01-03", "2026-01-01", "2026-01-01"),
        ],
    )
    fake_cli = _create_fake_t3_cli(tmp_path / "fake-t3")
    client = T3Client(t3_home=t3_home, t3_bin=fake_cli)

    active = client.list_projects()
    assert [p.project_id for p in active] == ["proj-1"]
    assert active[0].default_model_selection == {"model": "m1"}

    all_with_archived = client.list_projects(include_archived=True)
    assert [p.project_id for p in all_with_archived] == ["proj-1", "proj-arch"]

    started = await client.start_thread(
        "proj-1",
        "secret prompt stays on stdin",
        title="Task",
        provider="prov",
        model="mod",
        options=["effort=high"],
        worktree="origin/main",
        branch="feat/test",
    )
    assert started["threadId"] == "t-new"
    assert started["link"] == "https://app.t3.codes/threads/env/t-new"
    assert started["status"] == "idle"
    assert started["echoMessage"] == "secret prompt stays on stdin"
    assert "secret prompt stays on stdin" not in started["argv"]

    sent = await client.send_message("t-new", "follow-up")
    assert sent == {"threadId": "t-new", "sent": "follow-up"}

    with pytest.raises(T3ClientError, match="together"):
        await client.start_thread("proj-1", "hi", provider="prov")
    with pytest.raises(T3ClientError, match="worktree"):
        await client.start_thread("proj-1", "hi", branch="feat/x")


def _create_sentinel_t3_cli(path: Path, sentinel: Path) -> Path:
    script = f"""#!{sys.executable}
import json, pathlib, sys
pathlib.Path({str(sentinel)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
sys.exit(99)
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


_FLAG_INJECTION_VALUES = ["-h", "--help", "--base-dir=/tmp", "-"]
_CONTROL_CHAR_VALUES = ["id\x00x", "id\nx", "id\rx", "id\x1bx", "id\x7fx"]
_WHITESPACE_TOKEN_VALUES = ["", "   ", " id", "id ", "id x"]
_BAD_TOKEN_VALUES = [
    *_FLAG_INJECTION_VALUES,
    *_CONTROL_CHAR_VALUES,
    *_WHITESPACE_TOKEN_VALUES,
]
_BAD_TITLE_VALUES = [
    *_FLAG_INJECTION_VALUES,
    "  -h",
    "  --help",
    *_CONTROL_CHAR_VALUES,
    "   ",
]
_BAD_OPTION_VALUES = [
    *_FLAG_INJECTION_VALUES,
    *_CONTROL_CHAR_VALUES,
    "",
    "   ",
    " effort=high",
    "effort=high ",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_value", _BAD_TOKEN_VALUES)
async def test_cli_rejects_bad_project_id_without_executing_cli(
    tmp_path: Path, bad_value: str
) -> None:
    sentinel = tmp_path / "cli-executed"
    client = T3Client(
        t3_home=tmp_path / ".t3",
        t3_bin=_create_sentinel_t3_cli(tmp_path / "sentinel-t3", sentinel),
    )

    with pytest.raises(T3ClientError):
        await client.list_threads(bad_value)
    with pytest.raises(T3ClientError):
        await client.start_thread(bad_value, "hello")

    assert not sentinel.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_value", _BAD_TOKEN_VALUES)
async def test_cli_rejects_bad_thread_id_without_executing_cli(
    tmp_path: Path, bad_value: str
) -> None:
    sentinel = tmp_path / "cli-executed"
    client = T3Client(
        t3_home=tmp_path / ".t3",
        t3_bin=_create_sentinel_t3_cli(tmp_path / "sentinel-t3", sentinel),
    )

    with pytest.raises(T3ClientError):
        await client.send_message(bad_value, "hello")
    with pytest.raises(T3ClientError):
        await client.get_thread(bad_value, messages=5)

    assert not sentinel.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_title", _BAD_TITLE_VALUES)
async def test_cli_rejects_bad_title_without_executing_cli(
    tmp_path: Path, bad_title: str
) -> None:
    sentinel = tmp_path / "cli-executed"
    client = T3Client(
        t3_home=tmp_path / ".t3",
        t3_bin=_create_sentinel_t3_cli(tmp_path / "sentinel-t3", sentinel),
    )
    new_ws = tmp_path / "workspace" / "should-not-be-created"

    with pytest.raises(T3ClientError):
        await client.create_project(new_ws, title=bad_title, create_directory=True)
    with pytest.raises(T3ClientError):
        await client.start_thread("proj-1", "hello", title=bad_title)

    assert not new_ws.exists()
    assert not sentinel.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_value", _BAD_TOKEN_VALUES)
async def test_cli_rejects_bad_option_tokens_without_executing_cli(
    tmp_path: Path, bad_value: str
) -> None:
    sentinel = tmp_path / "cli-executed"
    client = T3Client(
        t3_home=tmp_path / ".t3",
        t3_bin=_create_sentinel_t3_cli(tmp_path / "sentinel-t3", sentinel),
    )

    with pytest.raises(T3ClientError):
        await client.start_thread("proj-1", "hello", provider=bad_value, model="mod")
    with pytest.raises(T3ClientError):
        await client.start_thread("proj-1", "hello", provider="prov", model=bad_value)
    with pytest.raises(T3ClientError):
        await client.start_thread("proj-1", "hello", worktree=bad_value)
    with pytest.raises(T3ClientError):
        await client.start_thread(
            "proj-1", "hello", worktree="origin/main", branch=bad_value
        )

    assert not sentinel.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_option", _BAD_OPTION_VALUES)
async def test_cli_rejects_bad_options_items_without_executing_cli(
    tmp_path: Path, bad_option: str
) -> None:
    sentinel = tmp_path / "cli-executed"
    client = T3Client(
        t3_home=tmp_path / ".t3",
        t3_bin=_create_sentinel_t3_cli(tmp_path / "sentinel-t3", sentinel),
    )

    with pytest.raises(T3ClientError):
        await client.start_thread(
            "proj-1",
            "hello",
            provider="prov",
            model="mod",
            options=[bad_option],
        )
    with pytest.raises(T3ClientError):
        await client.start_thread(
            "proj-1",
            "hello",
            provider="prov",
            model="mod",
            options=["effort=high", bad_option],
        )

    assert not sentinel.exists()


@pytest.mark.asyncio
async def test_cli_allows_valid_arguments_and_dash_prefixed_stdin_message(
    tmp_path: Path,
) -> None:
    t3_home = tmp_path / ".t3"
    ws = tmp_path / "workspace" / "app"
    ws.mkdir(parents=True)
    _seed_state_db(
        t3_home,
        [
            ("proj-1", "App", str(ws), None, None, None, "2026-01-01", "2026-01-02"),
        ],
    )
    fake_cli = _create_fake_t3_cli(tmp_path / "fake-t3")
    client = T3Client(t3_home=t3_home, t3_bin=fake_cli)

    created = await client.create_project(
        tmp_path / "workspace" / "new-app",
        title="My Project - v1",
        create_directory=True,
    )
    assert created["title"] == "My Project - v1"

    created_empty_title = await client.create_project(
        tmp_path / "workspace" / "no-title-app",
        title="",
        create_directory=True,
    )
    assert created_empty_title["title"] == "no-title-app"

    threads = await client.list_threads("proj-1")
    assert threads == [{"threadId": "t-1", "projectId": "proj-1", "status": "completed"}]

    shown = await client.get_thread("t-1", messages=0)
    assert shown["thread"]["threadId"] == "t-1"

    started = await client.start_thread(
        "proj-1",
        "--leading-dash\nmultiline body",
        title="Build feature - v2",
        provider="prov",
        model="mod",
        options=["effort=high", "note=two words"],
        worktree="origin/main",
        branch="feat/my-branch",
    )
    assert started["echoMessage"] == "--leading-dash\nmultiline body"
    assert "--title" in started["argv"]
    assert "Build feature - v2" in started["argv"]
    assert "effort=high" in started["argv"]
    assert "note=two words" in started["argv"]

    sent = await client.send_message("t-new", "--dash\nsecond line")
    assert sent == {"threadId": "t-new", "sent": "--dash\nsecond line"}


# ---------------------------------------------------------------------------
# T4: Subprocess isolation, Popen direct spawn, 2-stage PGID termination
# ---------------------------------------------------------------------------


def _read_proc_state(pid: int) -> str | None:
    try:
        content = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = content.rfind(")")
    if rparen == -1:
        return None
    fields = content[rparen + 2 :].split()
    return fields[0] if fields else None


def _is_process_present(pid: int) -> bool:
    return _read_proc_state(pid) is not None


def _is_process_zombie(pid: int) -> bool:
    return _read_proc_state(pid) == "Z"


def _is_process_running(pid: int) -> bool:
    state = _read_proc_state(pid)
    return state is not None and state not in ("Z", "X")


async def _wait_for_condition(
    predicate: Any,
    *,
    timeout: float = 3.0,
    interval: float = 0.02,
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(interval)
    return bool(predicate())


async def _wait_for_pid_file(pid_file: Path, *, timeout: float = 5.0) -> dict[str, int]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pid_file.exists():
            raw = pid_file.read_text(encoding="utf-8").strip()
            if raw:
                try:
                    data = json.loads(raw)
                    if isinstance(data, dict) and "child_pid" in data:
                        return {k: int(v) for k, v in data.items()}
                except ValueError:
                    pass
        await asyncio.sleep(0.02)
    raise AssertionError(f"Timed out waiting for pid file {pid_file}")


def _cleanup_pids(known_pids: list[int]) -> None:
    for pid in known_pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _create_env_dump_cli(path: Path) -> Path:
    script = f"""#!{sys.executable}
import json, os
print(json.dumps([dict(os.environ)]))
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def _create_graceful_sigterm_cli(
    path: Path, pid_file: Path, marker_file: Path
) -> Path:
    script = f"""#!{sys.executable}
import json, os, pathlib, signal, sys, time

def _on_term(signum, frame):
    pathlib.Path({str(marker_file)!r}).write_text("sigterm-handled", encoding="utf-8")
    sys.exit(0)

signal.signal(signal.SIGTERM, _on_term)
pathlib.Path({str(pid_file)!r}).write_text(
    json.dumps({{"child_pid": os.getpid(), "pgid": os.getpgrp()}}),
    encoding="utf-8",
)
time.sleep(60)
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def _create_sigterm_ignoring_child_cli(path: Path, pid_file: Path) -> Path:
    script = f"""#!{sys.executable}
import json, os, pathlib, signal, time

signal.signal(signal.SIGTERM, signal.SIG_IGN)
pathlib.Path({str(pid_file)!r}).write_text(
    json.dumps({{"child_pid": os.getpid(), "pgid": os.getpgrp()}}),
    encoding="utf-8",
)
time.sleep(60)
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def _create_sigterm_ignoring_grandchild_cli(
    path: Path, pid_file: Path, gc_ready_file: Path
) -> Path:
    grandchild_code = (
        "import pathlib, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(gc_ready_file)!r}).write_text('ready', encoding='utf-8'); "
        "time.sleep(60)"
    )
    script = f"""#!{sys.executable}
import json, os, pathlib, subprocess, sys, time

grandchild = subprocess.Popen([sys.executable, "-c", {grandchild_code!r}])
ready_path = pathlib.Path({str(gc_ready_file)!r})
deadline = time.monotonic() + 5.0
while not ready_path.exists() and time.monotonic() < deadline:
    time.sleep(0.01)

pathlib.Path({str(pid_file)!r}).write_text(
    json.dumps({{
        "child_pid": os.getpid(),
        "pgid": os.getpgrp(),
        "grandchild_pid": grandchild.pid,
    }}),
    encoding="utf-8",
)
time.sleep(60)
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def _create_large_io_cli(path: Path, *, stderr_size: int) -> Path:
    half = stderr_size // 2
    script = f"""#!{sys.executable}
import json, sys

# Saturate stderr BEFORE reading stdin to force concurrent bidirectional I/O.
sys.stderr.write("E" * {half})
sys.stderr.flush()
data = sys.stdin.read()
sys.stderr.write("E" * {stderr_size - half})
sys.stderr.flush()
payload = {{"threadId": "t-large", "receivedLen": len(data), "echo": data}}
sys.stdout.write(json.dumps(payload))
sys.stdout.flush()
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def test_build_subprocess_env_allowlist_and_t3code_home_override(
    tmp_path: Path,
) -> None:
    t3_home = tmp_path / ".t3"
    source = {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "TZ": "UTC",
        "T3_DISPATCHER_TOKEN": "super-secret-token",
        "OPENAI_API_KEY": "sk-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "PYTHONPATH": "/tmp/evil",
        "LD_PRELOAD": "/tmp/evil.so",
        "T3CODE_HOME": "/wrong/home",
    }
    env = t3_client_mod._build_subprocess_env(t3_home, source_env=source)

    assert env["PATH"] == "/usr/bin:/bin"
    assert env["LANG"] == "C.UTF-8"
    assert env["TZ"] == "UTC"
    assert env["T3CODE_HOME"] == str(t3_home)
    assert "HOME" not in env
    for forbidden in (
        "T3_DISPATCHER_TOKEN",
        "OPENAI_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "PYTHONPATH",
        "LD_PRELOAD",
    ):
        assert forbidden not in env


@pytest.mark.asyncio
async def test_t3_client_subprocess_env_isolation_end_to_end_without_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t3_home = tmp_path / ".t3"
    cli = _create_env_dump_cli(tmp_path / "env-dump-t3")
    monkeypatch.setenv("T3_DISPATCHER_SECRET", "top-secret-value")
    monkeypatch.setenv("API_TOKEN", "should-not-leak")
    monkeypatch.setenv("LANG", "C.UTF-8")
    monkeypatch.delenv("HOME", raising=False)

    client = T3Client(t3_home=t3_home, t3_bin=cli)
    result = await client.list_threads("proj-1")
    assert len(result) == 1
    child_env = result[0]

    assert child_env["T3CODE_HOME"] == str(t3_home.resolve())
    assert child_env.get("LANG") == "C.UTF-8"
    assert "HOME" not in child_env
    assert "T3_DISPATCHER_SECRET" not in child_env
    assert "API_TOKEN" not in child_env
    allowed = set(t3_client_mod._ALLOWED_SUBPROCESS_ENV_KEYS) | {"T3CODE_HOME"}
    # Python runtime may inject LC_CTYPE on some setups (already allowlisted).
    assert set(child_env.keys()).issubset(allowed)


@pytest.mark.parametrize(
    "bad_timeout",
    [0, -1, -0.5, float("nan"), float("inf"), float("-inf"), True, False, "10", None, 10**400],
)
def test_t3_client_rejects_invalid_timeout_seconds(
    tmp_path: Path, bad_timeout: Any
) -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        T3Client(t3_home=tmp_path, timeout_seconds=bad_timeout)


def test_t3_client_accepts_int_and_float_timeout_seconds(tmp_path: Path) -> None:
    client_int = T3Client(t3_home=tmp_path, timeout_seconds=60)
    client_float = T3Client(t3_home=tmp_path, timeout_seconds=0.4)
    client_large = T3Client(t3_home=tmp_path, timeout_seconds=10**12)
    assert client_int._timeout_seconds == 60
    assert client_float._timeout_seconds == 0.4
    assert client_large._timeout_seconds == 10**12


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_timeout", [0, -1, float("nan"), float("inf"), True])
async def test_run_cli_rejects_invalid_timeout_before_spawn(
    tmp_path: Path, bad_timeout: Any
) -> None:
    sentinel = tmp_path / "spawned"
    cli = _create_sentinel_t3_cli(tmp_path / "sentinel-t3", sentinel)
    client = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli, timeout_seconds=1)
    client._timeout_seconds = bad_timeout

    with pytest.raises(ValueError, match="timeout_seconds"):
        await client.list_threads("proj-1")

    assert not sentinel.exists()


@pytest.mark.asyncio
async def test_run_cli_popen_oserror_raises_clean_t3_client_error(
    tmp_path: Path,
) -> None:
    non_exec = tmp_path / "not-executable-t3"
    non_exec.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    os.chmod(non_exec, 0o644)

    client = T3Client(t3_home=tmp_path / ".t3", t3_bin=non_exec, timeout_seconds=5)
    with pytest.raises(T3ClientError, match="Failed to execute T3 CLI"):
        await client.list_threads("proj-1")


@pytest.mark.asyncio
async def test_t3_client_timeout_graceful_sigterm_without_sigkill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "pids.json"
    marker_file = tmp_path / "sigterm-marker"
    cli = _create_graceful_sigterm_cli(tmp_path / "graceful-t3", pid_file, marker_file)

    monkeypatch.setattr(t3_client_mod, "_TERM_GRACE_SECONDS", 1.0)
    signals_sent: list[tuple[int, int]] = []
    real_killpg = os.killpg

    def _spy_killpg(pgid: int, sig: int) -> None:
        if sig != 0:
            signals_sent.append((pgid, sig))
        real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", _spy_killpg)

    client = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli, timeout_seconds=0.25)
    t0 = time.monotonic()
    with pytest.raises(T3ClientError, match="timed out"):
        await client.list_threads("proj-1")
    elapsed = time.monotonic() - t0

    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    child_pid = pids["child_pid"]
    pgid = pids["pgid"]
    try:
        assert marker_file.read_text(encoding="utf-8") == "sigterm-handled"
        assert (pgid, signal.SIGTERM) in signals_sent
        assert (pgid, signal.SIGKILL) not in signals_sent
        # Should finish promptly once child handles SIGTERM, not wait full 1.0s grace.
        assert elapsed < 0.9
        assert not _is_process_zombie(child_pid)
        assert not _is_process_present(child_pid)
    finally:
        _cleanup_pids([child_pid])


@pytest.mark.asyncio
async def test_t3_client_timeout_escalates_to_sigkill_for_sigterm_ignoring_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "pids.json"
    cli = _create_sigterm_ignoring_child_cli(tmp_path / "stubborn-child-t3", pid_file)
    monkeypatch.setattr(t3_client_mod, "_TERM_GRACE_SECONDS", 0.15)

    signals_sent: list[tuple[int, int]] = []
    real_killpg = os.killpg

    def _spy_killpg(pgid: int, sig: int) -> None:
        if sig != 0:
            signals_sent.append((pgid, sig))
        real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", _spy_killpg)

    client = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli, timeout_seconds=0.2)
    with pytest.raises(T3ClientError, match="timed out"):
        await client.list_threads("proj-1")

    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    child_pid = pids["child_pid"]
    pgid = pids["pgid"]
    try:
        assert (pgid, signal.SIGTERM) in signals_sent
        assert (pgid, signal.SIGKILL) in signals_sent
        assert signals_sent.index((pgid, signal.SIGTERM)) < signals_sent.index(
            (pgid, signal.SIGKILL)
        )
        assert not _is_process_zombie(child_pid)
        assert not _is_process_present(child_pid)
    finally:
        _cleanup_pids([child_pid])


@pytest.mark.asyncio
async def test_t3_client_timeout_escalates_to_sigkill_for_sigterm_ignoring_grandchild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "pids.json"
    gc_ready = tmp_path / "gc-ready"
    cli = _create_sigterm_ignoring_grandchild_cli(
        tmp_path / "stubborn-gc-t3", pid_file, gc_ready
    )
    monkeypatch.setattr(t3_client_mod, "_TERM_GRACE_SECONDS", 0.15)

    signals_sent: list[tuple[int, int]] = []
    real_killpg = os.killpg

    def _spy_killpg(pgid: int, sig: int) -> None:
        if sig != 0:
            signals_sent.append((pgid, sig))
        real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", _spy_killpg)

    client = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli, timeout_seconds=0.35)
    with pytest.raises(T3ClientError, match="timed out"):
        await client.list_threads("proj-1")

    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    child_pid = pids["child_pid"]
    pgid = pids["pgid"]
    gc_pid = pids["grandchild_pid"]
    try:
        assert (pgid, signal.SIGTERM) in signals_sent
        assert (pgid, signal.SIGKILL) in signals_sent
        assert signals_sent.index((pgid, signal.SIGTERM)) < signals_sent.index(
            (pgid, signal.SIGKILL)
        )
        assert not _is_process_zombie(child_pid)
        assert not _is_process_present(child_pid)
        assert await _wait_for_condition(lambda: not _is_process_running(gc_pid))
    finally:
        _cleanup_pids([child_pid, gc_pid])


@pytest.mark.asyncio
async def test_t3_client_waitid_enosys_fallback_kills_group_and_reaps_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "pids.json"
    gc_ready = tmp_path / "gc-ready"
    cli = _create_sigterm_ignoring_grandchild_cli(
        tmp_path / "enosys-gc-t3", pid_file, gc_ready
    )
    monkeypatch.setattr(t3_client_mod, "_TERM_GRACE_SECONDS", 0.12)

    def _enosys_waitid(*args: Any, **kwargs: Any) -> Any:
        raise OSError(errno.ENOSYS, "waitid disabled")

    monkeypatch.setattr(os, "waitid", _enosys_waitid)

    client = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli, timeout_seconds=0.35)
    with pytest.raises(T3ClientError, match="timed out"):
        await client.list_threads("proj-1")

    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    child_pid = pids["child_pid"]
    gc_pid = pids["grandchild_pid"]
    try:
        assert not _is_process_zombie(child_pid)
        assert not _is_process_present(child_pid)
        assert await _wait_for_condition(lambda: not _is_process_running(gc_pid))
    finally:
        _cleanup_pids([child_pid, gc_pid])


@pytest.mark.asyncio
async def test_t3_client_cancellation_kills_process_group_including_grandchild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "pids.json"
    gc_ready = tmp_path / "gc-ready"
    cli = _create_sigterm_ignoring_grandchild_cli(
        tmp_path / "cancel-gc-t3", pid_file, gc_ready
    )
    monkeypatch.setattr(t3_client_mod, "_TERM_GRACE_SECONDS", 0.15)

    client = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli, timeout_seconds=30)
    task = asyncio.create_task(client.list_threads("proj-1"))

    pids = await _wait_for_pid_file(pid_file)
    child_pid = pids["child_pid"]
    gc_pid = pids["grandchild_pid"]
    try:
        assert _is_process_running(gc_pid)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert not _is_process_zombie(child_pid)
        assert not _is_process_present(child_pid)
        assert await _wait_for_condition(lambda: not _is_process_running(gc_pid))
    finally:
        _cleanup_pids([child_pid, gc_pid])


@pytest.mark.asyncio
async def test_t3_client_repeated_cancellation_returns_promptly_and_cleans_resistant_grandchild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "pids.json"
    gc_ready = tmp_path / "gc-ready"
    cli = _create_sigterm_ignoring_grandchild_cli(
        tmp_path / "double-cancel-gc-t3", pid_file, gc_ready
    )
    monkeypatch.setattr(t3_client_mod, "_TERM_GRACE_SECONDS", 0.45)

    client = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli, timeout_seconds=30)
    task = asyncio.create_task(client.list_threads("proj-1"))

    pids = await _wait_for_pid_file(pid_file)
    child_pid = pids["child_pid"]
    gc_pid = pids["grandchild_pid"]
    try:
        assert _is_process_running(gc_pid)
        # First cancel starts SIGTERM + grace_seconds (0.45s) wait in cleanup thread.
        task.cancel()
        await asyncio.sleep(0.05)
        # Second cancel interrupts awaiting cleanup_done immediately.
        t_second = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        second_cancel_elapsed = time.monotonic() - t_second
        # Must propagate immediately without hanging for the remaining ~0.40s grace.
        assert second_cancel_elapsed < 0.25

        # Non-daemon cleanup thread MUST still finish SIGKILL + reap in the background.
        assert await _wait_for_condition(
            lambda: not _is_process_present(child_pid) and not _is_process_running(gc_pid),
            timeout=3.0,
        )
        assert not _is_process_zombie(child_pid)
    finally:
        _cleanup_pids([child_pid, gc_pid])


@pytest.mark.asyncio
async def test_t3_client_independent_of_asyncio_subprocess_internals_timeout_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anti-regression R3/R4: broken asyncio subprocess internals must not affect T3Client."""
    loop = asyncio.get_running_loop()

    async def _broken_make_transport(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("_make_subprocess_transport must never be called")

    async def _broken_connect_read_pipe(*args: Any, **kwargs: Any) -> Any:
        await asyncio.Future()

    async def _broken_create_subprocess_exec(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("asyncio.create_subprocess_exec must never be called")

    monkeypatch.setattr(loop, "_make_subprocess_transport", _broken_make_transport)
    monkeypatch.setattr(loop, "connect_read_pipe", _broken_connect_read_pipe)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _broken_create_subprocess_exec)
    monkeypatch.setattr(t3_client_mod, "_TERM_GRACE_SECONDS", 0.15)

    # 1. Normal call succeeds completely without asyncio subprocess transport.
    fake_cli = _create_fake_t3_cli(tmp_path / "fake-t3")
    client_ok = T3Client(t3_home=tmp_path / ".t3", t3_bin=fake_cli, timeout_seconds=5)
    assert await client_ok.list_threads("proj-1") == [
        {"threadId": "t-1", "projectId": "proj-1", "status": "completed"}
    ]

    # 2. Timeout with SIGTERM-ignoring grandchild: TERM -> KILL, child reaped, grandchild dead.
    pid_file_to = tmp_path / "pids-timeout.json"
    gc_ready_to = tmp_path / "gc-ready-timeout"
    cli_to = _create_sigterm_ignoring_grandchild_cli(
        tmp_path / "gc-timeout-t3", pid_file_to, gc_ready_to
    )
    client_to = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli_to, timeout_seconds=0.35)
    with pytest.raises(T3ClientError, match="timed out"):
        await client_to.list_threads("proj-1")

    pids_to = json.loads(pid_file_to.read_text(encoding="utf-8"))
    try:
        assert not _is_process_zombie(pids_to["child_pid"])
        assert not _is_process_present(pids_to["child_pid"])
        assert await _wait_for_condition(
            lambda: not _is_process_running(pids_to["grandchild_pid"])
        )
    finally:
        _cleanup_pids([pids_to["child_pid"], pids_to["grandchild_pid"]])

    # 3. Cancellation with SIGTERM-ignoring grandchild: TERM -> KILL, child reaped, grandchild dead.
    pid_file_ca = tmp_path / "pids-cancel.json"
    gc_ready_ca = tmp_path / "gc-ready-cancel"
    cli_ca = _create_sigterm_ignoring_grandchild_cli(
        tmp_path / "gc-cancel-t3", pid_file_ca, gc_ready_ca
    )
    client_ca = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli_ca, timeout_seconds=30)
    task = asyncio.create_task(client_ca.list_threads("proj-1"))
    pids_ca = await _wait_for_pid_file(pid_file_ca)
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not _is_process_zombie(pids_ca["child_pid"])
        assert not _is_process_present(pids_ca["child_pid"])
        assert await _wait_for_condition(
            lambda: not _is_process_running(pids_ca["grandchild_pid"])
        )
    finally:
        _cleanup_pids([pids_ca["child_pid"], pids_ca["grandchild_pid"]])


@pytest.mark.asyncio
async def test_t3_client_large_payload_stdin_stdout_stderr_no_deadlock_and_no_fd_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload_size = 200 * 1024  # 200 KiB > 128 KiB and > 64 KiB Linux pipe buffer
    large_message = ("A" * 1023 + "\n") * 200
    assert len(large_message.encode("utf-8")) == payload_size

    large_cli = _create_large_io_cli(tmp_path / "large-io-t3", stderr_size=payload_size)
    pid_file = tmp_path / "fd-pids.json"
    gc_ready = tmp_path / "fd-gc-ready"
    slow_cli = _create_sigterm_ignoring_grandchild_cli(
        tmp_path / "fd-slow-t3", pid_file, gc_ready
    )
    monkeypatch.setattr(t3_client_mod, "_TERM_GRACE_SECONDS", 0.1)

    client_large = T3Client(t3_home=tmp_path / ".t3", t3_bin=large_cli, timeout_seconds=10)
    client_slow = T3Client(t3_home=tmp_path / ".t3", t3_bin=slow_cli, timeout_seconds=0.3)

    # Warm up once to stabilize any runtime FDs, then snapshot open FDs.
    warm = await client_large.send_message("t-warm", "warmup")
    assert warm["receivedLen"] == 6

    fds_before = len(os.listdir("/proc/self/fd"))

    for _ in range(3):
        res = await client_large.send_message("t-large", large_message)
        assert res["receivedLen"] == payload_size
        assert res["echo"] == large_message

    with pytest.raises(T3ClientError, match="timed out"):
        await client_slow.list_threads("proj-1")

    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    try:
        assert not _is_process_present(pids["child_pid"])
        assert await _wait_for_condition(
            lambda: not _is_process_running(pids["grandchild_pid"])
        )
    finally:
        _cleanup_pids([pids["child_pid"], pids["grandchild_pid"]])

    fds_after = len(os.listdir("/proc/self/fd"))
    assert fds_after == fds_before


def _create_close_pipes_then_sleep_cli(
    path: Path,
    pid_file: Path,
    *,
    sleep_seconds: float,
    payload: list[dict[str, Any]],
    after_sleep_marker: Path,
) -> Path:
    script = f"""#!{sys.executable}
import json, os, pathlib, sys, time

pathlib.Path({str(pid_file)!r}).write_text(
    json.dumps({{"child_pid": os.getpid(), "pgid": os.getpgrp()}}),
    encoding="utf-8",
)
sys.stdout.write(json.dumps({payload!r}))
sys.stdout.flush()
sys.stderr.flush()
for fd in (0, 1, 2):
    try:
        os.close(fd)
    except OSError:
        pass
time.sleep({sleep_seconds!r})
pathlib.Path({str(after_sleep_marker)!r}).write_text("completed", encoding="utf-8")
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def test_process_group_alive_fail_closed_distinguishes_gone_from_access_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pgid = 424242

    # 1. os.killpg(pgid, 0) -> ESRCH proves the group is gone, even if /proc is unreadable.
    def _esrch_killpg(_pgid: int, _sig: int) -> None:
        raise ProcessLookupError(errno.ESRCH, "no such process group")

    def _boom_listdir(_path: str) -> list[str]:
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(os, "killpg", _esrch_killpg)
    monkeypatch.setattr(os, "listdir", _boom_listdir)
    assert (
        t3_client_mod._process_group_alive(pgid, leader_pid=pgid, leader_exited=True)
        is False
    )

    # 2. os.killpg(pgid, 0) -> EPERM proves at least one member still exists.
    def _eperm_killpg(_pgid: int, _sig: int) -> None:
        raise PermissionError(errno.EPERM, "operation not permitted")

    monkeypatch.setattr(os, "killpg", _eperm_killpg)
    assert (
        t3_client_mod._process_group_alive(pgid, leader_pid=pgid, leader_exited=True)
        is True
    )

    # 3. os.killpg(pgid, 0) == 0 + transient ENOENT/ESRCH on /proc/<pid>/stat -> group dead (False).
    monkeypatch.setattr(os, "killpg", lambda _pgid, _sig: None)
    monkeypatch.setattr(os, "listdir", lambda _path: [str(pgid), "999901", "999902"])
    real_read_text = Path.read_text

    def _missing_stats(self: Path, *args: Any, **kwargs: Any) -> str:
        if str(self) == "/proc/999901/stat":
            raise FileNotFoundError(errno.ENOENT, "gone", str(self))
        if str(self) == "/proc/999902/stat":
            raise ProcessLookupError(errno.ESRCH, "gone", str(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _missing_stats)
    assert (
        t3_client_mod._process_group_alive(pgid, leader_pid=pgid, leader_exited=True)
        is False
    )

    # 4. os.killpg(pgid, 0) == 0 + PermissionError on /proc/<pid>/stat -> fail-closed (True).
    def _denied_stat(self: Path, *args: Any, **kwargs: Any) -> str:
        if str(self) == "/proc/999901/stat":
            raise PermissionError(errno.EACCES, "denied", str(self))
        if str(self) == "/proc/999902/stat":
            raise FileNotFoundError(errno.ENOENT, "gone", str(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _denied_stat)
    assert (
        t3_client_mod._process_group_alive(pgid, leader_pid=pgid, leader_exited=True)
        is True
    )

    # 5. os.killpg(pgid, 0) == 0 + PermissionError listing /proc -> fail-closed (True).
    monkeypatch.setattr(os, "listdir", _boom_listdir)
    assert (
        t3_client_mod._process_group_alive(pgid, leader_pid=pgid, leader_exited=True)
        is True
    )


@pytest.mark.asyncio
async def test_t3_client_timeout_f1_proc_stat_permission_error_still_escalates_sigkill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1 regression: unreadable /proc/<grandchild_pid>/stat must fail-closed and escalate SIGKILL before wait()."""
    pid_file = tmp_path / "f1-pids.json"
    gc_ready = tmp_path / "f1-gc-ready"
    cli = _create_sigterm_ignoring_grandchild_cli(
        tmp_path / "f1-stubborn-gc-t3", pid_file, gc_ready
    )
    monkeypatch.setattr(t3_client_mod, "_TERM_GRACE_SECONDS", 0.15)

    real_read_text = Path.read_text
    real_killpg = os.killpg
    real_popen_wait = subprocess.Popen.wait
    events: list[tuple[Any, ...]] = []
    denied_hits = 0

    def _deny_grandchild_stat(self: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal denied_hits
        if pid_file.exists():
            try:
                data = json.loads(real_read_text(pid_file, encoding="utf-8"))
                gc_pid = data.get("grandchild_pid")
            except (OSError, ValueError):
                gc_pid = None
            if gc_pid is not None and str(self) == f"/proc/{gc_pid}/stat":
                denied_hits += 1
                raise PermissionError(errno.EACCES, "denied", str(self))
        return real_read_text(self, *args, **kwargs)

    def _spy_killpg(pgid: int, sig: int) -> None:
        if sig != 0:
            events.append(("killpg", pgid, sig))
        real_killpg(pgid, sig)

    def _spy_wait(self: subprocess.Popen[Any], *args: Any, **kwargs: Any) -> int:
        events.append(("wait", self.pid))
        return real_popen_wait(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _deny_grandchild_stat)
    monkeypatch.setattr(os, "killpg", _spy_killpg)
    monkeypatch.setattr(subprocess.Popen, "wait", _spy_wait)

    client = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli, timeout_seconds=0.4)
    with pytest.raises(T3ClientError, match="timed out"):
        await client.list_threads("proj-1")

    # Restore /proc readability before checking final OS process state.
    monkeypatch.undo()

    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    child_pid = pids["child_pid"]
    pgid = pids["pgid"]
    gc_pid = pids["grandchild_pid"]
    try:
        assert denied_hits > 0
        assert ("killpg", pgid, signal.SIGTERM) in events
        assert ("killpg", pgid, signal.SIGKILL) in events
        assert ("wait", child_pid) in events
        assert events.index(("killpg", pgid, signal.SIGTERM)) < events.index(
            ("killpg", pgid, signal.SIGKILL)
        )
        assert events.index(("killpg", pgid, signal.SIGKILL)) < events.index(
            ("wait", child_pid)
        )
        assert not _is_process_zombie(child_pid)
        assert not _is_process_present(child_pid)
        assert await _wait_for_condition(lambda: not _is_process_running(gc_pid))
    finally:
        _cleanup_pids([child_pid, gc_pid])


@pytest.mark.asyncio
async def test_t3_client_f2_waitid_enosys_and_proc_permission_error_times_out_without_blocking_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2 regression: ENOSYS + unreadable /proc/<leader_pid>/stat must time out on schedule without blocking the loop."""
    pid_file = tmp_path / "f2-pids.json"
    after_sleep_marker = tmp_path / "f2-after-sleep"
    cli = _create_close_pipes_then_sleep_cli(
        tmp_path / "f2-close-sleep-t3",
        pid_file,
        sleep_seconds=0.7,
        payload=[{"threadId": "t-late", "status": "ok"}],
        after_sleep_marker=after_sleep_marker,
    )
    monkeypatch.setattr(t3_client_mod, "_TERM_GRACE_SECONDS", 0.12)

    def _enosys_waitid(*args: Any, **kwargs: Any) -> Any:
        raise OSError(errno.ENOSYS, "waitid disabled")

    real_read_text = Path.read_text
    real_killpg = os.killpg
    term_timestamps: list[float] = []
    t0 = 0.0

    def _deny_leader_stat(self: Path, *args: Any, **kwargs: Any) -> str:
        if pid_file.exists():
            try:
                data = json.loads(real_read_text(pid_file, encoding="utf-8"))
                child_pid = data.get("child_pid")
            except (OSError, ValueError):
                child_pid = None
            if child_pid is not None and str(self) == f"/proc/{child_pid}/stat":
                raise PermissionError(errno.EACCES, "denied", str(self))
        return real_read_text(self, *args, **kwargs)

    def _spy_killpg(pgid: int, sig: int) -> None:
        if sig == signal.SIGTERM:
            term_timestamps.append(time.monotonic() - t0)
        real_killpg(pgid, sig)

    monkeypatch.setattr(os, "waitid", _enosys_waitid)
    monkeypatch.setattr(Path, "read_text", _deny_leader_stat)
    monkeypatch.setattr(os, "killpg", _spy_killpg)

    ticks: list[float] = []
    stop_heartbeat = False

    async def _heartbeat() -> None:
        while not stop_heartbeat:
            ticks.append(time.monotonic())
            await asyncio.sleep(0.02)

    client = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli, timeout_seconds=0.35)
    hb_task = asyncio.create_task(_heartbeat())
    t0 = time.monotonic()
    try:
        with pytest.raises(T3ClientError, match="timed out"):
            await client.list_threads("proj-1")
    finally:
        elapsed = time.monotonic() - t0
        stop_heartbeat = True
        await hb_task

    monkeypatch.undo()

    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    child_pid = pids["child_pid"]
    try:
        assert term_timestamps, "SIGTERM must be sent on timeout"
        assert 0.25 <= term_timestamps[0] < 0.55
        assert elapsed < 0.65
        assert not after_sleep_marker.exists()
        assert len(ticks) >= 10
        max_gap = max(b - a for a, b in zip(ticks, ticks[1:]))
        assert max_gap < 0.2, f"event loop blocked for {max_gap:.3f}s"
        assert not _is_process_zombie(child_pid)
        assert not _is_process_present(child_pid)
    finally:
        _cleanup_pids([child_pid])


@pytest.mark.asyncio
async def test_t3_client_f2_waitid_enosys_and_proc_permission_error_fast_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2 fast path: child exiting before timeout under ENOSYS + /proc PermissionError succeeds without blocking loop wait()."""
    pid_file = tmp_path / "f2-fast-pids.json"
    after_sleep_marker = tmp_path / "f2-fast-after-sleep"
    expected = [{"threadId": "t-fast", "status": "completed"}]
    cli = _create_close_pipes_then_sleep_cli(
        tmp_path / "f2-fast-t3",
        pid_file,
        sleep_seconds=0.05,
        payload=expected,
        after_sleep_marker=after_sleep_marker,
    )

    def _enosys_waitid(*args: Any, **kwargs: Any) -> Any:
        raise OSError(errno.ENOSYS, "waitid disabled")

    real_read_text = Path.read_text
    real_popen_wait = subprocess.Popen.wait
    event_loop_thread_id = threading.get_ident()
    wait_called_on_event_loop = False

    def _deny_leader_stat(self: Path, *args: Any, **kwargs: Any) -> str:
        if pid_file.exists():
            try:
                data = json.loads(real_read_text(pid_file, encoding="utf-8"))
                child_pid = data.get("child_pid")
            except (OSError, ValueError):
                child_pid = None
            if child_pid is not None and str(self) == f"/proc/{child_pid}/stat":
                raise PermissionError(errno.EACCES, "denied", str(self))
        return real_read_text(self, *args, **kwargs)

    def _spy_wait(self: subprocess.Popen[Any], *args: Any, **kwargs: Any) -> int:
        nonlocal wait_called_on_event_loop
        if threading.get_ident() == event_loop_thread_id:
            wait_called_on_event_loop = True
        return real_popen_wait(self, *args, **kwargs)

    monkeypatch.setattr(os, "waitid", _enosys_waitid)
    monkeypatch.setattr(Path, "read_text", _deny_leader_stat)
    monkeypatch.setattr(subprocess.Popen, "wait", _spy_wait)

    client = T3Client(t3_home=tmp_path / ".t3", t3_bin=cli, timeout_seconds=0.35)
    t0 = time.monotonic()
    result = await client.list_threads("proj-1")
    elapsed = time.monotonic() - t0

    monkeypatch.undo()

    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    child_pid = pids["child_pid"]
    try:
        assert result == expected
        assert after_sleep_marker.exists()
        assert elapsed < 0.35
        assert not wait_called_on_event_loop
        assert not _is_process_zombie(child_pid)
        assert not _is_process_present(child_pid)
    finally:
        _cleanup_pids([child_pid])
