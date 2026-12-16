from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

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
