from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from fastmcp import Client
from fastmcp.server.auth import AccessToken

from t3_dispatcher.audit import AuditLogger
from t3_dispatcher.config import Settings
from t3_dispatcher.idempotency import (
    IdempotencyStore,
    build_idempotency_scope,
    compute_start_thread_fingerprint,
)
from t3_dispatcher.policy import ClientPolicy, ScopePolicy
from t3_dispatcher.server import create_http_app, create_mcp_server
from t3_dispatcher.t3_client import ProjectInfo, T3Client


class FakeT3Client:
    def __init__(self, projects: list[ProjectInfo], threads: dict[str, dict[str, Any]]) -> None:
        self._projects = list(projects)
        self._threads = dict(threads)
        self.started: list[dict[str, Any]] = []
        self.sent: list[tuple[str, str]] = []
        self.calls: list[str] = []
        self.fetched: list[tuple[str, int]] = []

    def list_projects(self, *, include_archived: bool = False) -> list[ProjectInfo]:
        self.calls.append("list_projects")
        return [
            p for p in self._projects if include_archived or p.archived_at is None
        ]

    def find_project_by_id(
        self, project_id: str, *, include_archived: bool = True
    ) -> ProjectInfo | None:
        self.calls.append("find_project_by_id")
        for p in self._projects:
            if (include_archived or p.archived_at is None) and p.project_id == project_id:
                return p
        return None

    async def create_project(
        self,
        workspace_root: Path,
        *,
        title: str | None = None,
        create_directory: bool = True,
    ) -> dict[str, Any]:
        self.calls.append("create_project")
        if create_directory:
            workspace_root.mkdir(parents=True, exist_ok=True)
        proj = ProjectInfo(
            project_id=f"proj:{workspace_root.name}",
            title=title or workspace_root.name,
            workspace_root=str(workspace_root),
        )
        self._projects.append(proj)
        return proj.to_dict()

    async def list_threads(self, project_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        self.calls.append("list_threads")
        return [
            t["thread"]
            for t in self._threads.values()
            if t["thread"]["projectId"] == project_id
        ][:limit]

    async def start_thread(self, project_id: str, message: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append("start_thread")
        # Mirror T3Client.start_thread argument checks.
        if bool(kwargs.get("provider")) != bool(kwargs.get("model")):
            raise RuntimeError("`provider` and `model` must be provided together")
        self.started.append({"projectId": project_id, "message": message, **kwargs})
        thread_id = f"thread-{len(self.started)}"
        self._threads[thread_id] = {
            "thread": {"threadId": thread_id, "projectId": project_id, "status": "running"},
            "messages": [{"role": "user", "text": message}],
        }
        return {"threadId": thread_id, "projectId": project_id, "status": "running"}

    async def get_thread(self, thread_id: str, *, messages: int = 5) -> dict[str, Any]:
        self.calls.append("get_thread")
        self.fetched.append((thread_id, messages))
        entry = self._threads[thread_id]
        if messages <= 0:
            return {"thread": entry["thread"], "messages": []}
        return entry

    async def send_message(self, thread_id: str, message: str) -> dict[str, Any]:
        self.calls.append("send_message")
        self.sent.append((thread_id, message))
        return {"threadId": thread_id, "queued": True}


@pytest.mark.asyncio
async def test_mcp_tools_enforce_scope_and_write_secret_free_audit(tmp_path: Path) -> None:
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    proj_a_dir = allowed_root / "proj-a"
    proj_a_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    fake_client = FakeT3Client(
        projects=[
            ProjectInfo("p-allowed", "Proj A", str(proj_a_dir)),
            ProjectInfo("p-outside", "External", str(outside_dir)),
            ProjectInfo("p-denied", "Blocked Corp", str(allowed_root / "corp-app")),
        ],
        threads={
            "th-ok": {
                "thread": {"threadId": "th-ok", "projectId": "p-allowed", "status": "idle"},
                "messages": [{"role": "assistant", "text": "done"}],
            },
            "th-out": {
                "thread": {"threadId": "th-out", "projectId": "p-outside", "status": "idle"},
                "messages": [{"role": "assistant", "text": "sensitive"}],
            },
        },
    )

    state_dir = tmp_path / "state"
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_DENY_PATTERNS": "corp",
            "T3_DISPATCHER_DENY_PROVIDERS": "blocked-prov",
            "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        }
    )
    audit = AuditLogger(state_dir)
    mcp = create_mcp_server(settings, t3_client=fake_client, audit_logger=audit)

    async with Client(mcp) as client:
        listed = await client.call_tool("t3_list_projects", {})
        ids = [p["projectId"] for p in listed.data["projects"]]
        assert ids == ["p-allowed"]

        created = await client.call_tool(
            "t3_create_project", {"path": "brand-new", "title": "Brand New"}
        )
        assert created.data["projectId"] == "proj:brand-new"
        assert (allowed_root / "brand-new").is_dir()

        with pytest.raises(Exception, match="outside"):
            await client.call_tool("t3_create_project", {"path": "../escape"})

        started = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed",
                "message": "CONFIDENTIAL_PROMPT_BODY_SHOULD_NOT_BE_LOGGED",
                "title": "Build feature",
            },
        )
        assert started.data["threadId"] == "thread-1"

        with pytest.raises(Exception, match="outside"):
            await client.call_tool(
                "t3_start_thread", {"project_id": "p-outside", "message": "nope"}
            )

        with pytest.raises(Exception, match="not allowed"):
            await client.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed",
                    "message": "hi",
                    "provider": "blocked-prov-1",
                    "model": "m",
                },
            )

        ok_thread = await client.call_tool("t3_get_thread", {"thread_id": "th-ok"})
        assert ok_thread.data["thread"]["threadId"] == "th-ok"

        with pytest.raises(Exception, match="outside"):
            await client.call_tool("t3_get_thread", {"thread_id": "th-out"})

        with pytest.raises(Exception, match="outside"):
            await client.call_tool(
                "t3_send_message", {"thread_id": "th-out", "message": "poke"}
            )

        sent = await client.call_tool(
            "t3_send_message", {"thread_id": "th-ok", "message": "continue"}
        )
        assert sent.data["queued"] is True

    audit_text = audit.path.read_text(encoding="utf-8")
    assert "CONFIDENTIAL_PROMPT_BODY_SHOULD_NOT_BE_LOGGED" not in audit_text
    lines = [json.loads(line) for line in audit_text.splitlines() if line.strip()]
    assert any(e["tool"] == "t3_start_thread" and e["decision"] == "allow" and "message_sha256" in e for e in lines)
    assert any(e["tool"] == "t3_get_thread" and e["decision"] == "deny" for e in lines)


@pytest.mark.asyncio
async def test_allowlist_fails_closed_on_provider(tmp_path: Path) -> None:
    allowed_root = tmp_path / "allowed"
    proj_dir = allowed_root / "proj"
    proj_dir.mkdir(parents=True)
    fake_client = FakeT3Client(
        projects=[ProjectInfo("p1", "Proj", str(proj_dir))],
        threads={
            "th-team": {"thread": {"threadId": "th-team", "projectId": "p1", "providerInstanceId": "claudeAgent_team"}},
            "th-codex": {"thread": {"threadId": "th-codex", "projectId": "p1", "providerInstanceId": "codex_personal"}},
            "th-unknown": {"thread": {"threadId": "th-unknown", "projectId": "p1"}},
        },
    )
    base_env = {
        "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
        "T3_DISPATCHER_STATE_DIR": str(tmp_path / "state"),
        "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        "T3_DISPATCHER_ALLOWED_PROVIDERS": "claudeAgent_team",
    }

    # Allowlist without a default: a missing provider is refused, nothing is started.
    strict_audit = AuditLogger(tmp_path / "state")
    strict = create_mcp_server(
        Settings.from_env(base_env),
        t3_client=fake_client,
        audit_logger=strict_audit,
    )
    async with Client(strict) as client:
        with pytest.raises(Exception, match="provider is required"):
            await client.call_tool("t3_start_thread", {"project_id": "p1", "message": "hi"})
    assert fake_client.started == []
    strict_lines = [json.loads(l) for l in strict_audit.path.read_text().splitlines() if l.strip()]
    assert [(e["tool"], e["decision"]) for e in strict_lines] == [("t3_start_thread", "deny")]

    # With a default: the dispatcher passes the explicit pair to T3.
    audit = AuditLogger(tmp_path / "state2")
    with_default = create_mcp_server(
        Settings.from_env(
            {
                **base_env,
                "T3_DISPATCHER_DEFAULT_PROVIDER": "claudeAgent_team",
                "T3_DISPATCHER_DEFAULT_MODEL": "claude-opus-5-5",
            }
        ),
        t3_client=fake_client,
        audit_logger=audit,
    )
    async with Client(with_default) as client:
        await client.call_tool("t3_start_thread", {"project_id": "p1", "message": "hi"})
        assert fake_client.started[-1]["provider"] == "claudeAgent_team"
        assert fake_client.started[-1]["model"] == "claude-opus-5-5"

        with pytest.raises(Exception, match="`options` requires"):
            await client.call_tool(
                "t3_start_thread",
                {"project_id": "p1", "message": "hi", "options": ["effort=high"]},
            )
        assert len(fake_client.started) == 1

        # Case-insensitive match is canonicalised to the exact T3 instance id.
        await client.call_tool(
            "t3_start_thread",
            {"project_id": "p1", "message": "hi", "provider": "CLAUDEAGENT_TEAM", "model": "claude-sonnet-5-5"},
        )
        assert fake_client.started[-1]["provider"] == "claudeAgent_team"
        assert fake_client.started[-1]["model"] == "claude-sonnet-5-5"

        # Provider without model is a partial pair: refused even for the default provider.
        with pytest.raises(Exception, match="requires `model`"):
            await client.call_tool(
                "t3_start_thread",
                {"project_id": "p1", "message": "hi", "provider": "claudeAgent_team"},
            )
        assert len(fake_client.started) == 2

        sent = await client.call_tool("t3_send_message", {"thread_id": "th-team", "message": "go"})
        assert sent.data["queued"] is True
        with pytest.raises(Exception, match="allowed list") as exc_codex:
            await client.call_tool("t3_send_message", {"thread_id": "th-codex", "message": "go"})
        assert "codex_personal" not in str(exc_codex.value)
        with pytest.raises(Exception, match="unknown"):
            await client.call_tool("t3_send_message", {"thread_id": "th-unknown", "message": "go"})
    assert fake_client.sent == [("th-team", "go")]

    lines = [json.loads(l) for l in audit.path.read_text().splitlines() if l.strip()]
    start = next(e for e in lines if e["tool"] == "t3_start_thread")
    assert start["provider"] == "claudeAgent_team"
    denied = [e for e in lines if e["tool"] == "t3_send_message" and e["decision"] == "deny"]
    assert {e.get("provider") for e in denied} == {"codex_personal", None}
    denied_codex = next(e for e in denied if e.get("provider") == "codex_personal")
    assert denied_codex["reason"] == "Provider is not in the allowed list"
    assert "codex_personal" not in denied_codex["reason"]


@pytest.mark.asyncio
async def test_get_thread_preflights_scope_before_reading_messages(tmp_path: Path) -> None:
    allowed_root = tmp_path / "allowed"
    proj_a_dir = allowed_root / "proj-a"
    proj_a_dir.mkdir(parents=True)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    fake_client = FakeT3Client(
        projects=[
            ProjectInfo("p-allowed", "Proj A", str(proj_a_dir)),
            ProjectInfo("p-outside", "External", str(outside_dir)),
        ],
        threads={
            "th-ok": {
                "thread": {"threadId": "th-ok", "projectId": "p-allowed", "status": "idle"},
                "messages": [{"role": "assistant", "text": "done"}],
            },
            "th-out": {
                "thread": {"threadId": "th-out", "projectId": "p-outside", "status": "idle"},
                "messages": [{"role": "assistant", "text": "TOP_SECRET_OUTSIDE_MESSAGE"}],
            },
            "th-no-proj": {
                "thread": {"threadId": "th-no-proj", "status": "idle"},
                "messages": [{"role": "assistant", "text": "ORPHAN_SECRET"}],
            },
        },
    )

    state_dir = tmp_path / "state"
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        }
    )
    audit = AuditLogger(state_dir)
    mcp = create_mcp_server(settings, t3_client=fake_client, audit_logger=audit)

    async with Client(mcp) as client:
        with pytest.raises(Exception, match="outside"):
            await client.call_tool("t3_get_thread", {"thread_id": "th-out", "messages": 25})
        assert fake_client.fetched == [("th-out", 0)]

        fake_client.fetched.clear()
        with pytest.raises(Exception, match="does not belong to an allowed project"):
            await client.call_tool("t3_get_thread", {"thread_id": "th-no-proj", "messages": 10})
        assert fake_client.fetched == [("th-no-proj", 0)]

        fake_client.fetched.clear()
        meta_only = await client.call_tool(
            "t3_get_thread", {"thread_id": "th-ok", "messages": 0}
        )
        assert meta_only.data["thread"]["threadId"] == "th-ok"
        assert meta_only.data["messages"] == []
        assert fake_client.fetched == [("th-ok", 0)]

        fake_client.fetched.clear()
        with_msgs = await client.call_tool(
            "t3_get_thread", {"thread_id": "th-ok", "messages": 5}
        )
        assert with_msgs.data["messages"] == [{"role": "assistant", "text": "done"}]
        assert fake_client.fetched == [("th-ok", 0), ("th-ok", 5)]

    lines = [json.loads(line) for line in audit.path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [(e["tool"], e["thread_id"], e["decision"]) for e in lines] == [
        ("t3_get_thread", "th-out", "deny"),
        ("t3_get_thread", "th-no-proj", "deny"),
        ("t3_get_thread", "th-ok", "allow"),
        ("t3_get_thread", "th-ok", "allow"),
    ]


@pytest.mark.asyncio
async def test_get_thread_fails_closed_if_project_changes_between_reads(tmp_path: Path) -> None:
    allowed_root = tmp_path / "allowed"
    proj_a_dir = allowed_root / "proj-a"
    proj_a_dir.mkdir(parents=True)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    class DriftingProjectClient(FakeT3Client):
        async def get_thread(self, thread_id: str, *, messages: int = 5) -> dict[str, Any]:
            self.fetched.append((thread_id, messages))
            if messages <= 0:
                return {
                    "thread": {"threadId": thread_id, "projectId": "p-allowed", "status": "idle"},
                    "messages": [],
                }
            if thread_id == "th-drift-outside":
                return {
                    "thread": {"threadId": thread_id, "projectId": "p-outside", "status": "idle"},
                    "messages": [{"role": "assistant", "text": "LEAKED_MESSAGE"}],
                }
            return {
                "thread": {"threadId": thread_id, "status": "idle"},
                "messages": [{"role": "assistant", "text": "MISSING_PROJECT"}],
            }

    drifting_client = DriftingProjectClient(
        projects=[
            ProjectInfo("p-allowed", "Proj A", str(proj_a_dir)),
            ProjectInfo("p-outside", "External", str(outside_dir)),
        ],
        threads={},
    )
    state_dir = tmp_path / "state"
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        }
    )
    audit = AuditLogger(state_dir)
    mcp = create_mcp_server(settings, t3_client=drifting_client, audit_logger=audit)

    async with Client(mcp) as client:
        with pytest.raises(Exception, match="changed"):
            await client.call_tool(
                "t3_get_thread", {"thread_id": "th-drift-outside", "messages": 5}
            )
        with pytest.raises(Exception, match="changed"):
            await client.call_tool(
                "t3_get_thread", {"thread_id": "th-drift-missing", "messages": 5}
            )

    assert drifting_client.fetched == [
        ("th-drift-outside", 0),
        ("th-drift-outside", 5),
        ("th-drift-missing", 0),
        ("th-drift-missing", 5),
    ]
    lines = [json.loads(line) for line in audit.path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [(e["tool"], e["thread_id"], e["decision"]) for e in lines] == [
        ("t3_get_thread", "th-drift-outside", "deny"),
        ("t3_get_thread", "th-drift-missing", "deny"),
    ]


@pytest.mark.asyncio
async def test_mcp_flag_injection_rejected_before_cli_exec_with_real_t3_client(
    tmp_path: Path,
) -> None:
    allowed_root = tmp_path / "allowed"
    proj_a_dir = allowed_root / "proj-a"
    proj_a_dir.mkdir(parents=True)

    t3_home = tmp_path / ".t3"
    db_path = t3_home / "userdata" / "statev2.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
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
    con.execute(
        "INSERT INTO projection_projects VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("p-allowed", "Proj A", str(proj_a_dir), None, None, None, "2026-01-01", "2026-01-02"),
    )
    con.commit()
    con.close()

    sentinel = tmp_path / "cli-executed"
    fake_cli = tmp_path / "sentinel-t3"
    fake_cli.write_text(
        f"""#!{sys.executable}
import json, pathlib, sys
pathlib.Path({str(sentinel)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
sys.exit(99)
""",
        encoding="utf-8",
    )
    os.chmod(fake_cli, 0o755)

    real_client = T3Client(t3_home=t3_home, t3_bin=fake_cli)
    state_dir = tmp_path / "state"
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_T3_HOME": str(t3_home),
            "T3_DISPATCHER_T3_BIN": str(fake_cli),
            "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        }
    )
    audit = AuditLogger(state_dir)
    mcp = create_mcp_server(settings, t3_client=real_client, audit_logger=audit)

    async with Client(mcp) as client:
        with pytest.raises(Exception, match="Invalid `thread_id`"):
            await client.call_tool("t3_get_thread", {"thread_id": "--help"})

        with pytest.raises(Exception, match="Invalid `thread_id`"):
            await client.call_tool(
                "t3_send_message", {"thread_id": "--help", "message": "hi"}
            )

        with pytest.raises(Exception, match="Invalid `title`"):
            await client.call_tool(
                "t3_start_thread",
                {"project_id": "p-allowed", "message": "hi", "title": "--evil"},
            )

        with pytest.raises(Exception, match="Invalid `title`"):
            await client.call_tool(
                "t3_create_project",
                {"path": "should-not-exist", "title": "--evil"},
            )

    assert not sentinel.exists()
    assert not (allowed_root / "should-not-exist").exists()

    lines = [json.loads(line) for line in audit.path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [(e["tool"], e["decision"]) for e in lines] == [
        ("t3_get_thread", "error"),
        ("t3_send_message", "error"),
        ("t3_start_thread", "error"),
        ("t3_create_project", "error"),
    ]


@pytest.mark.asyncio
async def test_mutable_tools_fail_closed_before_t3_client_on_insecure_audit_mode(
    tmp_path: Path,
) -> None:
    allowed_root = tmp_path / "allowed"
    proj_dir = allowed_root / "proj-a"
    proj_dir.mkdir(parents=True)
    state_dir = tmp_path / "state"

    fake_client = FakeT3Client(
        projects=[ProjectInfo("p-allowed", "Proj A", str(proj_dir))],
        threads={
            "th-ok": {
                "thread": {"threadId": "th-ok", "projectId": "p-allowed", "status": "idle"},
                "messages": [],
            }
        },
    )
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        }
    )
    audit = AuditLogger(state_dir)
    audit.path.write_text("", encoding="utf-8")
    mcp = create_mcp_server(settings, t3_client=fake_client, audit_logger=audit)

    async with Client(mcp) as client:
        # A/B: 0644 and 0700 fail closed BEFORE any mutating t3_client/CLI call across all mutable tools.
        # (t3_start_thread validates project scope via read-only find_project_by_id before ensure_ready.)
        for bad_mode in (0o644, 0o700):
            fake_client.calls.clear()
            os.chmod(audit.path, bad_mode)
            for _ in range(2):
                with pytest.raises(Exception, match="0600"):
                    await client.call_tool(
                        "t3_start_thread",
                        {"project_id": "p-allowed", "message": "should not run"},
                    )
            with pytest.raises(Exception, match="0600"):
                await client.call_tool(
                    "t3_send_message",
                    {"thread_id": "th-ok", "message": "should not send"},
                )
            with pytest.raises(Exception, match="0600"):
                await client.call_tool(
                    "t3_create_project",
                    {"path": "should-not-create"},
                )

            assert [c for c in fake_client.calls if c != "find_project_by_id"] == []
            assert fake_client.started == []
            assert fake_client.sent == []
            assert not (state_dir / "idempotency.jsonl").exists()
            assert not (allowed_root / "should-not-create").exists()
            assert audit.path.read_text(encoding="utf-8") == ""

        # C: 0600 succeeds on two consecutive mutable calls and writes 2 audit records.
        os.chmod(audit.path, 0o600)
        first = await client.call_tool(
            "t3_start_thread",
            {"project_id": "p-allowed", "message": "first ok"},
        )
        second = await client.call_tool(
            "t3_start_thread",
            {"project_id": "p-allowed", "message": "second ok"},
        )
        assert first.data["threadId"] == "thread-1"
        assert second.data["threadId"] == "thread-2"
        assert len(fake_client.started) == 2

    lines = [json.loads(line) for line in audit.path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 2
    assert [e["thread_id"] for e in lines] == ["thread-1", "thread-2"]
    assert all(e["decision"] == "allow" for e in lines)


@pytest.mark.asyncio
async def test_post_execution_audit_failure_reports_executed_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed_root = tmp_path / "allowed"
    proj_dir = allowed_root / "proj-a"
    proj_dir.mkdir(parents=True)
    state_dir = tmp_path / "state"

    fake_client = FakeT3Client(
        projects=[ProjectInfo("p-allowed", "Proj A", str(proj_dir))],
        threads={
            "th-ok": {
                "thread": {"threadId": "th-ok", "projectId": "p-allowed", "status": "idle"},
                "messages": [],
            }
        },
    )
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        }
    )
    audit = AuditLogger(state_dir)
    mcp = create_mcp_server(settings, t3_client=fake_client, audit_logger=audit)

    def fail_record(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise OSError("No space left on device")

    monkeypatch.setattr(audit, "record", fail_record)

    async with Client(mcp) as client:
        with pytest.raises(Exception) as start_exc:
            await client.call_tool(
                "t3_start_thread",
                {"project_id": "p-allowed", "message": "launch once"},
            )
        start_msg = str(start_exc.value)
        assert "executed=True" in start_msg
        assert "audit_failed=True" in start_msg
        assert "thread_id=thread-1" in start_msg
        assert "do not retry blindly" in start_msg.lower()
        assert len(fake_client.started) == 1

        with pytest.raises(Exception) as send_exc:
            await client.call_tool(
                "t3_send_message",
                {"thread_id": "th-ok", "message": "deliver once"},
            )
        send_msg = str(send_exc.value)
        assert "executed=True" in send_msg
        assert "audit_failed=True" in send_msg
        assert "thread_id=th-ok" in send_msg
        assert "do not retry blindly" in send_msg.lower()
        assert fake_client.sent == [("th-ok", "deliver once")]

        with pytest.raises(Exception) as create_exc:
            await client.call_tool(
                "t3_create_project",
                {"path": "post-audit-fail"},
            )
        create_msg = str(create_exc.value)
        assert "executed=True" in create_msg
        assert "audit_failed=True" in create_msg
        assert "project_id=proj:post-audit-fail" in create_msg
        assert "do not retry blindly" in create_msg.lower()
        assert (allowed_root / "post-audit-fail").is_dir()


@pytest.mark.asyncio
async def test_concurrent_mode_change_between_preflight_and_record_reports_post_execution(
    tmp_path: Path,
) -> None:
    allowed_root = tmp_path / "allowed"
    proj_dir = allowed_root / "proj-a"
    proj_dir.mkdir(parents=True)
    state_dir = tmp_path / "state"
    audit = AuditLogger(state_dir)

    class RacingClient(FakeT3Client):
        async def start_thread(
            self, project_id: str, message: str, **kwargs: Any
        ) -> dict[str, Any]:
            result = await super().start_thread(project_id, message, **kwargs)
            os.chmod(audit.path, 0o644)
            return result

    fake_client = RacingClient(
        projects=[ProjectInfo("p-allowed", "Proj A", str(proj_dir))],
        threads={},
    )
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        }
    )
    mcp = create_mcp_server(settings, t3_client=fake_client, audit_logger=audit)

    async with Client(mcp) as client:
        with pytest.raises(Exception) as exc_info:
            await client.call_tool(
                "t3_start_thread",
                {"project_id": "p-allowed", "message": "race condition"},
            )
    msg = str(exc_info.value)
    assert "executed=True" in msg
    assert "audit_failed=True" in msg
    assert "thread_id=thread-1" in msg
    assert len(fake_client.started) == 1


def _build_idempotency_test_env(
    tmp_path: Path,
) -> tuple[Settings, FakeT3Client, AuditLogger, IdempotencyStore]:
    allowed_root = tmp_path / "allowed"
    proj_a = allowed_root / "proj-a"
    proj_b = allowed_root / "proj-b"
    proj_a.mkdir(parents=True)
    proj_b.mkdir(parents=True)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    fake_client = FakeT3Client(
        projects=[
            ProjectInfo("p-allowed-a", "Proj A", str(proj_a)),
            ProjectInfo("p-allowed-b", "Proj B", str(proj_b)),
            ProjectInfo("p-outside", "External", str(outside_dir)),
        ],
        threads={},
    )
    state_dir = tmp_path / "state"
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        }
    )
    audit = AuditLogger(state_dir)
    store = IdempotencyStore(state_dir)
    return settings, fake_client, audit, store


@pytest.mark.asyncio
async def test_start_thread_idempotency_replay_conflict_invalid_and_scope_order(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)
    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )
    # Also verify create_http_app accepts idempotency_store keyword-only argument.
    assert (
        create_http_app(
            settings,
            t3_client=fake_client,
            audit_logger=audit,
            idempotency_store=store,
        )
        is not None
    )

    secret_body = "CONFIDENTIAL_IDEMPOTENCY_PROMPT_DO_NOT_LOG"
    async with Client(mcp) as client:
        first = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": secret_body,
                "title": "Run task",
                "idempotency_key": "req-2026:1",
            },
        )
        assert first.data["threadId"] == "thread-1"
        assert len(fake_client.started) == 1

        # Exact replay returns the cached thread without invoking start_thread again.
        replay = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": secret_body,
                "title": "Run task",
                "idempotency_key": "req-2026:1",
            },
        )
        assert replay.data == first.data
        assert len(fake_client.started) == 1

        # Conflict on different message.
        with pytest.raises(Exception, match="Idempotency conflict|different request payload"):
            await client.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": "changed message body",
                    "title": "Run task",
                    "idempotency_key": "req-2026:1",
                },
            )
        assert len(fake_client.started) == 1

        # Conflict on different allowed project_id.
        with pytest.raises(Exception, match="Idempotency conflict|different request payload"):
            await client.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-b",
                    "message": secret_body,
                    "title": "Run task",
                    "idempotency_key": "req-2026:1",
                },
            )
        assert len(fake_client.started) == 1

        # Invalid idempotency keys are denied before invoking start_thread.
        for bad_key in (" bad", "../x"):
            with pytest.raises(Exception, match="idempotency_key"):
                await client.call_tool(
                    "t3_start_thread",
                    {
                        "project_id": "p-allowed-a",
                        "message": "hello",
                        "idempotency_key": bad_key,
                    },
                )
        assert len(fake_client.started) == 1

        # Disallowed project with an already-used idempotency key fails on scope first,
        # without revealing conflict or cached state.
        with pytest.raises(Exception, match="outside"):
            await client.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-outside",
                    "message": secret_body,
                    "title": "Run task",
                    "idempotency_key": "req-2026:1",
                },
            )
        assert len(fake_client.started) == 1

    audit_text = audit.path.read_text(encoding="utf-8")
    store_text = store.path.read_text(encoding="utf-8")
    assert secret_body not in audit_text
    assert secret_body not in store_text

    entries = [json.loads(line) for line in audit_text.splitlines() if line.strip()]
    assert len(entries) == 7
    assert entries[0]["decision"] == "allow"
    assert entries[0]["thread_id"] == "thread-1"
    assert entries[0].get("reason") is None

    assert entries[1]["decision"] == "allow"
    assert entries[1]["thread_id"] == "thread-1"
    assert entries[1]["reason"] == "idempotent_replay"

    # Conflicts (entries 2, 3), invalid keys (entries 4, 5), and out-of-scope project (entry 6).
    for idx in (2, 3, 4, 5, 6):
        assert entries[idx]["decision"] == "deny"
    assert "outside" in entries[6]["reason"]


@pytest.mark.asyncio
async def test_start_thread_idempotency_transient_failure_does_not_persist(
    tmp_path: Path,
) -> None:
    """Provably pre-effect failure (before_effect=True) releases reservation so retry succeeds."""
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)

    class PreEffectFailure(RuntimeError):
        before_effect = True

    attempts = 0
    original_start_thread = fake_client.start_thread

    async def flaky_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PreEffectFailure("pre-effect validation failure")
        return await original_start_thread(project_id, message, **kwargs)

    fake_client.start_thread = flaky_start_thread  # type: ignore[method-assign]

    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )
    async with Client(mcp) as client:
        with pytest.raises(Exception, match="pre-effect validation failure"):
            await client.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": "retryable task",
                    "idempotency_key": "retry-key-1",
                },
            )
        assert len(fake_client.started) == 0
        # Reservation was persisted as in_flight before dispatch and explicitly released via aborted.
        pre_retry_records = [
            json.loads(line)
            for line in store.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [r["status"] for r in pre_retry_records] == ["in_flight", "aborted"]

        succeeded = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": "retryable task",
                "idempotency_key": "retry-key-1",
            },
        )
        assert succeeded.data["threadId"] == "thread-1"
        assert len(fake_client.started) == 1

    final_records = [
        json.loads(line)
        for line in store.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["status"] for r in final_records] == [
        "in_flight",
        "aborted",
        "in_flight",
        "completed",
    ]

    entries = [
        json.loads(line)
        for line in audit.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [e["decision"] for e in entries] == ["error", "allow"]


@pytest.mark.asyncio
async def test_f1_abort_write_failure_keeps_in_flight_reservation_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)

    class PreEffectFailure(RuntimeError):
        before_effect = True

    async def failing_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        raise PreEffectFailure("pre-effect backend rejection")

    fake_client.start_thread = failing_start_thread  # type: ignore[method-assign]

    real_write = os.write
    fail_abort_write = True

    def fail_on_abort(fd: int, data: Any) -> int:
        raw = bytes(data)
        if fail_abort_write and b'"aborted"' in raw:
            raise OSError("abort fsync I/O failure")
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", fail_on_abort)

    mcp = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )
    payload = {
        "project_id": "p-allowed-a",
        "message": "abort fail task",
        "idempotency_key": "abort-fail-1",
    }

    async with Client(mcp) as client:
        with pytest.raises(Exception, match="in_flight|reconcil"):
            await client.call_tool("t3_start_thread", payload)

        # in_flight record remains intact on disk; subsequent retry fails closed.
        fail_abort_write = False
        records = [
            json.loads(line)
            for line in store.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [r["status"] for r in records] == ["in_flight"]

        with pytest.raises(Exception, match="in[ _-]?flight|reconcil"):
            await client.call_tool("t3_start_thread", payload)
        assert len(fake_client.started) == 0


@pytest.mark.asyncio
async def test_start_thread_idempotency_serializes_concurrent_calls(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)
    original_start_thread = fake_client.start_thread

    async def slow_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        return await original_start_thread(project_id, message, **kwargs)

    fake_client.start_thread = slow_start_thread  # type: ignore[method-assign]

    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )
    async with Client(mcp) as client:
        payload = {
            "project_id": "p-allowed-a",
            "message": "concurrent task",
            "idempotency_key": "concurrent-key-1",
        }
        res_1, res_2 = await asyncio.gather(
            client.call_tool("t3_start_thread", payload),
            client.call_tool("t3_start_thread", payload),
        )
        assert res_1.data["threadId"] == "thread-1"
        assert res_2.data["threadId"] == "thread-1"
        assert len(fake_client.started) == 1

    assert store._key_locks == {}
    entries = [
        json.loads(line)
        for line in audit.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(entries) == 2
    assert {e.get("reason") for e in entries} == {None, "idempotent_replay"}


@pytest.mark.asyncio
async def test_start_thread_without_idempotency_key_keeps_legacy_behavior(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)
    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )
    async with Client(mcp) as client:
        first = await client.call_tool(
            "t3_start_thread",
            {"project_id": "p-allowed-a", "message": "same prompt"},
        )
        second = await client.call_tool(
            "t3_start_thread",
            {"project_id": "p-allowed-a", "message": "same prompt"},
        )
        assert first.data["threadId"] == "thread-1"
        assert second.data["threadId"] == "thread-2"
        assert len(fake_client.started) == 2

    assert not store.path.exists()


@pytest.mark.asyncio
async def test_start_thread_never_persists_echoed_message_in_store_or_audit(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)

    marker_ok = "SYNTHETIC_ECHOED_RESPONSE_MARKER_9911"
    marker_err = "SYNTHETIC_ECHOED_ERROR_MARKER_8822"
    short_ok = "X9K"
    short_err = "Q7Z"

    async def echoing_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        if message in (marker_err, short_err):
            raise RuntimeError(f"backend failed with prompt: {message}")
        return {
            "threadId": "th-echo",
            "projectId": project_id,
            "status": "running",
            "title": f"Task: {message}",
            "echoMessage": message,
            "messages": [{"role": "user", "text": message}],
        }

    fake_client.start_thread = echoing_start_thread  # type: ignore[method-assign]
    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )

    async with Client(mcp) as client:
        for key, body in (("echo-ok-1", marker_ok), ("echo-ok-short", short_ok)):
            ok_res = await client.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": body,
                    "idempotency_key": key,
                },
            )
            assert ok_res.data["threadId"] == "th-echo"
            assert "echoMessage" not in ok_res.data
            assert "messages" not in ok_res.data
            assert body not in json.dumps(ok_res.data)

        for key, body in (("echo-err-1", marker_err), ("echo-err-short", short_err)):
            with pytest.raises(Exception, match="backend failed"):
                await client.call_tool(
                    "t3_start_thread",
                    {
                        "project_id": "p-allowed-a",
                        "message": body,
                        "idempotency_key": key,
                    },
                )

    store_text = store.path.read_text(encoding="utf-8")
    audit_text = audit.path.read_text(encoding="utf-8")
    for marker in (marker_ok, marker_err, short_ok, short_err):
        assert marker not in store_text
        assert marker not in audit_text
    assert "[REDACTED]" in store_text
    assert "[REDACTED]" in audit_text


@pytest.mark.asyncio
async def test_f1_cross_instance_concurrent_same_payload_creates_single_thread(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store_1 = _build_idempotency_test_env(tmp_path)
    store_2 = IdempotencyStore(settings.state_dir)
    audit_2 = AuditLogger(settings.state_dir)

    entered_backend = asyncio.Event()
    release_backend = asyncio.Event()
    backend_invocations = 0
    original_start_thread = fake_client.start_thread

    async def gated_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        nonlocal backend_invocations
        backend_invocations += 1
        if backend_invocations == 1:
            entered_backend.set()
            await release_backend.wait()
        return await original_start_thread(project_id, message, **kwargs)

    fake_client.start_thread = gated_start_thread  # type: ignore[method-assign]

    mcp_1 = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store_1
    )
    mcp_2 = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit_2, idempotency_store=store_2
    )

    payload = {
        "project_id": "p-allowed-a",
        "message": "cross-instance same payload",
        "idempotency_key": "cross-same-1",
    }

    async with Client(mcp_1) as client_1, Client(mcp_2) as client_2:
        task_1 = asyncio.create_task(client_1.call_tool("t3_start_thread", payload))
        await asyncio.wait_for(entered_backend.wait(), timeout=2.0)

        # Second independent instance racing while first is in-flight must fail closed
        # without ever invoking start_thread.
        with pytest.raises(Exception, match="in[ _-]?flight|reconcil"):
            await client_2.call_tool("t3_start_thread", payload)
        assert len(fake_client.started) == 0

        release_backend.set()
        res_1 = await task_1
        assert res_1.data["threadId"] == "thread-1"
        assert len(fake_client.started) == 1

        # Once completed, the second instance replays the persisted result with zero backend calls.
        replay_2 = await client_2.call_tool("t3_start_thread", payload)
        assert replay_2.data["threadId"] == "thread-1"
        assert len(fake_client.started) == 1


@pytest.mark.asyncio
async def test_f1_cross_instance_concurrent_different_payload_conflicts_before_backend(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store_1 = _build_idempotency_test_env(tmp_path)
    store_2 = IdempotencyStore(settings.state_dir)
    audit_2 = AuditLogger(settings.state_dir)

    entered_backend = asyncio.Event()
    release_backend = asyncio.Event()
    backend_invocations = 0
    original_start_thread = fake_client.start_thread

    async def gated_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        nonlocal backend_invocations
        backend_invocations += 1
        if backend_invocations == 1:
            entered_backend.set()
            await release_backend.wait()
        return await original_start_thread(project_id, message, **kwargs)

    fake_client.start_thread = gated_start_thread  # type: ignore[method-assign]

    mcp_1 = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store_1
    )
    mcp_2 = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit_2, idempotency_store=store_2
    )

    async with Client(mcp_1) as client_1, Client(mcp_2) as client_2:
        task_1 = asyncio.create_task(
            client_1.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": "payload alpha",
                    "idempotency_key": "cross-diff-1",
                },
            )
        )
        await asyncio.wait_for(entered_backend.wait(), timeout=2.0)

        with pytest.raises(Exception, match="conflict|different request payload"):
            await client_2.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": "payload beta",
                    "idempotency_key": "cross-diff-1",
                },
            )
        assert backend_invocations == 1

        release_backend.set()
        res_1 = await task_1
        assert res_1.data["threadId"] == "thread-1"
        assert backend_invocations == 1
        assert len(fake_client.started) == 1


@pytest.mark.asyncio
async def test_f2_post_creation_persistence_failure_fails_closed_on_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)
    mcp_1 = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )

    real_write = os.write
    fail_completed_write = True

    def failing_write(fd: int, data: Any) -> int:
        raw = bytes(data)
        if fail_completed_write and b'"thread-1"' in raw:
            raise OSError("No space left on device")
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", failing_write)

    payload = {
        "project_id": "p-allowed-a",
        "message": "create once only",
        "idempotency_key": "persist-fail-1",
    }

    async with Client(mcp_1) as client_1:
        with pytest.raises(Exception) as first_exc:
            await client_1.call_tool("t3_start_thread", payload)
        first_msg = str(first_exc.value)
        assert "thread-1" in first_msg
        assert "reconcil" in first_msg.lower() or "do not retry blindly" in first_msg.lower()
        assert len(fake_client.started) == 1

        # Even after disk recovers, retry on the SAME instance must fail closed (never create thread-2).
        fail_completed_write = False
        with pytest.raises(Exception, match="in[ _-]?flight|reconcil"):
            await client_1.call_tool("t3_start_thread", payload)
        assert len(fake_client.started) == 1

    # Retry on a BRAND-NEW instance pointing to the same state_dir must also fail closed.
    store_new = IdempotencyStore(settings.state_dir)
    mcp_2 = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=AuditLogger(settings.state_dir),
        idempotency_store=store_new,
    )
    async with Client(mcp_2) as client_2:
        with pytest.raises(Exception, match="in[ _-]?flight|reconcil"):
            await client_2.call_tool("t3_start_thread", payload)
        assert len(fake_client.started) == 1


@pytest.mark.asyncio
async def test_f3_sanitization_preserves_structured_ids_when_message_matches_prefix(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)

    async def structured_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        fake_client.started.append({"projectId": project_id, "message": message, **kwargs})
        return {
            "threadId": "thread-1",
            "projectId": project_id,
            "status": "running",
            "title": f"Work on {message} now",
            "thread": {
                "threadId": "thread-1",
                "projectId": project_id,
                "status": "running",
                "title": f"Nested {message}",
            },
        }

    fake_client.start_thread = structured_start_thread  # type: ignore[method-assign]
    mcp = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )

    async with Client(mcp) as client:
        for key, msg in (("f3-thread", "thread"), ("f3-task", "task")):
            created = await client.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": msg,
                    "idempotency_key": key,
                },
            )
            assert created.data["threadId"] == "thread-1"
            assert created.data["projectId"] == "p-allowed-a"
            assert created.data["thread"]["threadId"] == "thread-1"
            assert created.data["title"] == "Work on [REDACTED] now"
            assert created.data["thread"]["title"] == "Nested [REDACTED]"

            replayed = await client.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": msg,
                    "idempotency_key": key,
                },
            )
            assert replayed.data == created.data
            assert replayed.data["threadId"] == "thread-1"
            assert replayed.data["thread"]["threadId"] == "thread-1"

    assert len(fake_client.started) == 2


@pytest.mark.asyncio
async def test_f4_oauth_clients_with_same_github_login_are_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import t3_dispatcher.server as server_mod

    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)
    mcp = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )

    current_token: AccessToken | None = None
    monkeypatch.setattr(server_mod, "get_access_token", lambda: current_token)

    tok_a = AccessToken(
        token="tok-a",
        client_id="client-a",
        scopes=["user"],
        claims={"login": "jeff"},
    )
    tok_b = AccessToken(
        token="tok-b",
        client_id="client-b",
        scopes=["user"],
        claims={"login": "jeff"},
    )

    async with Client(mcp) as client:
        # Client A creates thread-1 under shared key.
        current_token = tok_a
        res_a1 = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": "same prompt",
                "idempotency_key": "shared-oauth-key",
            },
        )
        assert res_a1.data["threadId"] == "thread-1"

        # Client B with SAME GitHub login and SAME key + payload must NOT cross-replay client-a.
        current_token = tok_b
        res_b1 = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": "same prompt",
                "idempotency_key": "shared-oauth-key",
            },
        )
        assert res_b1.data["threadId"] == "thread-2"

        # Client B with DIFFERENT payload on a key already used by Client A must NOT conflict.
        current_token = tok_a
        res_a_other = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": "prompt from client a",
                "idempotency_key": "shared-conflict-check",
            },
        )
        assert res_a_other.data["threadId"] == "thread-3"

        current_token = tok_b
        res_b_other = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": "different prompt from client b",
                "idempotency_key": "shared-conflict-check",
            },
        )
        assert res_b_other.data["threadId"] == "thread-4"

        # Each client still replays strictly within its own (client_id, actor) scope.
        current_token = tok_a
        replay_a = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": "same prompt",
                "idempotency_key": "shared-oauth-key",
            },
        )
        assert replay_a.data["threadId"] == "thread-1"

        current_token = tok_b
        replay_b = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": "same prompt",
                "idempotency_key": "shared-oauth-key",
            },
        )
        assert replay_b.data["threadId"] == "thread-2"

        # Delimiter collision resistance: ("a:b", "c") vs ("a", "b:c") must stay isolated.
        current_token = AccessToken(
            token="tok-delim-1", client_id="a:b", scopes=["user"], claims={"login": "c"}
        )
        delim_1 = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": "delim prompt",
                "idempotency_key": "delim-key",
            },
        )
        current_token = AccessToken(
            token="tok-delim-2", client_id="a", scopes=["user"], claims={"login": "b:c"}
        )
        delim_2 = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": "delim prompt",
                "idempotency_key": "delim-key",
            },
        )
        assert delim_1.data["threadId"] != delim_2.data["threadId"]

    assert len(fake_client.started) == 6


@pytest.mark.asyncio
async def test_completed_persisted_before_post_mutation_audit_failure_prevents_duplicate_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)
    mcp = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )

    real_record = audit.record
    fail_audit = True

    def maybe_fail_record(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if fail_audit:
            raise OSError("No space left on device")
        return real_record(*args, **kwargs)

    monkeypatch.setattr(audit, "record", maybe_fail_record)

    payload = {
        "project_id": "p-allowed-a",
        "message": "launch with idempotency and audit failure",
        "idempotency_key": "audit-fail-after-complete",
    }

    async with Client(mcp) as client:
        with pytest.raises(Exception) as exc_info:
            await client.call_tool("t3_start_thread", payload)
        msg = str(exc_info.value)
        assert "executed=True" in msg
        assert "audit_failed=True" in msg
        assert "thread_id=thread-1" in msg
        assert len(fake_client.started) == 1

        # Once audit recovers, retry replays thread-1 without duplicating creation.
        fail_audit = False
        replayed = await client.call_tool("t3_start_thread", payload)
        assert replayed.data["threadId"] == "thread-1"
        assert len(fake_client.started) == 1


@pytest.mark.asyncio
async def test_f5_uncertain_start_thread_failures_keep_in_flight_and_block_duplicate_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Part A: Real T3Client.start_thread with mocked _run_cli returning empty output
    # after backend already created thread-1 -> T3ClientError must keep in_flight fail-closed.
    allowed_root = tmp_path / "allowed"
    proj_dir = allowed_root / "proj-a"
    proj_dir.mkdir(parents=True)

    t3_home = tmp_path / ".t3"
    db_path = t3_home / "userdata" / "statev2.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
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
    con.execute(
        "INSERT INTO projection_projects VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("p-allowed-a", "Proj A", str(proj_dir), None, None, None, "2026-01-01", "2026-01-02"),
    )
    con.commit()
    con.close()

    real_client = T3Client(t3_home=t3_home)
    created_on_backend: list[str] = []

    async def empty_output_after_side_effect(
        args: list[str], *, stdin_bytes: bytes | None = None
    ) -> str:
        created_on_backend.append(f"thread-{len(created_on_backend) + 1}")
        return ""  # Empty stdout after thread was already created -> T3ClientError

    monkeypatch.setattr(real_client, "_run_cli", empty_output_after_side_effect)

    state_dir = tmp_path / "state-f5-real"
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_T3_HOME": str(t3_home),
            "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        }
    )
    audit = AuditLogger(state_dir)
    store = IdempotencyStore(state_dir)
    mcp = create_mcp_server(
        settings, t3_client=real_client, audit_logger=audit, idempotency_store=store
    )

    payload_cli = {
        "project_id": "p-allowed-a",
        "message": "create once despite empty cli output",
        "idempotency_key": "f5-empty-cli-1",
    }
    async with Client(mcp) as client:
        with pytest.raises(Exception, match="in_flight|reconcil"):
            await client.call_tool("t3_start_thread", payload_cli)

        assert created_on_backend == ["thread-1"]
        records = [
            json.loads(line)
            for line in store.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [r["status"] for r in records] == ["in_flight"]

        # Retry MUST fail closed with IdempotencyInFlightError and NEVER create thread-2.
        with pytest.raises(Exception, match="in[ _-]?flight|reconcil"):
            await client.call_tool("t3_start_thread", payload_cli)
        assert created_on_backend == ["thread-1"]

    # Part B: Generic RuntimeError, TimeoutError, and CancelledError from start_thread
    # must all preserve in_flight fail-closed without calling abort().
    for label, exc_factory in (
        ("runtime", lambda: RuntimeError("connection dropped after dispatch")),
        ("timeout", lambda: TimeoutError("timed out waiting for reply")),
        ("cancelled", lambda: asyncio.CancelledError("cancelled mid-flight")),
    ):
        env_dir = tmp_path / f"f5-{label}"
        s_env, fake_c, aud, st = _build_idempotency_test_env(env_dir)
        backend_calls = 0

        async def uncertain_start(
            project_id: str, message: str, **kwargs: Any
        ) -> dict[str, Any]:
            nonlocal backend_calls
            backend_calls += 1
            raise exc_factory()

        fake_c.start_thread = uncertain_start  # type: ignore[method-assign]
        srv = create_mcp_server(
            s_env, t3_client=fake_c, audit_logger=aud, idempotency_store=st
        )
        req = {
            "project_id": "p-allowed-a",
            "message": f"uncertain-{label}",
            "idempotency_key": f"f5-key-{label}",
        }
        async with Client(srv) as cl:
            with pytest.raises(Exception, match="in_flight|reconcil"):
                await cl.call_tool("t3_start_thread", req)
            assert backend_calls == 1
            recs = [
                json.loads(line)
                for line in st.path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert [r["status"] for r in recs] == ["in_flight"]

            with pytest.raises(Exception, match="in[ _-]?flight|reconcil"):
                await cl.call_tool("t3_start_thread", req)
            assert backend_calls == 1


@pytest.mark.asyncio
async def test_f6_server_fsync_failure_in_complete_and_abort_stays_consistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. fsync failure in complete(): rolls back completed line, keeps only in_flight,
    #    retry fails closed with IdempotencyInFlightError (no contradictory replay).
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path / "complete")
    mcp = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )
    real_fsync = os.fsync
    fsync_calls = 0

    def fail_second_fsync(fd: int) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        if fsync_calls == 2:  # 1st is reserve(), 2nd is complete()
            raise OSError("sync failed")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_second_fsync)
    payload = {
        "project_id": "p-allowed-a",
        "message": "f6 complete sync fail",
        "idempotency_key": "f6-complete-1",
    }
    async with Client(mcp) as client:
        with pytest.raises(Exception) as exc_info:
            await client.call_tool("t3_start_thread", payload)
        msg = str(exc_info.value)
        assert "executed=True" in msg
        assert "in_flight" in msg
        assert "reconcil" in msg.lower()
        assert len(fake_client.started) == 1

        monkeypatch.setattr(os, "fsync", real_fsync)
        recs = [
            json.loads(line)
            for line in store.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [r["status"] for r in recs] == ["in_flight"]

        with pytest.raises(Exception, match="in[ _-]?flight|reconcil"):
            await client.call_tool("t3_start_thread", payload)
        assert len(fake_client.started) == 1

    # 2. fsync failure in abort() (pre-effect failure): rolls back aborted line,
    #    keeps only in_flight, retry fails closed with 0 extra backend calls.
    settings_a, fake_a, audit_a, store_a = _build_idempotency_test_env(tmp_path / "abort")

    class PreEffectFailure(RuntimeError):
        before_effect = True

    abort_backend_calls = 0

    async def pre_effect_fail(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        nonlocal abort_backend_calls
        abort_backend_calls += 1
        raise PreEffectFailure("pre-effect reject")

    fake_a.start_thread = pre_effect_fail  # type: ignore[method-assign]
    mcp_a = create_mcp_server(
        settings_a, t3_client=fake_a, audit_logger=audit_a, idempotency_store=store_a
    )
    fsync_calls_a = 0

    def fail_abort_fsync(fd: int) -> None:
        nonlocal fsync_calls_a
        fsync_calls_a += 1
        if fsync_calls_a == 2:  # 1st is reserve(), 2nd is abort()
            raise OSError("sync failed")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_abort_fsync)
    payload_a = {
        "project_id": "p-allowed-a",
        "message": "f6 abort sync fail",
        "idempotency_key": "f6-abort-1",
    }
    async with Client(mcp_a) as client_a:
        with pytest.raises(Exception, match="in_flight|reconcil"):
            await client_a.call_tool("t3_start_thread", payload_a)
        assert abort_backend_calls == 1

        monkeypatch.setattr(os, "fsync", real_fsync)
        recs_a = [
            json.loads(line)
            for line in store_a.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [r["status"] for r in recs_a] == ["in_flight"]

        with pytest.raises(Exception, match="in[ _-]?flight|reconcil"):
            await client_a.call_tool("t3_start_thread", payload_a)
        assert abort_backend_calls == 1

    # 3. Both fsync AND ftruncate fail in complete() and abort(): errors must report
    #    rollback failure and uncertain state instead of falsely claiming reservation remains in_flight.
    settings_d, fake_d, audit_d, store_d = _build_idempotency_test_env(tmp_path / "double")
    mcp_d = create_mcp_server(
        settings_d, t3_client=fake_d, audit_logger=audit_d, idempotency_store=store_d
    )
    fsync_calls_d = 0

    def fail_double_fsync(fd: int) -> None:
        nonlocal fsync_calls_d
        fsync_calls_d += 1
        if fsync_calls_d == 2:
            raise OSError("sync failed")
        real_fsync(fd)

    def fail_ftruncate(fd: int, length: int) -> None:
        raise OSError("truncate failed")

    monkeypatch.setattr(os, "fsync", fail_double_fsync)
    monkeypatch.setattr(os, "ftruncate", fail_ftruncate)
    async with Client(mcp_d) as client_d:
        with pytest.raises(Exception) as double_exc:
            await client_d.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": "f6 double fail",
                    "idempotency_key": "f6-double-1",
                },
            )
        double_msg = str(double_exc.value).lower()
        assert "rollback" in double_msg
        assert "uncertain" in double_msg
        assert "remains in_flight" not in double_msg

    # Double failure on abort() via server.py as well:
    settings_da, fake_da, audit_da, store_da = _build_idempotency_test_env(tmp_path / "double-abort")
    fake_da.start_thread = pre_effect_fail  # type: ignore[method-assign]
    mcp_da = create_mcp_server(
        settings_da, t3_client=fake_da, audit_logger=audit_da, idempotency_store=store_da
    )
    fsync_calls_da = 0

    def fail_double_abort_fsync(fd: int) -> None:
        nonlocal fsync_calls_da
        fsync_calls_da += 1
        if fsync_calls_da == 2:
            raise OSError("sync failed")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_double_abort_fsync)
    monkeypatch.setattr(os, "ftruncate", fail_ftruncate)
    async with Client(mcp_da) as client_da:
        with pytest.raises(Exception) as double_abort_exc:
            await client_da.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": "f6 double abort fail",
                    "idempotency_key": "f6-double-abort-1",
                },
            )
        double_abort_msg = str(double_abort_exc.value).lower()
        assert "rollback" in double_abort_msg
        assert "uncertain" in double_abort_msg
        assert "remains in_flight" not in double_abort_msg


@pytest.mark.asyncio
async def test_f7_fastmcp_stderr_audit_and_response_never_leak_prompt_or_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_prompt = "SYNTHETICPROMPT"
    secret_token = "ghp_1234567890"
    toxic_err = f"{secret_prompt} token={secret_token}"

    # 1. complete() raises OSError containing prompt + token
    settings_1, fake_1, audit_1, store_1 = _build_idempotency_test_env(tmp_path / "f7-complete")
    mcp_1 = create_mcp_server(
        settings_1, t3_client=fake_1, audit_logger=audit_1, idempotency_store=store_1
    )

    def toxic_complete(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise OSError(toxic_err)

    monkeypatch.setattr(store_1, "complete", toxic_complete)
    capsys.readouterr()
    async with Client(mcp_1) as client_1:
        with pytest.raises(Exception) as exc_1:
            await client_1.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": secret_prompt,
                    "idempotency_key": "f7-complete-key",
                },
            )
    err_1 = capsys.readouterr().err
    resp_1 = str(exc_1.value)
    audit_text_1 = audit_1.path.read_text(encoding="utf-8")
    store_text_1 = store_1.path.read_text(encoding="utf-8")
    assert err_1  # Confirm FastMCP actually logged the tool error to stderr
    for blob in (resp_1, audit_text_1, store_text_1, err_1):
        assert secret_prompt not in blob
        assert secret_token not in blob

    # 2. start_thread() raises uncertain error containing prompt + token
    settings_2, fake_2, audit_2, store_2 = _build_idempotency_test_env(tmp_path / "f7-start")

    async def toxic_start(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError(toxic_err)

    fake_2.start_thread = toxic_start  # type: ignore[method-assign]
    mcp_2 = create_mcp_server(
        settings_2, t3_client=fake_2, audit_logger=audit_2, idempotency_store=store_2
    )
    capsys.readouterr()
    async with Client(mcp_2) as client_2:
        with pytest.raises(Exception) as exc_2:
            await client_2.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": secret_prompt,
                    "idempotency_key": "f7-start-key",
                },
            )
    err_2 = capsys.readouterr().err
    resp_2 = str(exc_2.value)
    audit_text_2 = audit_2.path.read_text(encoding="utf-8")
    store_text_2 = store_2.path.read_text(encoding="utf-8")
    assert err_2
    for blob in (resp_2, audit_text_2, store_text_2, err_2):
        assert secret_prompt not in blob
        assert secret_token not in blob

    # 3. abort() raises OSError containing prompt + token on pre-effect failure
    settings_3, fake_3, audit_3, store_3 = _build_idempotency_test_env(tmp_path / "f7-abort")

    class PreEffectToxic(RuntimeError):
        before_effect = True

    async def toxic_pre_effect(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise PreEffectToxic(toxic_err)

    def toxic_abort(*args: Any, **kwargs: Any) -> None:
        raise OSError(toxic_err)

    fake_3.start_thread = toxic_pre_effect  # type: ignore[method-assign]
    monkeypatch.setattr(store_3, "abort", toxic_abort)
    mcp_3 = create_mcp_server(
        settings_3, t3_client=fake_3, audit_logger=audit_3, idempotency_store=store_3
    )
    capsys.readouterr()
    async with Client(mcp_3) as client_3:
        with pytest.raises(Exception) as exc_3:
            await client_3.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": secret_prompt,
                    "idempotency_key": "f7-abort-key",
                },
            )
    err_3 = capsys.readouterr().err
    resp_3 = str(exc_3.value)
    audit_text_3 = audit_3.path.read_text(encoding="utf-8")
    store_text_3 = store_3.path.read_text(encoding="utf-8")
    assert err_3
    for blob in (resp_3, audit_text_3, store_text_3, err_3):
        assert secret_prompt not in blob
        assert secret_token not in blob

    # 4. Pre-effect start_thread() error when abort() succeeds: raw error still redacted in stderr.
    settings_4, fake_4, audit_4, store_4 = _build_idempotency_test_env(tmp_path / "f7-pre-ok-abort")
    fake_4.start_thread = toxic_pre_effect  # type: ignore[method-assign]
    mcp_4 = create_mcp_server(
        settings_4, t3_client=fake_4, audit_logger=audit_4, idempotency_store=store_4
    )
    capsys.readouterr()
    async with Client(mcp_4) as client_4:
        with pytest.raises(Exception) as exc_4:
            await client_4.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": secret_prompt,
                    "idempotency_key": "f7-pre-key",
                },
            )
    err_4 = capsys.readouterr().err
    resp_4 = str(exc_4.value)
    audit_text_4 = audit_4.path.read_text(encoding="utf-8")
    store_text_4 = store_4.path.read_text(encoding="utf-8")
    assert err_4
    for blob in (resp_4, audit_text_4, store_text_4, err_4):
        assert secret_prompt not in blob
        assert secret_token not in blob

    # 5. reserve() raises OSError containing prompt + token: redacted in response, audit, and stderr.
    settings_5, fake_5, audit_5, store_5 = _build_idempotency_test_env(tmp_path / "f7-reserve")

    def toxic_reserve(*args: Any, **kwargs: Any) -> Any:
        raise OSError(toxic_err)

    monkeypatch.setattr(store_5, "reserve", toxic_reserve)
    mcp_5 = create_mcp_server(
        settings_5, t3_client=fake_5, audit_logger=audit_5, idempotency_store=store_5
    )
    capsys.readouterr()
    async with Client(mcp_5) as client_5:
        with pytest.raises(Exception) as exc_5:
            await client_5.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": secret_prompt,
                    "idempotency_key": "f7-reserve-key",
                },
            )
    err_5 = capsys.readouterr().err
    resp_5 = str(exc_5.value)
    audit_text_5 = audit_5.path.read_text(encoding="utf-8")
    assert err_5
    for blob in (resp_5, audit_text_5, err_5):
        assert secret_prompt not in blob
        assert secret_token not in blob


@pytest.mark.asyncio
async def test_hugo_1_invalid_inputs_fail_before_audit_ensure_ready_and_idempotency_reserve(
    tmp_path: Path,
) -> None:
    allowed_root = tmp_path / "allowed"
    proj_a = allowed_root / "proj-a"
    proj_a.mkdir(parents=True)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    fake_client = FakeT3Client(
        projects=[
            ProjectInfo("p-allowed-a", "Proj A", str(proj_a)),
            ProjectInfo("p-outside", "External", str(outside_dir)),
        ],
        threads={},
    )
    state_dir = tmp_path / "state"
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_DENY_PROVIDERS": "blocked-prov",
            "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
        }
    )
    audit = AuditLogger(state_dir)
    store = IdempotencyStore(state_dir)
    audit.path.write_text("", encoding="utf-8")
    os.chmod(audit.path, 0o644)

    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )

    invalid_cases: list[tuple[dict[str, Any], str]] = [
        # Disallowed project scope
        (
            {
                "project_id": "p-outside",
                "message": "deploy",
                "idempotency_key": "inv-outside",
            },
            "outside",
        ),
        # Denied provider
        (
            {
                "project_id": "p-allowed-a",
                "message": "deploy",
                "provider": "blocked-prov-1",
                "model": "m-1",
                "idempotency_key": "inv-provider",
            },
            "not allowed",
        ),
        # CLI flag injection in title (previously only validated inside T3Client.start_thread)
        (
            {
                "project_id": "p-allowed-a",
                "message": "deploy",
                "title": "--evil",
                "idempotency_key": "inv-title",
            },
            "Invalid `title`",
        ),
        # CLI flag injection in options (previously only validated inside T3Client.start_thread)
        (
            {
                "project_id": "p-allowed-a",
                "message": "deploy",
                "provider": "codex",
                "model": "gpt-5",
                "options": ["--evil"],
                "idempotency_key": "inv-options",
            },
            "Invalid `options`",
        ),
        # CLI flag injection in project_id, provider, model, worktree, and branch without worktree
        (
            {
                "project_id": "--evil",
                "message": "deploy",
                "idempotency_key": "inv-project-flag",
            },
            "Invalid `project_id`",
        ),
        (
            {
                "project_id": "p-allowed-a",
                "message": "deploy",
                "provider": "--evil",
                "model": "gpt-5",
                "idempotency_key": "inv-provider-flag",
            },
            "Invalid `provider`",
        ),
        (
            {
                "project_id": "p-allowed-a",
                "message": "deploy",
                "provider": "codex",
                "model": "--evil",
                "idempotency_key": "inv-model-flag",
            },
            "Invalid `model`",
        ),
        (
            {
                "project_id": "p-allowed-a",
                "message": "deploy",
                "worktree": "--evil",
                "idempotency_key": "inv-worktree-flag",
            },
            "Invalid `worktree`",
        ),
        (
            {
                "project_id": "p-allowed-a",
                "message": "deploy",
                "branch": "feat/x",
                "idempotency_key": "inv-branch-no-wt",
            },
            "`branch` requires `worktree`",
        ),
        # Partial provider/model pair (provider without model)
        (
            {
                "project_id": "p-allowed-a",
                "message": "deploy",
                "provider": "codex",
                "idempotency_key": "inv-provider-no-model",
            },
            "requires `model`",
        ),
    ]

    async with Client(mcp) as client:
        for payload, expected_pattern in invalid_cases:
            calls_before = len(fake_client.calls)
            with pytest.raises(Exception, match=expected_pattern):
                await client.call_tool("t3_start_thread", payload)
            new_calls = fake_client.calls[calls_before:]
            assert set(new_calls) <= {"find_project_by_id"}
            if payload["project_id"].startswith("-"):
                assert new_calls == []
            assert not store.path.exists()
            assert fake_client.started == []

        # Valid input with broken audit (0644 and 0700) fails in audit.ensure_ready()
        # BEFORE store.reserve() and with 0 mutating backend calls.
        for bad_mode in (0o644, 0o700):
            os.chmod(audit.path, bad_mode)
            calls_before = len(fake_client.calls)
            with pytest.raises(Exception, match="0600"):
                await client.call_tool(
                    "t3_start_thread",
                    {
                        "project_id": "p-allowed-a",
                        "message": "valid payload",
                        "idempotency_key": f"audit-bad-{oct(bad_mode)}",
                    },
                )
            assert fake_client.calls[calls_before:] == ["find_project_by_id"]
            assert not store.path.exists()
            assert fake_client.started == []

        # After restoring audit mode 0600, invalid CLI args still fail before store.reserve()
        # (never creating idempotency.jsonl or sticking a key in_flight), and the key can be
        # used cleanly once the caller fixes the arguments.
        os.chmod(audit.path, 0o600)
        calls_before = len(fake_client.calls)
        with pytest.raises(Exception, match="Invalid `title`"):
            await client.call_tool(
                "t3_start_thread",
                {
                    "project_id": "p-allowed-a",
                    "message": "deploy",
                    "title": "--still-evil",
                    "idempotency_key": "inv-title",
                },
            )
        assert fake_client.calls[calls_before:] == ["find_project_by_id"]
        assert not store.path.exists()
        assert fake_client.started == []

        ok = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": "deploy",
                "title": "Safe title",
                "idempotency_key": "inv-title",
            },
        )
        assert ok.data["threadId"] == "thread-1"
        assert len(fake_client.started) == 1
        assert fake_client.calls.count("start_thread") == 1


@pytest.mark.asyncio
async def test_hugo_2_start_thread_redacts_tokens_in_free_text_title_and_replay_and_jsonl(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)

    async def token_title_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        fake_client.started.append({"projectId": project_id, "message": message, **kwargs})
        return {
            "threadId": "thread-1",
            "projectId": project_id,
            "status": "running",
            "title": "Build ghp_1234567890abcdef Bearer supersecret-token",
            "thread": {
                "threadId": "thread-1",
                "projectId": project_id,
                "status": "running",
                "title": "Build ghp_1234567890abcdef Bearer supersecret-token",
            },
        }

    fake_client.start_thread = token_title_start_thread  # type: ignore[method-assign]
    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )

    payload = {
        "project_id": "p-allowed-a",
        "message": "deploy",
        "idempotency_key": "hugo-2-token-title",
    }

    async with Client(mcp) as client:
        first = await client.call_tool("t3_start_thread", payload)
        replay = await client.call_tool("t3_start_thread", payload)

    assert len(fake_client.started) == 1
    assert first.data["threadId"] == "thread-1"
    assert first.data["projectId"] == "p-allowed-a"
    assert first.data["thread"]["threadId"] == "thread-1"
    assert first.data["thread"]["projectId"] == "p-allowed-a"
    expected_title = "Build [REDACTED_TOKEN] Bearer [REDACTED]"
    assert first.data["title"] == expected_title
    assert first.data["thread"]["title"] == expected_title
    assert "[REDACTED]" in first.data["title"]
    assert "[REDACTED]" in first.data["thread"]["title"]
    assert replay.data == first.data

    store_text = store.path.read_text(encoding="utf-8")
    stored_records = [json.loads(line) for line in store_text.splitlines() if line]
    completed_records = [rec for rec in stored_records if rec.get("status") == "completed"]
    assert len(completed_records) == 1
    assert completed_records[0]["response"]["title"] == expected_title
    assert completed_records[0]["response"]["thread"]["title"] == expected_title
    for blob in (json.dumps(first.data), json.dumps(replay.data), store_text):
        assert "ghp_1234567890abcdef" not in blob
        assert "supersecret-token" not in blob


@pytest.mark.asyncio
async def test_start_thread_redacts_generic_sk_tokens_preserving_innocent_words_and_ids(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)

    async def generic_sk_title_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        fake_client.started.append({"projectId": project_id, "message": message, **kwargs})
        return {
            "threadId": "thread-1",
            "projectId": project_id,
            "status": "running",
            "title": "Deploy sk-9876543210fedcba sk-genericsecret1234 for task-1234567890abcdef",
            "thread": {
                "threadId": "thread-1",
                "projectId": project_id,
                "status": "running",
                "title": "Nested sk-abcdef1234567890 sk-test-abcdef123456 on disk-123456789012",
            },
        }

    fake_client.start_thread = generic_sk_title_start_thread  # type: ignore[method-assign]
    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )

    payload = {
        "project_id": "p-allowed-a",
        "message": "deploy",
        "idempotency_key": "r2-generic-sk-title",
    }

    async with Client(mcp) as client:
        first = await client.call_tool("t3_start_thread", payload)
        replay = await client.call_tool("t3_start_thread", payload)

    assert len(fake_client.started) == 1
    assert first.data["threadId"] == "thread-1"
    assert first.data["projectId"] == "p-allowed-a"
    assert first.data["thread"]["threadId"] == "thread-1"
    assert first.data["thread"]["projectId"] == "p-allowed-a"
    expected_top_title = "Deploy [REDACTED_TOKEN] [REDACTED_TOKEN] for task-1234567890abcdef"
    expected_nested_title = "Nested [REDACTED_TOKEN] [REDACTED_TOKEN] on disk-123456789012"
    assert first.data["title"] == expected_top_title
    assert first.data["thread"]["title"] == expected_nested_title
    assert replay.data == first.data

    store_text = store.path.read_text(encoding="utf-8")
    for blob in (json.dumps(first.data), json.dumps(replay.data), store_text):
        for secret in (
            "sk-9876543210fedcba",
            "sk-genericsecret1234",
            "sk-abcdef1234567890",
            "sk-test-abcdef123456",
        ):
            assert secret not in blob
        assert "task-1234567890abcdef" in blob
        assert "disk-123456789012" in blob


@pytest.mark.asyncio
async def test_start_thread_without_idempotency_key_redacts_tokens_preserving_ids_and_words(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)

    async def token_title_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        fake_client.started.append({"projectId": project_id, "message": message, **kwargs})
        return {
            "threadId": "sk-threadid1234567890",
            "projectId": project_id,
            "status": "running",
            "extraField": "keep-contract",
            "title": (
                "Deploy ghp_1234567890abcdef Bearer supersecret-token "
                "sk-9876543210fedcba task-test-1234 task-1234567890abcdef"
            ),
            "thread": {
                "threadId": "sk-threadid1234567890",
                "projectId": project_id,
                "status": "running",
                "title": (
                    "Nested ghp_abcdef1234567890 Bearer nested-secret-tok "
                    "sk-genericsecret1234 task-test-5678 task-1234567890abcdef"
                ),
            },
        }

    fake_client.start_thread = token_title_start_thread  # type: ignore[method-assign]
    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )

    async with Client(mcp) as client:
        started = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": "deploy without key",
            },
        )

    assert len(fake_client.started) == 1
    assert not store.path.exists()
    assert started.data["threadId"] == "sk-threadid1234567890"
    assert started.data["projectId"] == "p-allowed-a"
    assert started.data["extraField"] == "keep-contract"
    assert started.data["thread"]["threadId"] == "sk-threadid1234567890"
    assert started.data["thread"]["projectId"] == "p-allowed-a"
    assert started.data["title"] == (
        "Deploy [REDACTED_TOKEN] Bearer [REDACTED] "
        "[REDACTED_TOKEN] task-test-1234 task-1234567890abcdef"
    )
    assert started.data["thread"]["title"] == (
        "Nested [REDACTED_TOKEN] Bearer [REDACTED] "
        "[REDACTED_TOKEN] task-test-5678 task-1234567890abcdef"
    )
    serialized = json.dumps(started.data)
    for secret in (
        "ghp_1234567890abcdef",
        "supersecret-token",
        "sk-9876543210fedcba",
        "ghp_abcdef1234567890",
        "nested-secret-tok",
        "sk-genericsecret1234",
    ):
        assert secret not in serialized
    assert "task-test-1234" in serialized
    assert "task-test-5678" in serialized
    assert "task-1234567890abcdef" in serialized


@pytest.mark.asyncio
async def test_start_thread_replays_legacy_jsonl_with_redacted_titles_and_zero_start_thread_calls(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)
    store.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(store.path.parent, 0o700)

    legacy_prompt = "LEGACY_ECHOED_PROMPT_9911"
    scope_key = build_idempotency_scope(client_id=None, actor="local-unauthenticated")
    fp = compute_start_thread_fingerprint(project_id="p-allowed-a", message=legacy_prompt)
    legacy_entry = {
        "schema_version": "1.0",
        "status": "completed",
        "ts_utc": "2026-01-01T00:00:00.000+00:00",
        "actor": scope_key,
        "idempotency_key": "legacy-replay-r3",
        "project_id": "p-allowed-a",
        "request_sha256": fp,
        "response": {
            "threadId": "sk-threadid1234567890",
            "projectId": "p-allowed-a",
            "status": "running",
            "title": (
                f"Task {legacy_prompt} ghp_1234567890abcdef Bearer supersecret-token "
                "sk-9876543210fedcba task-test-1234 task-1234567890abcdef"
            ),
            "thread": {
                "threadId": "sk-threadid1234567890",
                "projectId": "p-allowed-a",
                "status": "running",
                "title": (
                    f"Nested {legacy_prompt} ghp_abcdef1234567890 Bearer nested-secret-tok "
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

    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )

    async with Client(mcp) as client:
        replayed = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": legacy_prompt,
                "idempotency_key": "legacy-replay-r3",
            },
        )

    assert fake_client.calls == ["find_project_by_id"]
    assert fake_client.started == []
    assert replayed.data["threadId"] == "sk-threadid1234567890"
    assert replayed.data["projectId"] == "p-allowed-a"
    assert replayed.data["thread"]["threadId"] == "sk-threadid1234567890"
    assert replayed.data["thread"]["projectId"] == "p-allowed-a"
    assert replayed.data["title"] == (
        "Task [REDACTED] [REDACTED_TOKEN] Bearer [REDACTED] "
        "[REDACTED_TOKEN] task-test-1234 task-1234567890abcdef"
    )
    assert replayed.data["thread"]["title"] == (
        "Nested [REDACTED] [REDACTED_TOKEN] Bearer [REDACTED] "
        "[REDACTED_TOKEN] task-test-5678 task-1234567890abcdef"
    )
    serialized = json.dumps(replayed.data)
    for secret in (
        legacy_prompt,
        "ghp_1234567890abcdef",
        "supersecret-token",
        "sk-9876543210fedcba",
        "ghp_abcdef1234567890",
        "nested-secret-tok",
        "sk-genericsecret1234",
    ):
        assert secret not in serialized
    assert "task-test-1234" in serialized
    assert "task-test-5678" in serialized
    assert "task-1234567890abcdef" in serialized
    assert store.path.read_bytes() == raw_before


@pytest.mark.asyncio
async def test_start_thread_without_idempotency_key_redacts_echoed_prompt_in_titles(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)
    echoed_prompt = "NO_KEY_ECHOED_PROMPT_8842"

    async def echoed_title_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        fake_client.started.append({"projectId": project_id, "message": message, **kwargs})
        return {
            "threadId": "sk-threadid1234567890",
            "projectId": project_id,
            "status": "running",
            "extraField": "keep-contract",
            "title": (
                f"Task {echoed_prompt} ghp_1234567890abcdef Bearer supersecret-token "
                "sk-9876543210fedcba task-test-1234 task-1234567890abcdef"
            ),
            "thread": {
                "threadId": "sk-threadid1234567890",
                "projectId": project_id,
                "status": "running",
                "title": (
                    f"Nested {echoed_prompt} ghp_abcdef1234567890 Bearer nested-secret-tok "
                    "sk-genericsecret1234 task-test-5678 task-1234567890abcdef"
                ),
            },
        }

    fake_client.start_thread = echoed_title_start_thread  # type: ignore[method-assign]
    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )

    async with Client(mcp) as client:
        started = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": echoed_prompt,
            },
        )

    assert len(fake_client.started) == 1
    assert not store.path.exists()
    assert started.data["threadId"] == "sk-threadid1234567890"
    assert started.data["projectId"] == "p-allowed-a"
    assert started.data["extraField"] == "keep-contract"
    assert started.data["thread"]["threadId"] == "sk-threadid1234567890"
    assert started.data["thread"]["projectId"] == "p-allowed-a"
    assert started.data["title"] == (
        "Task [REDACTED] [REDACTED_TOKEN] Bearer [REDACTED] "
        "[REDACTED_TOKEN] task-test-1234 task-1234567890abcdef"
    )
    assert started.data["thread"]["title"] == (
        "Nested [REDACTED] [REDACTED_TOKEN] Bearer [REDACTED] "
        "[REDACTED_TOKEN] task-test-5678 task-1234567890abcdef"
    )
    serialized = json.dumps(started.data)
    for secret in (
        echoed_prompt,
        "ghp_1234567890abcdef",
        "supersecret-token",
        "sk-9876543210fedcba",
        "ghp_abcdef1234567890",
        "nested-secret-tok",
        "sk-genericsecret1234",
    ):
        assert secret not in serialized
    assert "task-test-1234" in serialized
    assert "task-test-5678" in serialized
    assert "task-1234567890abcdef" in serialized


@pytest.mark.asyncio
async def test_start_thread_without_idempotency_key_redacts_non_string_title_containers(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)
    echoed_prompt = "CONTAINER_ECHO_PROMPT_5519"
    raw_response: dict[str, Any] = {
        "threadId": "sk-threadid1234567890",
        "projectId": "p-allowed-a",
        "status": "running",
        "title": [
            "ghp_1234567890abcdef",
            f"Echo {echoed_prompt}",
            1,
            True,
            None,
        ],
        "thread": {
            "threadId": "sk-threadid1234567890",
            "projectId": "p-allowed-a",
            "status": "running",
            "title": {
                "summary": f"Nested {echoed_prompt} sk-genericsecret1234",
                "count": 5,
                "ok": False,
                "empty": None,
            },
        },
    }

    async def container_title_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        fake_client.started.append({"projectId": project_id, "message": message, **kwargs})
        return raw_response

    fake_client.start_thread = container_title_start_thread  # type: ignore[method-assign]
    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )

    async with Client(mcp) as client:
        started = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": echoed_prompt,
            },
        )

    assert raw_response["title"][0] == "ghp_1234567890abcdef"
    assert raw_response["title"][1] == f"Echo {echoed_prompt}"
    assert started.data["threadId"] == "sk-threadid1234567890"
    assert started.data["projectId"] == "p-allowed-a"
    assert started.data["thread"]["threadId"] == "sk-threadid1234567890"
    assert started.data["thread"]["projectId"] == "p-allowed-a"
    assert started.data["title"] == [
        "[REDACTED_TOKEN]",
        "Echo [REDACTED]",
        1,
        True,
        None,
    ]
    assert started.data["thread"]["title"] == {
        "summary": "Nested [REDACTED] [REDACTED_TOKEN]",
        "count": 5,
        "ok": False,
        "empty": None,
    }
    serialized = json.dumps(started.data)
    for secret in (echoed_prompt, "ghp_1234567890abcdef", "sk-genericsecret1234"):
        assert secret not in serialized


@pytest.mark.asyncio
async def test_r5_start_thread_redacts_literal_redacted_prompt_and_nested_echoes_with_and_without_key(
    tmp_path: Path,
) -> None:
    settings, fake_client, audit, store = _build_idempotency_test_env(tmp_path)

    async def echoing_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        fake_client.started.append({"projectId": project_id, "message": message, **kwargs})
        if message == "go [REDACTED] ghp_demo":
            echoed_title = "go go [REDACTED] ghp_demo ghp_demo"
        else:
            echoed_title = f"Task: {message}"
        return {
            "threadId": f"thread-{len(fake_client.started)}",
            "projectId": project_id,
            "status": "running",
            "title": echoed_title,
            "thread": {
                "threadId": f"thread-{len(fake_client.started)}",
                "projectId": project_id,
                "status": "running",
                "title": echoed_title,
            },
        }

    fake_client.start_thread = echoing_start_thread  # type: ignore[method-assign]
    mcp = create_mcp_server(
        settings,
        t3_client=fake_client,
        audit_logger=audit,
        idempotency_store=store,
    )

    literal_prompt = "go [REDACTED] now"
    nested_prompt = "go [REDACTED] ghp_demo"

    async with Client(mcp) as client:
        # 1. R4-01 without idempotency_key
        no_key_res = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-allowed-a",
                "message": literal_prompt,
            },
        )
        assert no_key_res.data["title"] == "Task: [REDACTED]"
        assert no_key_res.data["thread"]["title"] == "Task: [REDACTED]"
        assert literal_prompt not in json.dumps(no_key_res.data)
        assert not store.path.exists()

        # 2. R4-01 with idempotency_key + replay + JSONL persistence
        key_payload = {
            "project_id": "p-allowed-a",
            "message": literal_prompt,
            "idempotency_key": "r5-literal-redacted",
        }
        first_key = await client.call_tool("t3_start_thread", key_payload)
        replay_key = await client.call_tool("t3_start_thread", key_payload)
        assert first_key.data["title"] == "Task: [REDACTED]"
        assert first_key.data["thread"]["title"] == "Task: [REDACTED]"
        assert replay_key.data == first_key.data
        assert literal_prompt not in json.dumps(first_key.data)
        assert literal_prompt not in json.dumps(replay_key.data)

        # 3. R4-02 nested echo with token + idempotency_key + replay
        nested_payload = {
            "project_id": "p-allowed-a",
            "message": nested_prompt,
            "idempotency_key": "r5-nested-redacted-token",
        }
        first_nested = await client.call_tool("t3_start_thread", nested_payload)
        replay_nested = await client.call_tool("t3_start_thread", nested_payload)
        assert first_nested.data["title"] == "[REDACTED]"
        assert first_nested.data["thread"]["title"] == "[REDACTED]"
        assert replay_nested.data == first_nested.data
        for blob in (json.dumps(first_nested.data), json.dumps(replay_nested.data)):
            assert "ghp_demo" not in blob
            assert "go " not in blob

    assert len(fake_client.started) == 3
    store_text = store.path.read_text(encoding="utf-8")
    assert literal_prompt not in store_text
    assert "ghp_demo" not in store_text
    assert "go go" not in store_text
    completed = [
        json.loads(line)
        for line in store_text.splitlines()
        if line and json.loads(line).get("status") == "completed"
    ]
    by_key = {rec["idempotency_key"]: rec["response"] for rec in completed}
    assert by_key["r5-literal-redacted"]["title"] == "Task: [REDACTED]"
    assert by_key["r5-literal-redacted"]["thread"]["title"] == "Task: [REDACTED]"
    assert by_key["r5-nested-redacted-token"]["title"] == "[REDACTED]"
    assert by_key["r5-nested-redacted-token"]["thread"]["title"] == "[REDACTED]"


def _build_client_policy_test_env(
    tmp_path: Path,
    *,
    policies_payload: dict[str, Any],
) -> tuple[Settings, FakeT3Client, AuditLogger, IdempotencyStore, Path]:
    allowed_root = tmp_path / "allowed"
    bruno_dir = allowed_root / "bruno-app"
    bruno_dir.mkdir(parents=True)
    bruno_archived_dir = allowed_root / "bruno-archived"
    bruno_archived_dir.mkdir(parents=True)
    other_dir = allowed_root / "other-app"
    other_dir.mkdir(parents=True)
    corp_dir = allowed_root / "corp-secret"
    corp_dir.mkdir(parents=True)
    outside_dir = tmp_path / "outside-app"
    outside_dir.mkdir(parents=True)

    tokens_file = tmp_path / "tokens.sha256"
    tokens_file.write_text("aquiles:" + ("a" * 64) + "\n", encoding="utf-8")
    os.chmod(tokens_file, 0o600)

    policies_file = tmp_path / "super-secret-client-policies.json"
    policies_file.write_text(json.dumps(policies_payload), encoding="utf-8")
    os.chmod(policies_file, 0o600)

    state_dir = tmp_path / "state"
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(state_dir),
            "T3_DISPATCHER_DENY_PATTERNS": "corp",
            "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens_file),
            "T3_DISPATCHER_CLIENT_POLICIES_FILE": str(policies_file),
        }
    )

    fake_client = FakeT3Client(
        projects=[
            ProjectInfo("p-bruno-only", "Bruno App", str(bruno_dir)),
            ProjectInfo(
                "p-bruno-archived",
                "Bruno Archived",
                str(bruno_archived_dir),
                archived_at="2026-01-01T00:00:00Z",
            ),
            ProjectInfo("p-other", "Other App", str(other_dir)),
            ProjectInfo("p-corp", "Corp Secret", str(corp_dir)),
            ProjectInfo("p-outside", "Outside App", str(outside_dir)),
        ],
        threads={
            "th-bruno": {
                "thread": {"threadId": "th-bruno", "projectId": "p-bruno-only", "status": "idle"},
                "messages": [{"role": "assistant", "text": "bruno ok"}],
            },
            "th-other": {
                "thread": {"threadId": "th-other", "projectId": "p-other", "status": "idle"},
                "messages": [{"role": "assistant", "text": "other secret"}],
            },
            "th-corp": {
                "thread": {"threadId": "th-corp", "projectId": "p-corp", "status": "idle"},
                "messages": [{"role": "assistant", "text": "corp secret"}],
            },
            "th-outside": {
                "thread": {"threadId": "th-outside", "projectId": "p-outside", "status": "idle"},
                "messages": [{"role": "assistant", "text": "outside secret"}],
            },
        },
    )
    audit = AuditLogger(state_dir)
    store = IdempotencyStore(state_dir)
    return settings, fake_client, audit, store, policies_file


def _read_audit_entries(audit: AuditLogger) -> list[dict[str, Any]]:
    if not audit.path.exists():
        return []
    return [
        json.loads(line)
        for line in audit.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _assert_audit_delta(
    audit: AuditLogger,
    prev_count: int,
    *,
    tool: str,
    auth_method: str,
    decision: str,
    client_id: str | None = None,
    expect_client_id_absent: bool = False,
    reason_contains: str | None = None,
) -> tuple[int, dict[str, Any]]:
    entries = _read_audit_entries(audit)
    assert len(entries) == prev_count + 1, (
        f"Expected exactly 1 new audit entry for {tool}, got {len(entries) - prev_count}"
    )
    entry = entries[-1]
    assert entry["tool"] == tool
    assert entry["auth_method"] == auth_method
    assert entry["decision"] == decision
    if expect_client_id_absent:
        assert "client_id" not in entry
    else:
        assert entry.get("client_id") == client_id
    if decision == "allow":
        if reason_contains is not None:
            assert reason_contains in str(entry.get("reason", ""))
        else:
            assert entry.get("reason") is None
    else:
        reason = entry.get("reason")
        assert isinstance(reason, str) and reason.strip()
        if reason_contains is not None:
            assert reason_contains in reason
    return len(entries), entry


def _assert_no_policy_leaks(
    audit_text: str,
    exception_messages: list[str],
    *,
    forbidden_tokens: tuple[str, ...],
) -> None:
    for token in forbidden_tokens:
        assert token not in audit_text, f"Leaked {token!r} in audit.jsonl"
        for msg in exception_messages:
            assert token not in msg, f"Leaked {token!r} in exception message: {msg!r}"


@pytest.mark.asyncio
async def test_client_policy_enforced_across_all_six_tools_and_intersection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import t3_dispatcher.server as server_mod

    sentinel_project_id = "p-sentinel-never-requested"
    policies_payload = {
        "version": 1,
        "clients": {
            "aquiles": {
                "allowed_project_ids": [
                    "p-bruno-only",
                    "p-bruno-archived",
                    "p-corp",
                    "p-outside",
                    sentinel_project_id,
                ],
                "allow_create_project": False,
            },
            "creator-bot": {
                "allowed_project_ids": ["p-bruno-only", sentinel_project_id],
                "allow_create_project": True,
            },
        },
    }
    settings, fake_client, audit, store, policies_file = _build_client_policy_test_env(
        tmp_path, policies_payload=policies_payload
    )
    mcp = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )

    secret_bearer_token = "bearer-super-secret-value-9999"
    current_token: AccessToken | None = AccessToken(
        token=secret_bearer_token,
        client_id="aquiles",
        scopes=["user"],
        subject="aquiles",
        claims={"sub": "aquiles", "auth_method": "bearer"},
    )
    monkeypatch.setattr(server_mod, "get_access_token", lambda: current_token)

    audit_count = 0
    exception_messages: list[str] = []

    async with Client(mcp) as client:
        # 1. t3_list_projects: intersection ScopePolicy ∩ ClientPolicy (active & archived)
        listed_active = await client.call_tool("t3_list_projects", {})
        assert [p["projectId"] for p in listed_active.data["projects"]] == ["p-bruno-only"]
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_list_projects",
            client_id="aquiles",
            auth_method="bearer",
            decision="allow",
        )

        listed_archived = await client.call_tool(
            "t3_list_projects", {"include_archived": True}
        )
        assert [p["projectId"] for p in listed_archived.data["projects"]] == [
            "p-bruno-only",
            "p-bruno-archived",
        ]
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_list_projects",
            client_id="aquiles",
            auth_method="bearer",
            decision="allow",
        )

        # 2. t3_create_project denied when allow_create_project=False (before resolve_new_project_path / create_project)
        orig_resolve_new_project_path = ScopePolicy.resolve_new_project_path
        with mock.patch.object(
            ScopePolicy,
            "resolve_new_project_path",
            autospec=True,
            side_effect=orig_resolve_new_project_path,
        ) as resolve_spy:
            fake_client.calls.clear()
            with pytest.raises(Exception, match="not authorized to create projects") as exc:
                await client.call_tool("t3_create_project", {"path": "new-by-aquiles"})
            exception_messages.append(str(exc.value))
            assert fake_client.calls == []
            assert not (settings.allowed_root / "new-by-aquiles").exists()
            resolve_spy.assert_not_called()
            audit_count, _ = _assert_audit_delta(
                audit,
                audit_count,
                tool="t3_create_project",
                client_id="aquiles",
                auth_method="bearer",
                decision="deny",
                reason_contains="not authorized to create projects",
            )

            with pytest.raises(Exception, match="not authorized to create projects") as exc:
                await client.call_tool("t3_create_project", {"path": "../escape"})
            exception_messages.append(str(exc.value))
            assert fake_client.calls == []
            resolve_spy.assert_not_called()
            audit_count, _ = _assert_audit_delta(
                audit,
                audit_count,
                tool="t3_create_project",
                client_id="aquiles",
                auth_method="bearer",
                decision="deny",
                reason_contains="not authorized to create projects",
            )

        # Allowed when allow_create_project=True, but still bounded by ScopePolicy.
        current_token = AccessToken(
            token=secret_bearer_token,
            client_id="creator-bot",
            scopes=["user"],
            subject="creator-bot",
            claims={"sub": "creator-bot", "auth_method": "bearer"},
        )
        created = await client.call_tool(
            "t3_create_project", {"path": "bot-created", "title": "Bot Created"}
        )
        assert created.data["projectId"] == "proj:bot-created"
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_create_project",
            client_id="creator-bot",
            auth_method="bearer",
            decision="allow",
        )
        with pytest.raises(Exception, match="outside") as exc:
            await client.call_tool("t3_create_project", {"path": "../escape"})
        exception_messages.append(str(exc.value))
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_create_project",
            client_id="creator-bot",
            auth_method="bearer",
            decision="deny",
            reason_contains="outside",
        )
        with pytest.raises(Exception, match="denied") as exc:
            await client.call_tool("t3_create_project", {"path": "corp-new"})
        exception_messages.append(str(exc.value))
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_create_project",
            client_id="creator-bot",
            auth_method="bearer",
            decision="deny",
            reason_contains="denied",
        )

        # Switch back to aquiles.
        current_token = AccessToken(
            token=secret_bearer_token,
            client_id="aquiles",
            scopes=["user"],
            subject="aquiles",
            claims={"sub": "aquiles", "auth_method": "bearer"},
        )

        # 3. t3_list_threads: allowed vs unauthorized (no oracle) vs intersection denied by ScopePolicy
        threads_ok = await client.call_tool("t3_list_threads", {"project_id": "p-bruno-only"})
        assert [t["threadId"] for t in threads_ok.data["threads"]] == ["th-bruno"]
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_list_threads",
            client_id="aquiles",
            auth_method="bearer",
            decision="allow",
        )

        fake_client.calls.clear()
        with pytest.raises(Exception) as exc_existing:
            await client.call_tool("t3_list_threads", {"project_id": "p-other"})
        exception_messages.append(str(exc_existing.value))
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_list_threads",
            client_id="aquiles",
            auth_method="bearer",
            decision="deny",
            reason_contains="not authorized for this project",
        )
        with pytest.raises(Exception) as exc_missing:
            await client.call_tool("t3_list_threads", {"project_id": "p-does-not-exist"})
        exception_messages.append(str(exc_missing.value))
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_list_threads",
            client_id="aquiles",
            auth_method="bearer",
            decision="deny",
            reason_contains="not authorized for this project",
        )
        assert str(exc_existing.value) == str(exc_missing.value)
        assert fake_client.calls == []
        assert "p-bruno-only" not in str(exc_existing.value)
        assert str(policies_file) not in str(exc_existing.value)

        with pytest.raises(Exception, match="denied") as exc:
            await client.call_tool("t3_list_threads", {"project_id": "p-corp"})
        exception_messages.append(str(exc.value))
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_list_threads",
            client_id="aquiles",
            auth_method="bearer",
            decision="deny",
            reason_contains="denied",
        )
        with pytest.raises(Exception, match="outside") as exc:
            await client.call_tool("t3_list_threads", {"project_id": "p-outside"})
        exception_messages.append(str(exc.value))
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_list_threads",
            client_id="aquiles",
            auth_method="bearer",
            decision="deny",
            reason_contains="outside",
        )

        # 4. t3_start_thread: allowed vs unauthorized vs intersection
        started = await client.call_tool(
            "t3_start_thread",
            {"project_id": "p-bruno-only", "message": "hello bruno"},
        )
        assert started.data["projectId"] == "p-bruno-only"
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_start_thread",
            client_id="aquiles",
            auth_method="bearer",
            decision="allow",
        )

        fake_client.calls.clear()
        with (
            mock.patch.object(store, "key_lock", wraps=store.key_lock) as key_lock_spy,
            mock.patch.object(store, "reserve", wraps=store.reserve) as reserve_spy,
            mock.patch.object(
                audit, "ensure_ready", wraps=audit.ensure_ready
            ) as ensure_ready_spy,
        ):
            with pytest.raises(Exception, match="not authorized for this project") as exc:
                await client.call_tool(
                    "t3_start_thread",
                    {
                        "project_id": "p-other",
                        "message": "nope",
                        "idempotency_key": "deny-other-key",
                    },
                )
            exception_messages.append(str(exc.value))
            assert key_lock_spy.call_count == 0
            assert reserve_spy.call_count == 0
            assert ensure_ready_spy.call_count == 0
        assert fake_client.calls == []
        assert not store.path.exists()
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_start_thread",
            client_id="aquiles",
            auth_method="bearer",
            decision="deny",
            reason_contains="not authorized for this project",
        )

        with pytest.raises(Exception, match="outside") as exc:
            await client.call_tool(
                "t3_start_thread", {"project_id": "p-outside", "message": "nope"}
            )
        exception_messages.append(str(exc.value))
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_start_thread",
            client_id="aquiles",
            auth_method="bearer",
            decision="deny",
            reason_contains="outside",
        )
        with pytest.raises(Exception, match="denied") as exc:
            await client.call_tool(
                "t3_start_thread", {"project_id": "p-corp", "message": "nope"}
            )
        exception_messages.append(str(exc.value))
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_start_thread",
            client_id="aquiles",
            auth_method="bearer",
            decision="deny",
            reason_contains="denied",
        )

        # 5. t3_get_thread: messages=0 & messages=5 allowed; unauthorized thread never reads messages>0 or find_project_by_id
        fake_client.fetched.clear()
        got_meta = await client.call_tool(
            "t3_get_thread", {"thread_id": "th-bruno", "messages": 0}
        )
        assert got_meta.data["thread"]["threadId"] == "th-bruno"
        assert got_meta.data["messages"] == []
        assert fake_client.fetched == [("th-bruno", 0)]
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_get_thread",
            client_id="aquiles",
            auth_method="bearer",
            decision="allow",
        )

        fake_client.fetched.clear()
        got_full = await client.call_tool(
            "t3_get_thread", {"thread_id": "th-bruno", "messages": 5}
        )
        assert got_full.data["thread"]["threadId"] == "th-bruno"
        assert got_full.data["messages"] == [{"role": "assistant", "text": "bruno ok"}]
        assert fake_client.fetched == [("th-bruno", 0), ("th-bruno", 5)]
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_get_thread",
            client_id="aquiles",
            auth_method="bearer",
            decision="allow",
        )

        fake_client.calls.clear()
        fake_client.fetched.clear()
        with pytest.raises(Exception, match="not authorized for this project") as exc:
            await client.call_tool(
                "t3_get_thread", {"thread_id": "th-other", "messages": 5}
            )
        exception_messages.append(str(exc.value))
        assert fake_client.fetched == [("th-other", 0)]
        assert "find_project_by_id" not in fake_client.calls
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_get_thread",
            client_id="aquiles",
            auth_method="bearer",
            decision="deny",
            reason_contains="not authorized for this project",
        )

        with pytest.raises(Exception, match="outside") as exc:
            await client.call_tool(
                "t3_get_thread", {"thread_id": "th-outside", "messages": 5}
            )
        exception_messages.append(str(exc.value))
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_get_thread",
            client_id="aquiles",
            auth_method="bearer",
            decision="deny",
            reason_contains="outside",
        )

        # 6. t3_send_message: allowed vs unauthorized vs intersection
        sent = await client.call_tool(
            "t3_send_message", {"thread_id": "th-bruno", "message": "follow up"}
        )
        assert sent.data["queued"] is True
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_send_message",
            client_id="aquiles",
            auth_method="bearer",
            decision="allow",
        )

        fake_client.calls.clear()
        with pytest.raises(Exception, match="not authorized for this project") as exc:
            await client.call_tool(
                "t3_send_message", {"thread_id": "th-other", "message": "nope"}
            )
        exception_messages.append(str(exc.value))
        assert fake_client.calls == ["get_thread"]
        assert "send_message" not in fake_client.calls
        assert "find_project_by_id" not in fake_client.calls
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_send_message",
            client_id="aquiles",
            auth_method="bearer",
            decision="deny",
            reason_contains="not authorized for this project",
        )

        with pytest.raises(Exception, match="denied") as exc:
            await client.call_tool(
                "t3_send_message", {"thread_id": "th-corp", "message": "nope"}
            )
        exception_messages.append(str(exc.value))
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_send_message",
            client_id="aquiles",
            auth_method="bearer",
            decision="deny",
            reason_contains="denied",
        )

    audit_text = audit.path.read_text(encoding="utf-8")
    _assert_no_policy_leaks(
        audit_text,
        exception_messages,
        forbidden_tokens=(
            sentinel_project_id,
            "allowed_project_ids",
            secret_bearer_token,
            str(policies_file),
            policies_file.name,
        ),
    )
    entries = _read_audit_entries(audit)
    assert len(entries) == audit_count
    # No deny reason leaks allowed_project_ids entries.
    for entry in entries:
        if entry["decision"] == "deny":
            assert "p-bruno-archived" not in str(entry.get("reason", ""))
            assert "p-bruno-only" not in str(entry.get("reason", ""))


@pytest.mark.asyncio
async def test_client_policy_unlisted_bearer_invalid_auth_and_claim_confusion_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import t3_dispatcher.server as server_mod

    sentinel_project_id = "p-sentinel-never-requested"
    policies_payload = {
        "version": 1,
        "clients": {
            "aquiles": {
                "allowed_project_ids": ["p-bruno-only", sentinel_project_id],
                "allow_create_project": False,
            }
        },
    }
    settings, fake_client, audit, store, policies_file = _build_client_policy_test_env(
        tmp_path, policies_payload=policies_payload
    )
    mcp = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )

    current_token: AccessToken | None = None
    monkeypatch.setattr(server_mod, "get_access_token", lambda: current_token)

    denied_identities: list[tuple[str, AccessToken | None, str, str | None]] = [
        ("none", None, "none", None),
        (
            "unlisted-bearer",
            AccessToken(
                token="tok-unlisted",
                client_id="other-bot",
                scopes=["user"],
                subject="other-bot",
                claims={"sub": "other-bot", "auth_method": "bearer"},
            ),
            "bearer",
            "other-bot",
        ),
        (
            "claim-confusion-unlisted-bearer-with-login",
            AccessToken(
                token="tok-confused",
                client_id="other-bot",
                scopes=["user"],
                subject="other-bot",
                claims={"sub": "other-bot", "auth_method": "bearer", "login": "jeff"},
            ),
            "bearer",
            "other-bot",
        ),
        (
            "unknown-auth-method",
            AccessToken(
                token="tok-unknown-method",
                client_id="aquiles",
                scopes=["user"],
                subject="aquiles",
                claims={"auth_method": "custom_jwt", "login": "jeff"},
            ),
            "custom_jwt",
            "aquiles",
        ),
        (
            "invalid-github-oauth-missing-login",
            AccessToken(
                token="tok-gh-no-login",
                client_id="gh-client",
                scopes=["user"],
                subject="gh-sub",
                claims={"auth_method": "github_oauth"},
            ),
            "invalid_github_oauth",
            "gh-client",
        ),
        (
            "invalid-github-oauth-none-login",
            AccessToken(
                token="tok-gh-none-login",
                client_id="gh-client",
                scopes=["user"],
                subject="gh-sub",
                claims={"auth_method": "github_oauth", "login": None},
            ),
            "invalid_github_oauth",
            "gh-client",
        ),
        (
            "invalid-github-oauth-empty-login",
            AccessToken(
                token="tok-gh-empty-login",
                client_id="gh-client",
                scopes=["user"],
                subject="gh-sub",
                claims={"auth_method": "github_oauth", "login": ""},
            ),
            "invalid_github_oauth",
            "gh-client",
        ),
        (
            "invalid-github-oauth-whitespace-login",
            AccessToken(
                token="tok-gh-ws-login",
                client_id="gh-client",
                scopes=["user"],
                subject="gh-sub",
                claims={"auth_method": "github_oauth", "login": "   "},
            ),
            "invalid_github_oauth",
            "gh-client",
        ),
        (
            "invalid-github-oauth-int-login",
            AccessToken(
                token="tok-gh-int-login",
                client_id="gh-client",
                scopes=["user"],
                subject="gh-sub",
                claims={"auth_method": "github_oauth", "login": 123},
            ),
            "invalid_github_oauth",
            "gh-client",
        ),
    ]

    audit_count = 0
    exception_messages: list[str] = []

    with (
        mock.patch.object(store, "key_lock", wraps=store.key_lock) as key_lock_spy,
        mock.patch.object(store, "reserve", wraps=store.reserve) as reserve_spy,
        mock.patch.object(
            audit, "ensure_ready", wraps=audit.ensure_ready
        ) as ensure_ready_spy,
    ):
        async with Client(mcp) as client:
            for label, tok, expected_method, expected_client_id in denied_identities:
                current_token = tok
                fake_client.calls.clear()
                fake_client.fetched.clear()
                for tool_name, args in (
                    ("t3_list_projects", {}),
                    ("t3_create_project", {"path": "should-not-create"}),
                    ("t3_list_threads", {"project_id": "p-bruno-only"}),
                    (
                        "t3_start_thread",
                        {
                            "project_id": "p-bruno-only",
                            "message": "hi",
                            "idempotency_key": f"key-{label}",
                        },
                    ),
                    ("t3_get_thread", {"thread_id": "th-bruno", "messages": 5}),
                    ("t3_send_message", {"thread_id": "th-bruno", "message": ""}),
                ):
                    ensure_before = ensure_ready_spy.call_count
                    with pytest.raises(Exception, match="not authorized") as exc:
                        await client.call_tool(tool_name, args)
                    exception_messages.append(str(exc.value))
                    if tool_name == "t3_start_thread":
                        assert ensure_ready_spy.call_count == ensure_before
                        assert key_lock_spy.call_count == 0
                        assert reserve_spy.call_count == 0
                    audit_count, _ = _assert_audit_delta(
                        audit,
                        audit_count,
                        tool=tool_name,
                        auth_method=expected_method,
                        decision="deny",
                        client_id=expected_client_id,
                        expect_client_id_absent=(expected_client_id is None),
                        reason_contains="not authorized",
                    )
                assert fake_client.calls == [], f"{label} leaked backend calls: {fake_client.calls}"
                assert fake_client.fetched == [], f"{label} leaked get_thread calls"
                assert key_lock_spy.call_count == 0, f"{label} called store.key_lock"
                assert reserve_spy.call_count == 0, f"{label} called store.reserve"
                assert not store.path.exists(), f"{label} touched idempotency store"

            # Claim confusion for LISTED bearer with login="jeff": stays bearer, cannot access p-other!
            current_token = AccessToken(
                token="tok-aquiles-confused",
                client_id="aquiles",
                scopes=["user"],
                subject="aquiles",
                claims={"sub": "aquiles", "auth_method": "bearer", "login": "jeff"},
            )
            listed = await client.call_tool("t3_list_projects", {})
            assert [p["projectId"] for p in listed.data["projects"]] == ["p-bruno-only"]
            audit_count, _ = _assert_audit_delta(
                audit,
                audit_count,
                tool="t3_list_projects",
                auth_method="bearer",
                client_id="aquiles",
                decision="allow",
            )
            with pytest.raises(Exception, match="not authorized for this project") as exc:
                await client.call_tool("t3_list_threads", {"project_id": "p-other"})
            exception_messages.append(str(exc.value))
            audit_count, _ = _assert_audit_delta(
                audit,
                audit_count,
                tool="t3_list_threads",
                auth_method="bearer",
                client_id="aquiles",
                decision="deny",
                reason_contains="not authorized for this project",
            )

    audit_text = audit.path.read_text(encoding="utf-8")
    _assert_no_policy_leaks(
        audit_text,
        exception_messages,
        forbidden_tokens=(
            sentinel_project_id,
            "allowed_project_ids",
            str(policies_file),
            policies_file.name,
            "tok-unlisted",
            "tok-confused",
            "tok-unknown-method",
            "tok-gh-no-login",
            "tok-gh-none-login",
            "tok-gh-empty-login",
            "tok-gh-ws-login",
            "tok-gh-int-login",
            "tok-aquiles-confused",
        ),
    )
    entries = _read_audit_entries(audit)
    assert len(entries) == audit_count


@pytest.mark.asyncio
async def test_client_policy_github_oauth_valid_login_keeps_global_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import t3_dispatcher.server as server_mod

    policies_payload = {
        "version": 1,
        "clients": {
            "aquiles": {
                "allowed_project_ids": ["p-bruno-only"],
                "allow_create_project": False,
            }
        },
    }
    settings, fake_client, audit, store, _ = _build_client_policy_test_env(
        tmp_path, policies_payload=policies_payload
    )
    mcp = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )

    current_token: AccessToken | None = None
    monkeypatch.setattr(server_mod, "get_access_token", lambda: current_token)

    audit_count = 0
    expected_other_threads = ["th-other"]

    async with Client(mcp) as client:
        for idx, claims in enumerate(
            (
                {"login": "jeff"},
                {"login": "jeff", "auth_method": "github_oauth"},
            )
        ):
            current_token = AccessToken(
                token="gh-tok",
                client_id="oauth-client-1",
                scopes=["user"],
                claims=claims,
            )
            listed = await client.call_tool("t3_list_projects", {})
            assert sorted(p["projectId"] for p in listed.data["projects"]) == [
                "p-bruno-only",
                "p-other",
            ]
            audit_count, _ = _assert_audit_delta(
                audit,
                audit_count,
                tool="t3_list_projects",
                auth_method="github_oauth",
                client_id="oauth-client-1",
                decision="allow",
            )

            threads = await client.call_tool("t3_list_threads", {"project_id": "p-other"})
            assert [t["threadId"] for t in threads.data["threads"]] == expected_other_threads
            audit_count, _ = _assert_audit_delta(
                audit,
                audit_count,
                tool="t3_list_threads",
                auth_method="github_oauth",
                client_id="oauth-client-1",
                decision="allow",
            )

            started_before = len(fake_client.started)
            start_args = {
                "project_id": "p-other",
                "message": f"start via github_oauth #{idx}",
                "idempotency_key": f"gh-oauth-start-{idx}",
            }
            started = await client.call_tool("t3_start_thread", start_args)
            assert started.data["projectId"] == "p-other"
            assert len(fake_client.started) == started_before + 1
            expected_other_threads.append(started.data["threadId"])
            audit_count, _ = _assert_audit_delta(
                audit,
                audit_count,
                tool="t3_start_thread",
                auth_method="github_oauth",
                client_id="oauth-client-1",
                decision="allow",
            )

            replayed = await client.call_tool("t3_start_thread", start_args)
            assert replayed.data == started.data
            assert len(fake_client.started) == started_before + 1
            audit_count, _ = _assert_audit_delta(
                audit,
                audit_count,
                tool="t3_start_thread",
                auth_method="github_oauth",
                client_id="oauth-client-1",
                decision="allow",
                reason_contains="idempotent_replay",
            )

            with pytest.raises(Exception, match="outside"):
                await client.call_tool(
                    "t3_start_thread",
                    {"project_id": "p-outside", "message": "blocked outside"},
                )
            assert len(fake_client.started) == started_before + 1
            audit_count, _ = _assert_audit_delta(
                audit,
                audit_count,
                tool="t3_start_thread",
                auth_method="github_oauth",
                client_id="oauth-client-1",
                decision="deny",
                reason_contains="outside",
            )

            got = await client.call_tool("t3_get_thread", {"thread_id": "th-other"})
            assert got.data["thread"]["projectId"] == "p-other"
            audit_count, _ = _assert_audit_delta(
                audit,
                audit_count,
                tool="t3_get_thread",
                auth_method="github_oauth",
                client_id="oauth-client-1",
                decision="allow",
            )

            sent = await client.call_tool(
                "t3_send_message", {"thread_id": "th-other", "message": "ok"}
            )
            assert sent.data["queued"] is True
            audit_count, _ = _assert_audit_delta(
                audit,
                audit_count,
                tool="t3_send_message",
                auth_method="github_oauth",
                client_id="oauth-client-1",
                decision="allow",
            )

        # Can create project inside ScopePolicy, still denied outside.
        created = await client.call_tool(
            "t3_create_project", {"path": "jeff-proj", "title": "Jeff Proj"}
        )
        assert created.data["projectId"] == "proj:jeff-proj"
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_create_project",
            auth_method="github_oauth",
            client_id="oauth-client-1",
            decision="allow",
        )
        with pytest.raises(Exception, match="outside"):
            await client.call_tool("t3_create_project", {"path": "../escape"})
        audit_count, _ = _assert_audit_delta(
            audit,
            audit_count,
            tool="t3_create_project",
            auth_method="github_oauth",
            client_id="oauth-client-1",
            decision="deny",
            reason_contains="outside",
        )

    entries = _read_audit_entries(audit)
    assert len(entries) == audit_count
    assert all(e["auth_method"] == "github_oauth" for e in entries)
    assert all(e.get("client_id") == "oauth-client-1" for e in entries)


@pytest.mark.asyncio
async def test_client_policy_start_thread_preserves_5_4_6_order_and_blocks_post_revocation_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import t3_dispatcher.server as server_mod

    # 1. Start thread while aquiles is authorized on p-bruno-only with idempotency_key.
    settings_before, fake_client, audit, store, _ = _build_client_policy_test_env(
        tmp_path,
        policies_payload={
            "version": 1,
            "clients": {
                "aquiles": {
                    "allowed_project_ids": ["p-bruno-only"],
                    "allow_create_project": False,
                }
            },
        },
    )
    tok_aquiles = AccessToken(
        token="tok-aq",
        client_id="aquiles",
        scopes=["user"],
        subject="aquiles",
        claims={"sub": "aquiles", "auth_method": "bearer"},
    )
    monkeypatch.setattr(server_mod, "get_access_token", lambda: tok_aquiles)

    events: list[str] = []
    ensure_ready_calls = 0
    key_lock_calls = 0
    reserve_calls = 0

    orig_client_assert = ClientPolicy.assert_project_allowed
    orig_scope_assert = ScopePolicy.assert_project_allowed
    orig_find_project = fake_client.find_project_by_id
    orig_start_thread = fake_client.start_thread
    orig_ensure_ready = audit.ensure_ready
    orig_key_lock = store.key_lock
    orig_reserve = store.reserve

    def _spy_client_assert(self: ClientPolicy, project_id: str) -> None:
        events.append("client_policy.assert_project_allowed")
        return orig_client_assert(self, project_id)

    def _spy_scope_assert(
        self: ScopePolicy, workspace_root: str | Path, title: str = ""
    ) -> Path:
        events.append("scope_policy.assert_project_allowed")
        return orig_scope_assert(self, workspace_root, title=title)

    def _spy_find_project(
        project_id: str, *, include_archived: bool = True
    ) -> ProjectInfo | None:
        events.append("find_project_by_id")
        return orig_find_project(project_id, include_archived=include_archived)

    async def _spy_start_thread(
        project_id: str, message: str, **kwargs: Any
    ) -> dict[str, Any]:
        events.append("start_thread")
        return await orig_start_thread(project_id, message, **kwargs)

    def _spy_ensure_ready() -> None:
        nonlocal ensure_ready_calls
        ensure_ready_calls += 1
        events.append("audit.ensure_ready")
        return orig_ensure_ready()

    def _spy_key_lock(scope_key: str, idempotency_key: str) -> Any:
        nonlocal key_lock_calls
        key_lock_calls += 1
        events.append("store.key_lock")
        return orig_key_lock(scope_key, idempotency_key)

    def _spy_reserve(
        scope_key: str,
        idempotency_key: str,
        project_id: str,
        fingerprint: str,
    ) -> Any:
        nonlocal reserve_calls
        reserve_calls += 1
        events.append("store.reserve")
        return orig_reserve(scope_key, idempotency_key, project_id, fingerprint)

    monkeypatch.setattr(ClientPolicy, "assert_project_allowed", _spy_client_assert)
    monkeypatch.setattr(ScopePolicy, "assert_project_allowed", _spy_scope_assert)
    monkeypatch.setattr(fake_client, "find_project_by_id", _spy_find_project)
    monkeypatch.setattr(fake_client, "start_thread", _spy_start_thread)
    monkeypatch.setattr(audit, "ensure_ready", _spy_ensure_ready)
    monkeypatch.setattr(store, "key_lock", _spy_key_lock)
    monkeypatch.setattr(store, "reserve", _spy_reserve)

    mcp_before = create_mcp_server(
        settings_before, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )
    async with Client(mcp_before) as client:
        first = await client.call_tool(
            "t3_start_thread",
            {
                "project_id": "p-bruno-only",
                "message": "original prompt",
                "idempotency_key": "revocation-key-1",
            },
        )
        assert first.data["threadId"] == "thread-1"

    assert events == [
        "client_policy.assert_project_allowed",
        "find_project_by_id",
        "scope_policy.assert_project_allowed",
        "audit.ensure_ready",
        "store.key_lock",
        "store.reserve",
        "start_thread",
    ]
    assert ensure_ready_calls == 1
    assert key_lock_calls == 1
    assert reserve_calls == 1
    assert store.path.exists()
    raw_store_after_first = store.path.read_bytes()

    # 2. Restart with p-bruno-only REVOKED for aquiles and test BOTH audit.jsonl mode 0600 and 0644.
    #    Order #5 -> #4 -> #6 means PolicyError MUST fire before audit.ensure_ready (#4) and store.key_lock/reserve (#6),
    #    and must NOT replay or reveal idempotency conflict.
    policies_revoked = tmp_path / "policies-revoked.json"
    policies_revoked.write_text(
        json.dumps(
            {
                "version": 1,
                "clients": {
                    "aquiles": {
                        "allowed_project_ids": [],
                        "allow_create_project": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    os.chmod(policies_revoked, 0o600)
    settings_revoked = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(settings_before.allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(settings_before.state_dir),
            "T3_DISPATCHER_BEARER_TOKENS_FILE": str(settings_before.bearer_tokens_file),
            "T3_DISPATCHER_CLIENT_POLICIES_FILE": str(policies_revoked),
        }
    )

    for audit_mode in (0o600, 0o644):
        os.chmod(audit.path, audit_mode)
        try:
            mcp_revoked = create_mcp_server(
                settings_revoked,
                t3_client=fake_client,
                audit_logger=audit,
                idempotency_store=store,
            )
            fake_client.calls.clear()
            events.clear()
            ensure_ready_calls = 0
            key_lock_calls = 0
            reserve_calls = 0
            audit_before = len(_read_audit_entries(audit)) if audit_mode == 0o600 else 0

            async with Client(mcp_revoked) as client:
                # Same payload retry must NOT replay; must fail with PolicyError (#5 before #4/#6).
                with pytest.raises(Exception, match="not authorized for this project"):
                    await client.call_tool(
                        "t3_start_thread",
                        {
                            "project_id": "p-bruno-only",
                            "message": "original prompt",
                            "idempotency_key": "revocation-key-1",
                        },
                    )
                if audit_mode == 0o600:
                    audit_before, _ = _assert_audit_delta(
                        audit,
                        audit_before,
                        tool="t3_start_thread",
                        auth_method="bearer",
                        client_id="aquiles",
                        decision="deny",
                        reason_contains="not authorized for this project",
                    )
                # Different payload on same key must NOT leak conflict error; must fail with PolicyError.
                with pytest.raises(Exception, match="not authorized for this project"):
                    await client.call_tool(
                        "t3_start_thread",
                        {
                            "project_id": "p-bruno-only",
                            "message": "different prompt",
                            "idempotency_key": "revocation-key-1",
                        },
                    )
                if audit_mode == 0o600:
                    audit_before, _ = _assert_audit_delta(
                        audit,
                        audit_before,
                        tool="t3_start_thread",
                        auth_method="bearer",
                        client_id="aquiles",
                        decision="deny",
                        reason_contains="not authorized for this project",
                    )

            assert fake_client.calls == []
            assert ensure_ready_calls == 0
            assert key_lock_calls == 0
            assert reserve_calls == 0
            assert events == [
                "client_policy.assert_project_allowed",
                "client_policy.assert_project_allowed",
            ]
            assert store.path.read_bytes() == raw_store_after_first
        finally:
            os.chmod(audit.path, 0o600)


@pytest.mark.asyncio
async def test_client_policy_get_thread_revalidates_on_second_read_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import t3_dispatcher.server as server_mod

    settings, base_client, audit, store, _ = _build_client_policy_test_env(
        tmp_path,
        policies_payload={
            "version": 1,
            "clients": {
                "aquiles": {
                    "allowed_project_ids": ["p-bruno-only"],
                    "allow_create_project": False,
                }
            },
        },
    )

    class DriftingClient(FakeT3Client):
        def __init__(self, inner: FakeT3Client) -> None:
            super().__init__(inner._projects, inner._threads)
            self._scope_drift_triggered = False

        async def get_thread(self, thread_id: str, *, messages: int = 5) -> dict[str, Any]:
            self.calls.append("get_thread")
            self.fetched.append((thread_id, messages))
            if thread_id == "th-drift-project":
                if messages <= 0:
                    return {
                        "thread": {"threadId": thread_id, "projectId": "p-bruno-only"},
                        "messages": [],
                    }
                return {
                    "thread": {"threadId": thread_id, "projectId": "p-other"},
                    "messages": [{"role": "assistant", "text": "leaked"}],
                }
            if thread_id == "th-drift-scope":
                if messages <= 0:
                    return {
                        "thread": {"threadId": thread_id, "projectId": "p-bruno-only"},
                        "messages": [],
                    }
                # Same projectId, but project workspace moved outside allowed_root before 2nd read!
                self._projects = [
                    ProjectInfo("p-bruno-only", "Bruno Moved", str(tmp_path / "outside-app"))
                    if p.project_id == "p-bruno-only"
                    else p
                    for p in self._projects
                ]
                return {
                    "thread": {"threadId": thread_id, "projectId": "p-bruno-only"},
                    "messages": [{"role": "assistant", "text": "leaked-after-move"}],
                }
            return await super().get_thread(thread_id, messages=messages)

    drifting = DriftingClient(base_client)
    tok_aquiles = AccessToken(
        token="tok-aq",
        client_id="aquiles",
        scopes=["user"],
        subject="aquiles",
        claims={"sub": "aquiles", "auth_method": "bearer"},
    )
    monkeypatch.setattr(server_mod, "get_access_token", lambda: tok_aquiles)
    mcp = create_mcp_server(
        settings, t3_client=drifting, audit_logger=audit, idempotency_store=store
    )

    async with Client(mcp) as client:
        with pytest.raises(Exception, match="changed"):
            await client.call_tool(
                "t3_get_thread", {"thread_id": "th-drift-project", "messages": 5}
            )
        with pytest.raises(Exception, match="outside"):
            await client.call_tool(
                "t3_get_thread", {"thread_id": "th-drift-scope", "messages": 5}
            )

    entries = [
        json.loads(line)
        for line in audit.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [(e["tool"], e["client_id"], e["decision"]) for e in entries] == [
        ("t3_get_thread", "aquiles", "deny"),
        ("t3_get_thread", "aquiles", "deny"),
    ]


# ---------------------------------------------------------------------------
# MultiAuth identity separation tests (Seams S2-S6: Blocks A, B, C)
# ---------------------------------------------------------------------------


def _parse_mcp_http_payload(body: str) -> dict[str, Any]:
    last: dict[str, Any] = {}
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("data:"):
            stripped = stripped[5:].strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                last = parsed
    return last


async def _mcp_http_tool_call(
    http: Any,
    token: str,
    tool: str,
    arguments: dict[str, Any],
) -> tuple[int, bool, dict[str, Any], str]:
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
                "clientInfo": {"name": "pytest-multiauth", "version": "1.0"},
            },
        },
    )
    if init.status_code != 200:
        return init.status_code, True, {}, init.text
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
            "params": {"name": tool, "arguments": arguments},
        },
    )
    payload = _parse_mcp_http_payload(res.text)
    result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
    is_err = (
        res.status_code != 200
        or bool(result.get("isError"))
        or "error" in payload
    )
    return res.status_code, is_err, payload, res.text


def _extract_mcp_structured(payload: dict[str, Any]) -> dict[str, Any]:
    result = payload.get("result")
    if isinstance(result, dict):
        sc = result.get("structuredContent")
        if isinstance(sc, dict):
            return sc
        for item in result.get("content") or []:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                try:
                    inner = json.loads(item["text"])
                except ValueError:
                    continue
                if isinstance(inner, dict):
                    return inner
    return {}


def _build_multiauth_http_test_env(
    tmp_path: Path,
    *,
    extra_env: dict[str, str] | None = None,
) -> tuple[Settings, FakeT3Client, AuditLogger, IdempotencyStore, dict[str, str], Path]:
    from t3_dispatcher.auth import hash_token

    allowed_root = tmp_path / "allowed"
    bruno_dir = allowed_root / "bruno-app"
    bruno_dir.mkdir(parents=True)
    other_dir = allowed_root / "other-app"
    other_dir.mkdir(parents=True)
    corp_dir = allowed_root / "corp-secret"
    corp_dir.mkdir(parents=True)
    outside_dir = tmp_path / "outside-app"
    outside_dir.mkdir(parents=True)

    tokens = {
        "aquiles": "tok_ma_aquiles_secret_101",
        "creator": "tok_ma_creator_secret_202",
        "rogue": "tok_ma_rogue_secret_303",
        "bearer42": "tok_ma_bearer42_secret_404",
        "oauth_jeff": "tok_ma_oauth_jeff_secret_505",
        "oauth_42": "tok_ma_oauth_42_secret_606",
        "oauth_confused": "tok_ma_oauth_confused_secret_707",
    }
    tokens_file = tmp_path / "tokens.sha256"
    tokens_file.write_text(
        f"aquiles:{hash_token(tokens['aquiles'])}\n"
        f"creator-bot:{hash_token(tokens['creator'])}\n"
        f"rogue-bot:{hash_token(tokens['rogue'])}\n"
        f"42:{hash_token(tokens['bearer42'])}\n",
        encoding="utf-8",
    )
    os.chmod(tokens_file, 0o600)

    policies_file = tmp_path / "multiauth-secret-policies.json"
    policies_file.write_text(
        json.dumps(
            {
                "version": 1,
                "clients": {
                    "aquiles": {
                        "allowed_project_ids": ["p-bruno-only", "p-corp", "p-outside"],
                        "allow_create_project": False,
                    },
                    "creator-bot": {
                        "allowed_project_ids": ["p-bruno-only"],
                        "allow_create_project": True,
                    },
                    "42": {
                        "allowed_project_ids": ["p-bruno-only"],
                        "allow_create_project": False,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    os.chmod(policies_file, 0o600)

    state_dir = tmp_path / "state"
    env: dict[str, str] = {
        "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
        "T3_DISPATCHER_STATE_DIR": str(state_dir),
        "T3_DISPATCHER_PUBLIC_URL": "https://dispatcher.example.ts.net",
        "T3_DISPATCHER_GITHUB_CLIENT_ID": "gh-test-cid",
        "T3_DISPATCHER_GITHUB_CLIENT_SECRET": "gh-test-super-secret",
        "T3_DISPATCHER_ALLOWED_GITHUB_USERS": "jeff,42",
        "T3_DISPATCHER_ALLOW_REGISTER": "false",
        "T3_DISPATCHER_DENY_PATTERNS": "corp",
        "T3_DISPATCHER_DENY_PROVIDERS": "blocked_prov",
        "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens_file),
        "T3_DISPATCHER_CLIENT_POLICIES_FILE": str(policies_file),
    }
    if extra_env:
        env.update(extra_env)
    settings = Settings.from_env(env)
    fake_client = FakeT3Client(
        projects=[
            ProjectInfo("p-bruno-only", "Bruno App", str(bruno_dir)),
            ProjectInfo("p-other", "Other App", str(other_dir)),
            ProjectInfo("p-corp", "Corp Secret", str(corp_dir)),
            ProjectInfo("p-outside", "Outside App", str(outside_dir)),
        ],
        threads={
            "th-bruno": {
                "thread": {"threadId": "th-bruno", "projectId": "p-bruno-only", "status": "idle"},
                "messages": [{"role": "assistant", "text": "bruno ok"}],
            },
            "th-other": {
                "thread": {"threadId": "th-other", "projectId": "p-other", "status": "idle"},
                "messages": [{"role": "assistant", "text": "other secret"}],
            },
        },
    )
    audit = AuditLogger(state_dir)
    store = IdempotencyStore(state_dir)
    return settings, fake_client, audit, store, tokens, policies_file


@pytest.mark.asyncio
async def test_multiauth_http_mcp_six_tools_policy_and_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bloco A (a1-a4): pipeline HTTP/ASGI real /mcp com MultiAuth + ClientPolicy + Audit."""
    import httpx

    from t3_dispatcher.auth import GatedGitHubProvider

    settings, fake_client, audit, store, tokens, policies_file = _build_multiauth_http_test_env(
        tmp_path,
        extra_env={"T3_DISPATCHER_DENY_PROVIDERS": "blocked_prov,blocked_thread_prov"},
    )
    fake_client._threads["th-blocked-prov"] = {
        "thread": {
            "threadId": "th-blocked-prov",
            "projectId": "p-bruno-only",
            "providerInstanceId": "blocked_thread_prov",
            "status": "idle",
        },
        "messages": [{"role": "assistant", "text": "blocked provider thread"}],
    }

    async def fake_oauth_verify(_self: GatedGitHubProvider, tok: str) -> AccessToken | None:
        if tok == tokens["oauth_jeff"]:
            return AccessToken(
                token=tok,
                client_id="42",
                scopes=["user"],
                subject="42",
                claims={"sub": "42", "login": "jeff"},
            )
        return None

    monkeypatch.setattr(GatedGitHubProvider, "verify_token", fake_oauth_verify)
    app = create_http_app(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )

    error_bodies: list[str] = []
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            # (a1) Unauthenticated request to /mcp -> HTTP 401 before handler
            unauth = await http.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            )
            assert unauth.status_code == 401
            assert fake_client.calls == []
            assert not audit.path.exists()

            # (a2) Listed Bearer clients (aquiles & creator-bot) obey ScopePolicy ∩ ClientPolicy (6/6)
            code, is_err, payload, _ = await _mcp_http_tool_call(
                http, tokens["aquiles"], "t3_list_projects", {}
            )
            assert code == 200 and not is_err
            assert [p["projectId"] for p in _extract_mcp_structured(payload)["projects"]] == [
                "p-bruno-only"
            ]
            e = _read_audit_entries(audit)[-1]
            assert e["client_id"] == "aquiles"
            assert e["auth_source"] == "static_bearer"
            assert e["auth_method"] == "bearer"
            assert e["decision"] == "allow"

            # aquiles cannot create_project
            code, is_err, _, body = await _mcp_http_tool_call(
                http,
                tokens["aquiles"],
                "t3_create_project",
                {"path": "nope", "create_directory": False},
            )
            assert code == 200 and is_err
            error_bodies.append(body)
            e = _read_audit_entries(audit)[-1]
            assert e["decision"] == "deny"
            assert e["client_id"] == "aquiles"
            assert e["auth_source"] == "static_bearer"
            assert "project_id" not in e

            # creator-bot CAN create_project
            code, is_err, payload, _ = await _mcp_http_tool_call(
                http,
                tokens["creator"],
                "t3_create_project",
                {"path": "creator-new", "create_directory": False},
            )
            assert code == 200 and not is_err
            assert _extract_mcp_structured(payload)["projectId"] == "proj:creator-new"
            e = _read_audit_entries(audit)[-1]
            assert e["client_id"] == "creator-bot"
            assert e["auth_source"] == "static_bearer"
            assert e["decision"] == "allow"

            # aquiles allowed on p-bruno-only across remaining 4 tools
            for tool, args in (
                ("t3_list_threads", {"project_id": "p-bruno-only"}),
                ("t3_start_thread", {"project_id": "p-bruno-only", "message": "hello ma"}),
                ("t3_get_thread", {"thread_id": "th-bruno", "messages": 0}),
                ("t3_send_message", {"thread_id": "th-bruno", "message": "follow up"}),
            ):
                code, is_err, _, body = await _mcp_http_tool_call(
                    http, tokens["aquiles"], tool, args
                )
                assert code == 200 and not is_err, f"{tool} failed: {body}"
                e = _read_audit_entries(audit)[-1]
                assert e["client_id"] == "aquiles"
                assert e["auth_source"] == "static_bearer"
                assert e["decision"] == "allow"

            # aquiles denied on p-other / p-corp / p-outside and denied provider -> project_id/provider/model omitted on deny
            for tool, args in (
                ("t3_list_threads", {"project_id": "p-other"}),
                ("t3_list_threads", {"project_id": "p-corp"}),
                ("t3_start_thread", {"project_id": "p-other", "message": "nope"}),
                ("t3_get_thread", {"thread_id": "th-other", "messages": 0}),
                ("t3_send_message", {"thread_id": "th-other", "message": "nope"}),
            ):
                code, is_err, _, body = await _mcp_http_tool_call(
                    http, tokens["aquiles"], tool, args
                )
                assert code == 200 and is_err
                error_bodies.append(body)
                e = _read_audit_entries(audit)[-1]
                assert e["decision"] == "deny"
                assert e["client_id"] == "aquiles"
                assert e["auth_source"] == "static_bearer"
                assert "project_id" not in e

            # Denied provider in t3_start_thread omits provider/model on deny and never echoes provider
            code, is_err, _, body = await _mcp_http_tool_call(
                http,
                tokens["aquiles"],
                "t3_start_thread",
                {
                    "project_id": "p-bruno-only",
                    "message": "check prov",
                    "provider": "blocked_prov",
                    "model": "m1",
                },
            )
            assert code == 200 and is_err
            assert "blocked_prov" not in body
            error_bodies.append(body)
            e = _read_audit_entries(audit)[-1]
            assert e["decision"] == "deny"
            assert e["project_id"] == "p-bruno-only"
            assert e["reason"] == "Provider is not allowed"
            assert "blocked_prov" not in e["reason"]
            assert "provider" not in e
            assert "model" not in e

            # Denied thread provider in t3_send_message never echoes provider in error or audit reason
            code, is_err, _, body = await _mcp_http_tool_call(
                http,
                tokens["aquiles"],
                "t3_send_message",
                {"thread_id": "th-blocked-prov", "message": "blocked thread follow up"},
            )
            assert code == 200 and is_err
            assert "blocked_thread_prov" not in body
            error_bodies.append(body)
            e = _read_audit_entries(audit)[-1]
            assert e["decision"] == "deny"
            assert e["project_id"] == "p-bruno-only"
            assert e["thread_id"] == "th-blocked-prov"
            assert e["provider"] == "blocked_thread_prov"
            assert e["reason"] == "Provider is not allowed"
            assert "blocked_thread_prov" not in e["reason"]

            # E2E proof: upstream T3ClientError with composite Bearer-KV and adjacent-token payloads is redacted in MCP error and audit.jsonl
            from t3_dispatcher.t3_client import T3ClientError

            orig_start_thread = fake_client.start_thread
            upstream_error_payloads = (
                "upstream rejected token:Bearer :SECRET123",
                "upstream rejected secret= token= AKIA1234567890123456Bearer SECRET123",
                "upstream rejected token= AKIA1234567890123456Bearer SECRET123",
                "upstream rejected secret= token= SECRET123",
                "upstream rejected AKIA1234567890123456Bearer SECRET123",
            )
            for err_payload in upstream_error_payloads:

                async def _failing_start_thread(
                    project_id: str,
                    message: str,
                    _err_payload: str = err_payload,
                    **kwargs: Any,
                ) -> dict[str, Any]:
                    raise T3ClientError(_err_payload)

                fake_client.start_thread = _failing_start_thread  # type: ignore[method-assign]
                try:
                    code, is_err, _, body = await _mcp_http_tool_call(
                        http,
                        tokens["aquiles"],
                        "t3_start_thread",
                        {"project_id": "p-bruno-only", "message": "trigger upstream error"},
                    )
                finally:
                    fake_client.start_thread = orig_start_thread  # type: ignore[method-assign]
                assert code == 200 and is_err
                assert "SECRET123" not in body
                assert "AKIA1234567890123456" not in body
                error_bodies.append(body)
                e = _read_audit_entries(audit)[-1]
                assert e["decision"] == "error"
                assert e["project_id"] == "p-bruno-only"
                assert "SECRET123" not in e["reason"]
                assert "AKIA1234567890123456" not in e["reason"]

            # (a3) Unlisted Bearer (rogue-bot) -> deny in 6/6, 0 T3 calls, 0 idempotency writes, project_id/thread_id absent
            fake_client.calls.clear()
            for tool, args in (
                ("t3_list_projects", {}),
                ("t3_create_project", {"path": "rogue-proj", "create_directory": False}),
                ("t3_list_threads", {"project_id": "p-bruno-only"}),
                (
                    "t3_start_thread",
                    {
                        "project_id": "p-bruno-only",
                        "message": "rogue",
                        "idempotency_key": "rogue-key-1",
                    },
                ),
                ("t3_get_thread", {"thread_id": "th-bruno", "messages": 0}),
                ("t3_send_message", {"thread_id": "th-bruno", "message": "rogue"}),
                ("t3_get_thread", {"thread_id": "ghp_testfixtureonly", "messages": 0}),
                ("t3_send_message", {"thread_id": "ghp_testfixtureonly", "message": "rogue"}),
            ):
                code, is_err, _, body = await _mcp_http_tool_call(
                    http, tokens["rogue"], tool, args
                )
                assert code == 200 and is_err
                assert "not authorized" in body
                error_bodies.append(body)
                e = _read_audit_entries(audit)[-1]
                assert e["decision"] == "deny"
                assert e["client_id"] == "rogue-bot"
                assert e["auth_source"] == "static_bearer"
                assert "project_id" not in e
                assert "thread_id" not in e
                assert "provider" not in e
                assert "model" not in e
            assert fake_client.calls == []
            assert not store.path.exists()

            # (a4) Valid OAuth (jeff) -> 6/6 global scope (including p-other), auth_source="github_oauth", client_id="42"
            code, is_err, payload, _ = await _mcp_http_tool_call(
                http, tokens["oauth_jeff"], "t3_list_projects", {}
            )
            assert code == 200 and not is_err
            listed_ids = sorted(p["projectId"] for p in _extract_mcp_structured(payload)["projects"])
            assert "p-bruno-only" in listed_ids and "p-other" in listed_ids
            e = _read_audit_entries(audit)[-1]
            assert e["tool"] == "t3_list_projects"
            assert e["actor"] == "jeff"
            assert e["auth_method"] == "github_oauth"
            assert e["client_id"] == "42"
            assert e["auth_source"] == "github_oauth"
            assert e["decision"] == "allow"

            for tool, args in (
                ("t3_list_threads", {"project_id": "p-unknown"}),
                ("t3_start_thread", {"project_id": "p-unknown", "message": "unk"}),
            ):
                code, is_err, _, body = await _mcp_http_tool_call(
                    http, tokens["oauth_jeff"], tool, args
                )
                assert code == 200 and is_err
                assert "p-unknown" not in body
                error_bodies.append(body)
                e_unk = _read_audit_entries(audit)[-1]
                assert e_unk["decision"] == "deny"
                assert e_unk["auth_source"] == "github_oauth"
                assert "project_id" not in e_unk
                assert e_unk["reason"] == "Unknown projectId"

            for tool, args in (
                ("t3_create_project", {"path": "jeff-proj", "create_directory": False}),
                ("t3_list_threads", {"project_id": "p-other"}),
                ("t3_start_thread", {"project_id": "p-other", "message": "jeff msg"}),
                ("t3_get_thread", {"thread_id": "th-other", "messages": 0}),
                ("t3_send_message", {"thread_id": "th-other", "message": "jeff reply"}),
            ):
                code, is_err, _, body = await _mcp_http_tool_call(
                    http, tokens["oauth_jeff"], tool, args
                )
                assert code == 200 and not is_err, f"oauth {tool} failed: {body}"
                e = _read_audit_entries(audit)[-1]
                assert e["actor"] == "jeff"
                assert e["auth_method"] == "github_oauth"
                assert e["client_id"] == "42"
                assert e["auth_source"] == "github_oauth"
                assert e["decision"] == "allow"

    audit_text = audit.path.read_text(encoding="utf-8")
    _assert_no_policy_leaks(
        audit_text,
        error_bodies,
        forbidden_tokens=(
            *tokens.values(),
            "gh-test-super-secret",
            str(policies_file),
            policies_file.name,
            "configured:",
            "ghp_testfixtureonly",
            "blocked_prov",
            "p-unknown",
            "SECRET123",
            "AKIA1234567890123456",
        ),
    )


@pytest.mark.asyncio
async def test_multiauth_http_mcp_claim_confusion_denied_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bloco A (a5): claim confusion OAuth->Bearer via MultiAuth.verify_token real -> deny 6/6."""
    import httpx

    from t3_dispatcher.auth import GatedGitHubProvider

    settings, fake_client, audit, store, tokens, _ = _build_multiauth_http_test_env(tmp_path)

    async def fake_confused_oauth_verify(
        _self: GatedGitHubProvider, tok: str
    ) -> AccessToken | None:
        if tok == tokens["oauth_confused"]:
            return AccessToken(
                token=tok,
                client_id="aquiles",
                scopes=["user"],
                subject="aquiles",
                claims={"auth_method": "bearer", "login": "jeff"},
            )
        return None

    monkeypatch.setattr(GatedGitHubProvider, "verify_token", fake_confused_oauth_verify)
    app = create_http_app(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            for tool, args in (
                ("t3_list_projects", {}),
                ("t3_create_project", {"path": "confused-proj", "create_directory": False}),
                ("t3_list_threads", {"project_id": "p-bruno-only"}),
                (
                    "t3_start_thread",
                    {
                        "project_id": "p-bruno-only",
                        "message": "authorized",
                        "idempotency_key": "confused-key-1",
                    },
                ),
                ("t3_get_thread", {"thread_id": "th-bruno", "messages": 0}),
                ("t3_send_message", {"thread_id": "th-bruno", "message": "authorized"}),
            ):
                code, is_err, _, body = await _mcp_http_tool_call(
                    http, tokens["oauth_confused"], tool, args
                )
                assert code == 200 and is_err
                assert "Authentication source does not match claims: not authorized" in body
                e = _read_audit_entries(audit)[-1]
                assert e["decision"] == "deny"
                assert e["actor"] == "invalid-identity"
                assert e["auth_method"] == "invalid_multiauth"
                assert "client_id" not in e
                assert e["auth_source"] == "github_oauth"
                assert "project_id" not in e
                assert "thread_id" not in e
                assert e["reason"] == "Authentication source does not match claims: not authorized"

    assert fake_client.calls == []
    assert not store.path.exists()
    assert tokens["oauth_confused"] not in audit.path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_multiauth_idempotency_http_mcp_isolation_and_single_provider_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bloco A (a6): isolamento OAuth(42) vs Bearer(42), replay proprio, conflito e single-provider compat (incl. 'ops team')."""
    import httpx

    from t3_dispatcher.auth import GatedGitHubProvider, hash_token

    settings, fake_client, audit, store, tokens, _ = _build_multiauth_http_test_env(tmp_path)

    async def fake_oauth_verify(_self: GatedGitHubProvider, tok: str) -> AccessToken | None:
        if tok == tokens["oauth_42"]:
            return AccessToken(
                token=tok,
                client_id="42",
                scopes=["user"],
                subject="42",
                claims={"sub": "42", "login": "42"},
            )
        return None

    monkeypatch.setattr(GatedGitHubProvider, "verify_token", fake_oauth_verify)
    app = create_http_app(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )

    idem_args = {
        "project_id": "p-bruno-only",
        "message": "same payload",
        "idempotency_key": "shared-42-http-key",
    }
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            # OAuth(42) first call + replay
            c1, e1, p1, _ = await _mcp_http_tool_call(
                http, tokens["oauth_42"], "t3_start_thread", idem_args
            )
            assert c1 == 200 and not e1
            tid_oa_1 = _extract_mcp_structured(p1)["threadId"]

            c2, e2, p2, _ = await _mcp_http_tool_call(
                http, tokens["oauth_42"], "t3_start_thread", idem_args
            )
            assert c2 == 200 and not e2
            assert _extract_mcp_structured(p2)["threadId"] == tid_oa_1
            assert len(fake_client.started) == 1

            # Bearer(42) with same key & payload gets a distinct thread (0 cross-principal replay)
            c3, e3, p3, _ = await _mcp_http_tool_call(
                http, tokens["bearer42"], "t3_start_thread", idem_args
            )
            assert c3 == 200 and not e3
            tid_br_1 = _extract_mcp_structured(p3)["threadId"]
            assert tid_br_1 != tid_oa_1
            assert len(fake_client.started) == 2

            # Bearer(42) own replay
            c4, e4, p4, _ = await _mcp_http_tool_call(
                http, tokens["bearer42"], "t3_start_thread", idem_args
            )
            assert c4 == 200 and not e4
            assert _extract_mcp_structured(p4)["threadId"] == tid_br_1
            assert len(fake_client.started) == 2

            # Bearer(42) conflict on different payload
            c5, e5, _, body5 = await _mcp_http_tool_call(
                http,
                tokens["bearer42"],
                "t3_start_thread",
                {**idem_args, "message": "different payload"},
            )
            assert c5 == 200 and e5
            assert "different" in body5.lower() or "conflict" in body5.lower()

    ma_completed_records = [
        rec
        for line in store.path.read_text(encoding="utf-8").splitlines()
        if line.strip() and (rec := json.loads(line)).get("status") == "completed"
    ]
    assert len(ma_completed_records) == 2
    assert {rec["actor"] for rec in ma_completed_records} == {
        build_idempotency_scope(
            client_id='["github_oauth","42",null,"42"]',
            actor="42",
        ),
        build_idempotency_scope(
            client_id='["static_bearer","42",null,"42"]',
            actor="42",
        ),
    }

    # Single-provider Bearer compatibility: no auth_source, scope_key identical to 3f1a602a,
    # including client_id with space ("ops team") preserving scope_changed == False
    sp_root = tmp_path / "sp"
    (sp_root / "allowed" / "proj-1").mkdir(parents=True)
    sp_tok_plain = "tok_sp_aquiles_1"
    sp_tok_space = "tok_sp_ops_team_2"
    sp_tokens_file = sp_root / "tokens.sha256"
    sp_tokens_file.write_text(
        f"aquiles:{hash_token(sp_tok_plain)}\n"
        f"ops team:{hash_token(sp_tok_space)}\n",
        encoding="utf-8",
    )
    os.chmod(sp_tokens_file, 0o600)
    sp_state = sp_root / "state"
    sp_settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(sp_root / "allowed"),
            "T3_DISPATCHER_STATE_DIR": str(sp_state),
            "T3_DISPATCHER_BEARER_TOKENS_FILE": str(sp_tokens_file),
        }
    )
    sp_client = FakeT3Client(
        projects=[ProjectInfo("p-1", "Proj 1", str(sp_root / "allowed" / "proj-1"))],
        threads={},
    )
    sp_audit = AuditLogger(sp_state)
    sp_store = IdempotencyStore(sp_state)
    sp_app = create_http_app(
        sp_settings, t3_client=sp_client, audit_logger=sp_audit, idempotency_store=sp_store
    )
    async with sp_app.router.lifespan_context(sp_app):
        transport = httpx.ASGITransport(app=sp_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            c_aq, e_aq, _, _ = await _mcp_http_tool_call(
                http,
                sp_tok_plain,
                "t3_start_thread",
                {"project_id": "p-1", "message": "sp-aq", "idempotency_key": "sp-key-1"},
            )
            assert c_aq == 200 and not e_aq

            c_op, e_op, _, _ = await _mcp_http_tool_call(
                http,
                sp_tok_space,
                "t3_start_thread",
                {"project_id": "p-1", "message": "sp-ops", "idempotency_key": "sp-key-2"},
            )
            assert c_op == 200 and not e_op

    sp_entries = _read_audit_entries(sp_audit)
    assert len(sp_entries) == 2
    assert "auth_source" not in sp_entries[0]
    assert sp_entries[0]["actor"] == "aquiles"
    assert sp_entries[0]["client_id"] == "aquiles"
    assert "auth_source" not in sp_entries[1]
    assert sp_entries[1]["actor"] == "unknown"
    assert "client_id" not in sp_entries[1]

    idem_records = [
        json.loads(line)
        for line in sp_store.path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("status") == "completed"
    ]
    by_key = {rec["idempotency_key"]: rec["actor"] for rec in idem_records}
    assert by_key["sp-key-1"] == build_idempotency_scope(client_id="aquiles", actor="aquiles")
    assert by_key["sp-key-2"] == build_idempotency_scope(client_id="ops team", actor="ops team")


def test_multiauth_resolve_token_identity_forged_spoof_confusion_and_policy_errors() -> None:
    """Bloco B: unitarios puros de _resolve_token_identity e _audit_policy_reason."""
    import t3_dispatcher.server as server_mod
    from t3_dispatcher.audit import redact_reason
    from t3_dispatcher.policy import PolicyError

    resolve = server_mod._resolve_token_identity

    # Case 1: insecure_no_auth (token=None, require_auth=False)
    r1 = resolve(None, require_auth=False, expect_multiauth=False)
    assert (r1.actor, r1.audit_actor, r1.auth_method, r1.identity_error) == (
        "local-unauthenticated",
        "local-unauthenticated",
        "none",
        None,
    )

    # Case 2: token=None in authenticated / MultiAuth mode
    for req_auth, exp_ma in ((True, False), (False, True), (True, True)):
        r2 = resolve(None, require_auth=req_auth, expect_multiauth=exp_ma)
        assert r2.actor == "local-unauthenticated"
        assert r2.audit_actor == "local-unauthenticated"
        assert r2.auth_method == "none"
        assert r2.audit_client_id is None
        assert r2.auth_source is None
        assert r2.identity_error == server_mod._ERR_AUTH_REQUIRED

    # Case 4: single-provider Bearer with space in client_id ("ops team") preserves scope_key
    tok_ops = AccessToken(
        token="tok",
        client_id="ops team",
        scopes=["user"],
        subject="ops team",
        claims={"sub": "ops team", "auth_method": "bearer"},
    )
    r4 = resolve(tok_ops, require_auth=True, expect_multiauth=False)
    assert r4.identity_error is None
    assert r4.actor == "ops team"
    assert r4.audit_actor == "unknown"
    assert r4.policy_client_id == "ops team"
    assert r4.idempotency_client_id == "ops team"
    assert r4.audit_client_id is None
    assert build_idempotency_scope(
        client_id=r4.idempotency_client_id, actor=r4.actor
    ) == build_idempotency_scope(client_id="ops team", actor="ops team")

    # Case 5: unknown auth_method and invalid_github_oauth fail-closed even without client_policies
    tok_unknown = AccessToken(
        token="tok",
        client_id="aquiles",
        scopes=["user"],
        subject="aquiles",
        claims={"auth_method": "custom_jwt"},
    )
    r5a = resolve(tok_unknown, require_auth=True, expect_multiauth=False)
    assert r5a.auth_method == "custom_jwt"
    assert r5a.audit_client_id == "aquiles"
    assert r5a.identity_error == server_mod._ERR_AUTH_METHOD_UNSUPPORTED

    tok_bad_gh = AccessToken(
        token="tok",
        client_id="gh-client",
        scopes=["user"],
        subject="gh-sub",
        claims={"auth_method": "github_oauth", "login": "   "},
    )
    r5b = resolve(tok_bad_gh, require_auth=True, expect_multiauth=False)
    assert r5b.auth_method == "invalid_github_oauth"
    assert r5b.audit_client_id == "gh-client"
    assert r5b.identity_error == server_mod._ERR_AUTH_METHOD_UNSUPPORTED

    # Case 6: forged original_client_id when expect_multiauth=False
    tok_forged_sp = AccessToken(
        token="tok",
        client_id='["static_bearer","aquiles",null,"aquiles"]',
        original_client_id="aquiles",
        scopes=["user"],
        subject="aquiles",
        claims={"auth_method": "bearer"},
    )
    r6 = resolve(tok_forged_sp, require_auth=True, expect_multiauth=False)
    assert (r6.actor, r6.audit_actor, r6.auth_method, r6.audit_client_id, r6.auth_source) == (
        "invalid-identity",
        "invalid-identity",
        "invalid_multiauth",
        None,
        None,
    )
    assert r6.identity_error == server_mod._ERR_MULTIAUTH_INVALID

    # Case 7: MultiAuth without original_client_id
    tok_no_orig = AccessToken(
        token="tok",
        client_id="aquiles",
        scopes=["user"],
        subject="aquiles",
        claims={"auth_method": "bearer"},
    )
    r7 = resolve(tok_no_orig, require_auth=True, expect_multiauth=True)
    assert r7.auth_method == "invalid_multiauth"
    assert r7.identity_error == server_mod._ERR_MULTIAUTH_INVALID

    # Case 10: malformed JSON, wrong length, bad original_client_id, mismatch cid/iss/sub, non-canonical JSON
    invalid_envelopes = [
        AccessToken(
            token="t",
            client_id="{not-json",
            original_client_id="aquiles",
            scopes=["user"],
            subject="aquiles",
            claims={"auth_method": "bearer"},
        ),
        AccessToken(
            token="t",
            client_id='["static_bearer","aquiles",null]',
            original_client_id="aquiles",
            scopes=["user"],
            subject="aquiles",
            claims={"auth_method": "bearer"},
        ),
        AccessToken(
            token="t",
            client_id='["static_bearer","",null,""]',
            original_client_id="",
            scopes=["user"],
            subject="",
            claims={"auth_method": "bearer"},
        ),
        AccessToken(
            token="t",
            client_id='["static_bearer","ops team",null,"ops team"]',
            original_client_id="ops team",
            scopes=["user"],
            subject="ops team",
            claims={"auth_method": "bearer"},
        ),
        AccessToken(
            token="t",
            client_id='["static_bearer","bad\\nline",null,"bad\\nline"]',
            original_client_id="bad\nline",
            scopes=["user"],
            subject="bad\nline",
            claims={"auth_method": "bearer"},
        ),
        AccessToken(
            token="t",
            client_id='["static_bearer","Bearer secret",null,"Bearer secret"]',
            original_client_id="Bearer secret",
            scopes=["user"],
            subject="Bearer secret",
            claims={"auth_method": "bearer"},
        ),
        AccessToken(
            token="t",
            client_id='["static_bearer","ghp_1234567890abcdef",null,"ghp_1234567890abcdef"]',
            original_client_id="ghp_1234567890abcdef",
            scopes=["user"],
            subject="ghp_1234567890abcdef",
            claims={"auth_method": "bearer"},
        ),
        AccessToken(
            token="t",
            client_id='["static_bearer","eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",null,"x"]',
            original_client_id="eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
            scopes=["user"],
            subject="x",
            claims={"auth_method": "bearer"},
        ),
        AccessToken(
            token="t",
            client_id='["static_bearer","other",null,"aquiles"]',
            original_client_id="aquiles",
            scopes=["user"],
            subject="aquiles",
            claims={"auth_method": "bearer"},
        ),
        AccessToken(
            token="t",
            client_id='["static_bearer","aquiles","https://wrong-iss","aquiles"]',
            original_client_id="aquiles",
            scopes=["user"],
            subject="aquiles",
            claims={"auth_method": "bearer", "iss": "https://real-iss"},
        ),
        AccessToken(
            token="t",
            client_id='["static_bearer","aquiles",null,"wrong-sub"]',
            original_client_id="aquiles",
            scopes=["user"],
            subject="aquiles",
            claims={"auth_method": "bearer"},
        ),
        AccessToken(
            token="t",
            client_id='["static_bearer", "aquiles", null, "aquiles"]',
            original_client_id="aquiles",
            scopes=["user"],
            subject="aquiles",
            claims={"auth_method": "bearer"},
        ),
    ]
    for tok in invalid_envelopes:
        res = resolve(tok, require_auth=True, expect_multiauth=True)
        assert res.auth_method == "invalid_multiauth"
        assert res.audit_actor == "invalid-identity"
        assert res.audit_client_id is None
        assert res.auth_source is None
        assert res.identity_error == server_mod._ERR_MULTIAUTH_INVALID

    # Case 11: unrecognized source_id or configured:<hash>
    for bad_src in ("configured:deadbeef", "unknown_source"):
        tok_src = AccessToken(
            token="t",
            client_id=json.dumps([bad_src, "aquiles", None, "aquiles"], separators=(",", ":")),
            original_client_id="aquiles",
            scopes=["user"],
            subject="aquiles",
            claims={"auth_method": "bearer"},
        )
        res = resolve(tok_src, require_auth=True, expect_multiauth=True)
        assert res.auth_method == "invalid_multiauth"
        assert res.auth_source is None
        assert res.identity_error == server_mod._ERR_MULTIAUTH_SOURCE

    # Case 12: binding mismatch (claim confusion)
    tok_conf_oa = AccessToken(
        token="t",
        client_id='["github_oauth","aquiles",null,"aquiles"]',
        original_client_id="aquiles",
        scopes=["user"],
        subject="aquiles",
        claims={"auth_method": "bearer", "login": "jeff"},
    )
    r12a = resolve(tok_conf_oa, require_auth=True, expect_multiauth=True)
    assert r12a.auth_method == "invalid_multiauth"
    assert r12a.auth_source == "github_oauth"
    assert r12a.identity_error == server_mod._ERR_MULTIAUTH_BINDING

    tok_conf_br = AccessToken(
        token="t",
        client_id='["static_bearer","42",null,"42"]',
        original_client_id="42",
        scopes=["user"],
        subject="42",
        claims={"login": "jeff"},
    )
    r12b = resolve(tok_conf_br, require_auth=True, expect_multiauth=True)
    assert r12b.auth_method == "invalid_multiauth"
    assert r12b.auth_source == "static_bearer"
    assert r12b.identity_error == server_mod._ERR_MULTIAUTH_BINDING

    # All 5 identity policy error constants are preserved verbatim under message="authorized" and redact_reason
    assert len(server_mod._IDENTITY_POLICY_ERRORS) == 5
    for constant in server_mod._IDENTITY_POLICY_ERRORS:
        assert "not authorized" in constant
        assert redact_reason(constant) == constant
        assert server_mod._audit_policy_reason(PolicyError(constant), message="authorized") == constant
    # Dynamic PolicyError containing message continues to be redacted
    assert (
        server_mod._audit_policy_reason(
            PolicyError("Failed on authorized payload"), message="authorized"
        )
        == "Failed on [REDACTED] payload"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("with_client_policies", [True, False])
async def test_multiauth_handlers_forged_confusion_identity_error_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_client_policies: bool,
) -> None:
    """Bloco C: handlers com Client(mcp) provando fail-closed com e sem client_policies, ordem #5->#4->#6 e preservacao das 5 constantes sob message='authorized'."""
    import t3_dispatcher.server as server_mod
    from t3_dispatcher.auth import hash_token

    allowed_root = tmp_path / "allowed"
    (allowed_root / "bruno-app").mkdir(parents=True)
    tokens_file = tmp_path / "tokens.sha256"
    tokens_file.write_text(f"aquiles:{hash_token('tok-aq')}\n", encoding="utf-8")
    os.chmod(tokens_file, 0o600)

    state_dir = tmp_path / "state"
    env: dict[str, str] = {
        "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
        "T3_DISPATCHER_STATE_DIR": str(state_dir),
        "T3_DISPATCHER_PUBLIC_URL": "https://dispatcher.example.ts.net",
        "T3_DISPATCHER_GITHUB_CLIENT_ID": "gh-cid",
        "T3_DISPATCHER_GITHUB_CLIENT_SECRET": "gh-csecret",
        "T3_DISPATCHER_ALLOWED_GITHUB_USERS": "jeff",
        "T3_DISPATCHER_ALLOW_REGISTER": "false",
        "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens_file),
    }
    if with_client_policies:
        pol_file = tmp_path / "policies.json"
        pol_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "clients": {
                        "aquiles": {
                            "allowed_project_ids": ["p-bruno-only"],
                            "allow_create_project": False,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        os.chmod(pol_file, 0o600)
        env["T3_DISPATCHER_CLIENT_POLICIES_FILE"] = str(pol_file)

    settings = Settings.from_env(env)
    fake_client = FakeT3Client(
        projects=[ProjectInfo("p-bruno-only", "Bruno App", str(allowed_root / "bruno-app"))],
        threads={
            "th-bruno": {
                "thread": {"threadId": "th-bruno", "projectId": "p-bruno-only", "status": "idle"},
                "messages": [],
            }
        },
    )
    audit = AuditLogger(state_dir)
    store = IdempotencyStore(state_dir)
    mcp = create_mcp_server(
        settings, t3_client=fake_client, audit_logger=audit, idempotency_store=store
    )

    current_token: AccessToken | None = None
    monkeypatch.setattr(server_mod, "get_access_token", lambda: current_token)

    cases: list[tuple[str, AccessToken | None, str, str, str | None, str]] = [
        (
            "none-in-auth-mode",
            None,
            "local-unauthenticated",
            "none",
            None,
            server_mod._ERR_AUTH_REQUIRED,
        ),
        (
            "malformed-json",
            AccessToken(
                token="t",
                client_id="{bad",
                original_client_id="aquiles",
                scopes=["user"],
                subject="aquiles",
                claims={"auth_method": "bearer"},
            ),
            "invalid-identity",
            "invalid_multiauth",
            None,
            server_mod._ERR_MULTIAUTH_INVALID,
        ),
        (
            "forged-secret-orig",
            AccessToken(
                token="t",
                client_id='["static_bearer","ghp_1234567890abcdef",null,"ghp_1234567890abcdef"]',
                original_client_id="ghp_1234567890abcdef",
                scopes=["user"],
                subject="ghp_1234567890abcdef",
                claims={"auth_method": "bearer"},
            ),
            "invalid-identity",
            "invalid_multiauth",
            None,
            server_mod._ERR_MULTIAUTH_INVALID,
        ),
        (
            "forged-jwt-orig",
            AccessToken(
                token="t",
                client_id='["static_bearer","eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",null,"x"]',
                original_client_id="eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
                scopes=["user"],
                subject="x",
                claims={"auth_method": "bearer"},
            ),
            "invalid-identity",
            "invalid_multiauth",
            None,
            server_mod._ERR_MULTIAUTH_INVALID,
        ),
        (
            "unknown-source",
            AccessToken(
                token="t",
                client_id='["configured:deadbeef","aquiles",null,"aquiles"]',
                original_client_id="aquiles",
                scopes=["user"],
                subject="aquiles",
                claims={"auth_method": "bearer"},
            ),
            "invalid-identity",
            "invalid_multiauth",
            None,
            server_mod._ERR_MULTIAUTH_SOURCE,
        ),
        (
            "claim-confusion",
            AccessToken(
                token="t",
                client_id='["github_oauth","aquiles",null,"aquiles"]',
                original_client_id="aquiles",
                scopes=["user"],
                subject="aquiles",
                claims={"auth_method": "bearer", "login": "jeff"},
            ),
            "invalid-identity",
            "invalid_multiauth",
            "github_oauth",
            server_mod._ERR_MULTIAUTH_BINDING,
        ),
    ]

    with (
        mock.patch.object(audit, "ensure_ready", wraps=audit.ensure_ready) as ensure_ready_spy,
        mock.patch.object(store, "key_lock", wraps=store.key_lock) as key_lock_spy,
        mock.patch.object(store, "reserve", wraps=store.reserve) as reserve_spy,
    ):
        async with Client(mcp) as client:
            for label, tok, exp_actor, exp_method, exp_source, exp_reason in cases:
                current_token = tok
                fake_client.calls.clear()
                for tool_name, args in (
                    ("t3_list_projects", {}),
                    ("t3_create_project", {"path": "nope", "create_directory": False}),
                    ("t3_list_threads", {"project_id": "p-bruno-only"}),
                    (
                        "t3_start_thread",
                        {
                            "project_id": "p-bruno-only",
                            "message": "authorized",
                            "idempotency_key": f"k-{label}",
                        },
                    ),
                    ("t3_get_thread", {"thread_id": "th-bruno", "messages": 0}),
                    ("t3_send_message", {"thread_id": "th-bruno", "message": "authorized"}),
                ):
                    ensure_before = ensure_ready_spy.call_count
                    with pytest.raises(Exception, match=exp_reason):
                        await client.call_tool(tool_name, args)
                    if tool_name == "t3_start_thread":
                        assert ensure_ready_spy.call_count == ensure_before
                    e = _read_audit_entries(audit)[-1]
                    assert e["tool"] == tool_name
                    assert e["decision"] == "deny"
                    assert e["actor"] == exp_actor
                    assert e["auth_method"] == exp_method
                    assert "client_id" not in e
                    assert e.get("auth_source") == exp_source
                    assert "project_id" not in e
                    assert "thread_id" not in e
                    assert "provider" not in e
                    assert "model" not in e
                    assert e["reason"] == exp_reason
                assert fake_client.calls == []

    # Also verify single-provider unknown auth_method fails closed across all 6 tools even with client_policies=None
    sp_state = tmp_path / "sp-unknown-state"
    sp_settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(allowed_root),
            "T3_DISPATCHER_STATE_DIR": str(sp_state),
            "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens_file),
        }
    )
    sp_audit = AuditLogger(sp_state)
    sp_store = IdempotencyStore(sp_state)
    sp_mcp = create_mcp_server(
        sp_settings, t3_client=fake_client, audit_logger=sp_audit, idempotency_store=sp_store
    )
    current_token = AccessToken(
        token="t",
        client_id="aquiles",
        scopes=["user"],
        subject="aquiles",
        claims={"auth_method": "custom_jwt"},
    )
    fake_client.calls.clear()
    async with Client(sp_mcp) as sp_client:
        for sp_tool, sp_args in (
            ("t3_list_projects", {}),
            ("t3_create_project", {"path": "nope", "create_directory": False}),
            ("t3_list_threads", {"project_id": "p-bruno-only"}),
            (
                "t3_start_thread",
                {
                    "project_id": "p-bruno-only",
                    "message": "authorized",
                    "idempotency_key": "k-custom-jwt",
                },
            ),
            ("t3_get_thread", {"thread_id": "th-bruno", "messages": 0}),
            ("t3_send_message", {"thread_id": "th-bruno", "message": "authorized"}),
        ):
            with pytest.raises(Exception, match=server_mod._ERR_AUTH_METHOD_UNSUPPORTED):
                await sp_client.call_tool(sp_tool, sp_args)
            sp_entry = _read_audit_entries(sp_audit)[-1]
            assert sp_entry["tool"] == sp_tool
            assert sp_entry["decision"] == "deny"
            assert sp_entry["auth_method"] == "custom_jwt"
            assert sp_entry["reason"] == server_mod._ERR_AUTH_METHOD_UNSUPPORTED
            assert "project_id" not in sp_entry
            assert "thread_id" not in sp_entry
    assert fake_client.calls == []
    assert not sp_store.path.exists()

    assert key_lock_spy.call_count == 0
    assert reserve_spy.call_count == 0
    assert not store.path.exists()
    audit_text = audit.path.read_text(encoding="utf-8")
    for secret in ("ghp_1234567890abcdef", "eyJhbGciOiJIUzI1NiJ9"):
        assert secret not in audit_text
