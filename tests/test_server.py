from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client

from t3_dispatcher.audit import AuditLogger
from t3_dispatcher.config import Settings
from t3_dispatcher.server import create_mcp_server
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
        with pytest.raises(Exception, match="allowed list"):
            await client.call_tool("t3_send_message", {"thread_id": "th-codex", "message": "go"})
        with pytest.raises(Exception, match="unknown"):
            await client.call_tool("t3_send_message", {"thread_id": "th-unknown", "message": "go"})
    assert fake_client.sent == [("th-team", "go")]

    lines = [json.loads(l) for l in audit.path.read_text().splitlines() if l.strip()]
    start = next(e for e in lines if e["tool"] == "t3_start_thread")
    assert start["provider"] == "claudeAgent_team"
    denied = [e for e in lines if e["tool"] == "t3_send_message" and e["decision"] == "deny"]
    assert {e.get("provider") for e in denied} == {"codex_personal", None}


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
        # A/B: 0644 and 0700 fail closed BEFORE any t3_client invocation across all mutable tools.
        for bad_mode in (0o644, 0o700):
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

            assert fake_client.calls == []
            assert fake_client.started == []
            assert fake_client.sent == []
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
