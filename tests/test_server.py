from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client

from t3_dispatcher.audit import AuditLogger
from t3_dispatcher.config import Settings
from t3_dispatcher.server import create_mcp_server
from t3_dispatcher.t3_client import ProjectInfo


class FakeT3Client:
    def __init__(self, projects: list[ProjectInfo], threads: dict[str, dict[str, Any]]) -> None:
        self._projects = list(projects)
        self._threads = dict(threads)
        self.started: list[dict[str, Any]] = []
        self.sent: list[tuple[str, str]] = []

    def list_projects(self, *, include_archived: bool = False) -> list[ProjectInfo]:
        return [
            p for p in self._projects if include_archived or p.archived_at is None
        ]

    def find_project_by_id(
        self, project_id: str, *, include_archived: bool = True
    ) -> ProjectInfo | None:
        for p in self.list_projects(include_archived=include_archived):
            if p.project_id == project_id:
                return p
        return None

    async def create_project(
        self,
        workspace_root: Path,
        *,
        title: str | None = None,
        create_directory: bool = True,
    ) -> dict[str, Any]:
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
        return [
            t["thread"]
            for t in self._threads.values()
            if t["thread"]["projectId"] == project_id
        ][:limit]

    async def start_thread(self, project_id: str, message: str, **kwargs: Any) -> dict[str, Any]:
        self.started.append({"projectId": project_id, "message": message, **kwargs})
        thread_id = f"thread-{len(self.started)}"
        self._threads[thread_id] = {
            "thread": {"threadId": thread_id, "projectId": project_id, "status": "running"},
            "messages": [{"role": "user", "text": message}],
        }
        return {"threadId": thread_id, "projectId": project_id, "status": "running"}

    async def get_thread(self, thread_id: str, *, messages: int = 5) -> dict[str, Any]:
        return self._threads[thread_id]

    async def send_message(self, thread_id: str, message: str) -> dict[str, Any]:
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
