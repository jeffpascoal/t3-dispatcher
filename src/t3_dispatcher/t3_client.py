from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class T3ClientError(RuntimeError):
    """Raised when a local T3 Code CLI or state query fails."""


@dataclass(frozen=True)
class ProjectInfo:
    project_id: str
    title: str
    workspace_root: str
    default_model_selection: dict[str, Any] | None = None
    archived_at: str | None = None
    created_at: str | None = None
    updated_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "projectId": self.project_id,
            "title": self.title,
            "workspaceRoot": self.workspace_root,
            "defaultModelSelection": self.default_model_selection,
            "archivedAt": self.archived_at,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
        }


def resolve_t3_binary(t3_home: Path, explicit_bin: Path | None = None) -> Path:
    if explicit_bin is not None:
        if not explicit_bin.exists():
            raise T3ClientError(f"Configured T3 binary does not exist: {explicit_bin}")
        return explicit_bin

    state_file = t3_home / "runtime" / "service-state.json"
    if state_file.exists():
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            active = data.get("activeVersion")
            if isinstance(active, str) and active.strip():
                candidate = t3_home / "runtime" / "versions" / active.strip() / "t3"
                if candidate.exists():
                    return candidate
        except (OSError, ValueError):
            pass

    discovered = shutil.which("t3")
    if discovered:
        return Path(discovered)

    raise T3ClientError(
        "Unable to locate the T3 CLI binary. Set T3_DISPATCHER_T3_BIN or ensure `t3` is on PATH."
    )


def _parse_json_output(raw: str, *, context: str) -> Any:
    text = raw.strip()
    if not text:
        raise T3ClientError(f"Empty JSON output from `{context}`")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Some CLI builds emit diagnostic log lines before the JSON payload.
        for idx, ch in enumerate(text):
            if ch in "{[":
                try:
                    return json.loads(text[idx:])
                except json.JSONDecodeError:
                    continue
        raise T3ClientError(f"Invalid JSON output from `{context}`: {text[:300]}")


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _validate_cli_token(name: str, value: str) -> str:
    """Validate a single-token CLI argument (IDs, provider, model, worktree, branch)."""
    if not isinstance(value, str) or not value:
        raise T3ClientError(f"Invalid `{name}`: must be a non-empty string")
    if _has_control_chars(value):
        raise T3ClientError(f"Invalid `{name}`: must not contain control characters")
    if not value.strip() or any(ch.isspace() for ch in value):
        raise T3ClientError(f"Invalid `{name}`: must not contain whitespace")
    if value.startswith("-"):
        raise T3ClientError(f"Invalid `{name}`: must not start with '-'")
    return value


def _validate_cli_title(value: str | None) -> str | None:
    """Validate an optional `--title` argument."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise T3ClientError("Invalid `title`: must be a string")
    if _has_control_chars(value):
        raise T3ClientError("Invalid `title`: must not contain control characters")
    if value == "":
        return None
    if not value.strip():
        raise T3ClientError("Invalid `title`: must not be only whitespace")
    if value.startswith("-") or value.lstrip().startswith("-"):
        raise T3ClientError("Invalid `title`: must not start with '-'")
    return value


def _validate_cli_option(value: str) -> str:
    """Validate a single `--option` item (e.g. `effort=high`)."""
    if not isinstance(value, str) or not value:
        raise T3ClientError("Invalid `options` item: must be a non-empty string")
    if _has_control_chars(value):
        raise T3ClientError("Invalid `options` item: must not contain control characters")
    if not value.strip():
        raise T3ClientError("Invalid `options` item: must not be only whitespace")
    if value != value.strip():
        raise T3ClientError(
            "Invalid `options` item: must not have leading or trailing whitespace"
        )
    if value.startswith("-"):
        raise T3ClientError("Invalid `options` item: must not start with '-'")
    return value


class T3Client:
    """Thin adapter over the local T3 Code SQLite projection and CLI."""

    def __init__(
        self,
        *,
        t3_home: Path,
        t3_bin: Path | None = None,
        timeout_seconds: int = 60,
    ) -> None:
        self._t3_home = t3_home.expanduser().resolve()
        self._explicit_bin = t3_bin
        self._timeout_seconds = timeout_seconds

    @property
    def state_db_path(self) -> Path:
        return self._t3_home / "userdata" / "statev2.sqlite"

    def resolve_binary(self) -> Path:
        return resolve_t3_binary(self._t3_home, self._explicit_bin)

    def list_projects(self, *, include_archived: bool = False) -> list[ProjectInfo]:
        db_path = self.state_db_path
        if not db_path.exists():
            raise T3ClientError(f"T3 state database not found at {db_path}")

        query = (
            "SELECT project_id, title, workspace_root, default_model_selection_json, "
            "archived_at, created_at, updated_at "
            "FROM projection_projects "
            "WHERE deleted_at IS NULL"
        )
        if not include_archived:
            query += " AND archived_at IS NULL"
        query += " ORDER BY updated_at DESC"

        uri = f"file:{db_path}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=5.0)
        try:
            rows = con.execute(query).fetchall()
        except sqlite3.Error as exc:
            raise T3ClientError(f"Failed to query T3 projects: {exc}") from exc
        finally:
            con.close()

        projects: list[ProjectInfo] = []
        for row in rows:
            raw_model = row[3]
            parsed_model: dict[str, Any] | None = None
            if raw_model:
                try:
                    parsed = json.loads(raw_model)
                    if isinstance(parsed, dict):
                        parsed_model = parsed
                except ValueError:
                    parsed_model = None
            projects.append(
                ProjectInfo(
                    project_id=str(row[0]),
                    title=str(row[1] or ""),
                    workspace_root=str(row[2] or ""),
                    default_model_selection=parsed_model,
                    archived_at=row[4],
                    created_at=row[5],
                    updated_at=row[6],
                )
            )
        return projects

    def find_project_by_id(
        self, project_id: str, *, include_archived: bool = True
    ) -> ProjectInfo | None:
        for proj in self.list_projects(include_archived=include_archived):
            if proj.project_id == project_id:
                return proj
        return None

    async def _run_cli(
        self,
        args: list[str],
        *,
        stdin_bytes: bytes | None = None,
    ) -> str:
        binary = self.resolve_binary()
        cmd = [str(binary), *args]
        env = dict(os.environ)
        env["T3CODE_HOME"] = str(self._t3_home)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(input=stdin_bytes),
                timeout=self._timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.communicate()
            raise T3ClientError(
                f"T3 CLI timed out after {self._timeout_seconds}s"
            ) from exc

        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            detail = (stderr.strip() or stdout.strip() or f"exit code {proc.returncode}")
            raise T3ClientError(f"T3 CLI failed ({proc.returncode}): {detail[:500]}")
        return stdout

    async def create_project(
        self,
        workspace_root: Path,
        *,
        title: str | None = None,
        create_directory: bool = True,
    ) -> dict[str, Any]:
        validated_title = _validate_cli_title(title)
        if _has_control_chars(str(workspace_root)):
            raise T3ClientError(
                "Invalid `workspace_root`: must not contain control characters"
            )
        resolved = workspace_root.resolve()
        resolved_str = str(resolved)
        if _has_control_chars(resolved_str) or resolved_str.startswith("-"):
            raise T3ClientError("Invalid `workspace_root`: contains forbidden characters")

        if create_directory:
            resolved.mkdir(parents=True, exist_ok=True)
        elif not resolved.is_dir():
            raise T3ClientError(f"Directory does not exist: {resolved}")

        args = ["project", "add", "--base-dir", str(self._t3_home)]
        if validated_title:
            args.extend(["--title", validated_title])
        args.append(resolved_str)

        raw_out = await self._run_cli(args)

        for project in self.list_projects(include_archived=True):
            try:
                if Path(project.workspace_root).resolve() == resolved:
                    return project.to_dict()
            except OSError:
                continue

        return {
            "workspaceRoot": resolved_str,
            "title": validated_title or resolved.name,
            "rawOutput": raw_out.strip(),
        }

    async def list_threads(
        self, project_id: str, *, limit: int = 20
    ) -> list[dict[str, Any]]:
        project_id = _validate_cli_token("project_id", project_id)
        stdout = await self._run_cli(
            [
                "thread",
                "list",
                "--base-dir",
                str(self._t3_home),
                "--project",
                project_id,
                "--json",
            ]
        )
        data = _parse_json_output(stdout, context="t3 thread list")
        if not isinstance(data, list):
            raise T3ClientError("Unexpected response format from `t3 thread list`")
        return data[: max(1, limit)]

    async def start_thread(
        self,
        project_id: str,
        message: str,
        *,
        title: str | None = None,
        generate_title: bool = False,
        provider: str | None = None,
        model: str | None = None,
        options: list[str] | None = None,
        worktree: str | None = None,
        branch: str | None = None,
    ) -> dict[str, Any]:
        project_id = _validate_cli_token("project_id", project_id)
        validated_title = _validate_cli_title(title)
        if provider is not None:
            provider = _validate_cli_token("provider", provider)
        if model is not None:
            model = _validate_cli_token("model", model)
        validated_options = (
            [_validate_cli_option(opt) for opt in options] if options is not None else []
        )
        if worktree is not None:
            worktree = _validate_cli_token("worktree", worktree)
        if branch is not None:
            branch = _validate_cli_token("branch", branch)

        if bool(provider) != bool(model):
            raise T3ClientError("`provider` and `model` must be provided together")
        if validated_options and not (provider and model):
            raise T3ClientError("`options` requires both `provider` and `model`")
        if branch and not worktree:
            raise T3ClientError("`branch` requires `worktree`")

        args = ["thread", "start", "--base-dir", str(self._t3_home)]
        if validated_title:
            args.extend(["--title", validated_title])
        if generate_title:
            args.append("--generate-title")
        if provider and model:
            args.extend(["--provider", provider, "--model", model])
        for opt in validated_options:
            args.extend(["--option", opt])
        if worktree:
            args.extend(["--worktree", worktree])
        if branch:
            args.extend(["--branch", branch])
        args.extend(["--json", project_id, "-"])

        stdout = await self._run_cli(args, stdin_bytes=message.encode("utf-8"))
        data = _parse_json_output(stdout, context="t3 thread start")
        if not isinstance(data, dict):
            return {"result": data}

        thread_id = data.get("threadId")
        if isinstance(thread_id, str) and thread_id and not data.get("link"):
            try:
                details = await self.get_thread(thread_id, messages=0)
                thread = details.get("thread") if isinstance(details, dict) else None
                if isinstance(thread, dict):
                    for key in ("link", "status", "title", "projectId"):
                        if not data.get(key) and thread.get(key) is not None:
                            data[key] = thread[key]
            except T3ClientError:
                pass
        return data

    async def send_message(self, thread_id: str, message: str) -> dict[str, Any]:
        thread_id = _validate_cli_token("thread_id", thread_id)
        stdout = await self._run_cli(
            [
                "thread",
                "send",
                "--base-dir",
                str(self._t3_home),
                "--json",
                thread_id,
                "-",
            ],
            stdin_bytes=message.encode("utf-8"),
        )
        data = _parse_json_output(stdout, context="t3 thread send")
        if not isinstance(data, dict):
            return {"result": data}
        return data

    async def get_thread(self, thread_id: str, *, messages: int = 5) -> dict[str, Any]:
        thread_id = _validate_cli_token("thread_id", thread_id)
        clamped = max(0, min(messages, 50))
        stdout = await self._run_cli(
            [
                "thread",
                "show",
                "--base-dir",
                str(self._t3_home),
                "--messages",
                str(clamped),
                "--json",
                thread_id,
            ]
        )
        data = _parse_json_output(stdout, context="t3 thread show")
        if not isinstance(data, dict):
            raise T3ClientError("Unexpected response format from `t3 thread show`")
        return data
