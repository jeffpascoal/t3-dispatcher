from __future__ import annotations

import asyncio
import errno
import json
import math
import os
import selectors
import shutil
import signal
import sqlite3
import subprocess
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ALLOWED_SUBPROCESS_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH", "HOME", "USER", "LOGNAME",
        "LANG", "LC_ALL", "LC_CTYPE", "TZ",
        "TMPDIR", "XDG_RUNTIME_DIR",
    }
)

_TERM_GRACE_SECONDS: float = 0.5


def _build_subprocess_env(
    t3_home: Path, source_env: Mapping[str, str] | None = None
) -> dict[str, str]:
    source = os.environ if source_env is None else source_env
    env = {k: v for k, v in source.items() if k in _ALLOWED_SUBPROCESS_ENV_KEYS}
    env["T3CODE_HOME"] = str(t3_home)
    return env


def _validate_timeout_seconds(timeout_seconds: object) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError("timeout_seconds must be a positive finite number")
    try:
        timeout_float = float(timeout_seconds)
    except OverflowError as exc:
        raise ValueError(
            "timeout_seconds must be a positive finite number within float range"
        ) from exc
    if not math.isfinite(timeout_float) or timeout_float <= 0:
        raise ValueError("timeout_seconds must be a positive finite number")
    return timeout_float


def _is_valid_pgid(pid: object) -> bool:
    return (
        isinstance(pid, int)
        and not isinstance(pid, bool)
        and pid > 0
        and hasattr(os, "killpg")
    )


def _close_stream(stream: Any) -> None:
    if stream is not None:
        try:
            stream.close()
        except OSError:
            pass


def _close_popen_pipes(proc: subprocess.Popen[Any]) -> None:
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        _close_stream(stream)


def _signal_process_group(proc: subprocess.Popen[Any], sig: int) -> None:
    if _is_valid_pgid(proc.pid):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        return
    try:
        proc.terminate() if sig == signal.SIGTERM else proc.kill()
    except ProcessLookupError:
        pass


_PROC_STAT_MISSING = "missing"
_PROC_STAT_ERROR = "error"


def _read_proc_stat_fields(pid: int) -> list[str] | str:
    try:
        content = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        if isinstance(exc, (FileNotFoundError, ProcessLookupError)) or exc.errno in (
            errno.ENOENT,
            errno.ESRCH,
        ):
            return _PROC_STAT_MISSING
        return _PROC_STAT_ERROR
    rparen = content.rfind(")")
    if rparen == -1:
        return _PROC_STAT_ERROR
    fields = content[rparen + 2 :].split()
    return fields if fields else _PROC_STAT_ERROR


def _child_exit_status_no_reap(proc: subprocess.Popen[Any]) -> bool | None:
    """Return True if child exited, False if still running, or None if unknown (no reap)."""
    if proc.returncode is not None:
        return True
    waitid = getattr(os, "waitid", None)
    if callable(waitid) and all(
        hasattr(os, attr) for attr in ("P_PID", "WEXITED", "WNOHANG", "WNOWAIT")
    ):
        try:
            flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
            info = waitid(os.P_PID, proc.pid, flags)
            return info is not None and getattr(info, "si_pid", None) == proc.pid
        except ChildProcessError:
            return True
        except OSError as exc:
            if exc.errno != errno.ENOSYS:
                raise
    fields = _read_proc_stat_fields(proc.pid)
    if isinstance(fields, list):
        return fields[0] in ("Z", "X")
    return None


def _has_other_proc_group_members(pgid: int, *, exclude_pid: int) -> bool | None:
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    inconclusive = False
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == exclude_pid:
            continue
        fields = _read_proc_stat_fields(pid)
        if fields == _PROC_STAT_MISSING:
            continue
        if not isinstance(fields, list) or len(fields) < 3:
            inconclusive = True
            continue
        try:
            pgrp = int(fields[2])
        except ValueError:
            inconclusive = True
            continue
        if pgrp == pgid and fields[0] not in ("Z", "X"):
            return True
    return None if inconclusive else False


def _process_group_alive(
    pgid: int, *, leader_pid: int, leader_exited: bool
) -> bool:
    if not _is_valid_pgid(pgid):
        return not leader_exited
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    if not leader_exited:
        return True
    others = _has_other_proc_group_members(pgid, exclude_pid=leader_pid)
    return True if others is None else others


def _wait_until_group_dead(proc: subprocess.Popen[Any], timeout: float) -> bool:
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        child_exited = _child_exit_status_no_reap(proc)
        if child_exited is True and not _process_group_alive(
            proc.pid, leader_pid=proc.pid, leader_exited=True
        ):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.01, remaining))


def _wait_until_pgid_gone(pgid: int, timeout: float) -> bool:
    if not _is_valid_pgid(pgid):
        return True
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except OSError:
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.01, remaining))


def _communicate_thread(
    proc: subprocess.Popen[bytes],
    stdin_bytes: bytes | None,
    stop_event: threading.Event,
    poll_lock: threading.Lock,
    loop: asyncio.AbstractEventLoop,
    done_future: asyncio.Future[tuple[bytes, bytes]],
) -> None:
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    error: BaseException | None = None
    stdin_view = memoryview(stdin_bytes) if stdin_bytes is not None else None
    try:
        with selectors.DefaultSelector() as selector:
            stdin_offset = 0
            if proc.stdin is not None:
                if not stdin_view:
                    _close_stream(proc.stdin)
                else:
                    os.set_blocking(proc.stdin.fileno(), False)
                    selector.register(proc.stdin.fileno(), selectors.EVENT_WRITE, None)

            for stream, chunks in ((proc.stdout, stdout_chunks), (proc.stderr, stderr_chunks)):
                if stream is not None:
                    os.set_blocking(stream.fileno(), False)
                    selector.register(stream.fileno(), selectors.EVENT_READ, chunks)

            while selector.get_map() and not stop_event.is_set():
                for key, _ in selector.select(timeout=0.05):
                    fd = key.fd
                    if key.data is None:  # stdin write
                        assert stdin_view is not None
                        try:
                            stdin_offset += os.write(fd, stdin_view[stdin_offset:])
                        except (BlockingIOError, InterruptedError):
                            continue
                        except (BrokenPipeError, OSError):
                            selector.unregister(fd)
                            _close_stream(proc.stdin)
                            continue
                        if stdin_offset >= len(stdin_view):
                            selector.unregister(fd)
                            _close_stream(proc.stdin)
                    else:  # stdout / stderr read
                        try:
                            chunk = os.read(fd, 65536)
                        except (BlockingIOError, InterruptedError):
                            continue
                        except OSError:
                            selector.unregister(fd)
                            continue
                        if not chunk:
                            selector.unregister(fd)
                        else:
                            key.data.append(chunk)

        while not stop_event.is_set():
            status = _child_exit_status_no_reap(proc)
            if status is True:
                break
            if status is None:
                with poll_lock:
                    if stop_event.is_set():
                        break
                    if proc.poll() is not None:
                        break
                stop_event.wait(0.01)
                continue
            stop_event.wait(0.005)
    except BaseException as exc:
        error = exc
    finally:
        if stdin_view is not None:
            stdin_view.release()
        if not stop_event.is_set():

            def _resolve() -> None:
                if not done_future.done():
                    if error is not None:
                        done_future.set_exception(error)
                    else:
                        done_future.set_result(
                            (b"".join(stdout_chunks), b"".join(stderr_chunks))
                        )

            try:
                loop.call_soon_threadsafe(_resolve)
            except RuntimeError:
                pass


def _terminate_and_reap_process_group(
    proc: subprocess.Popen[Any],
    *,
    comm_thread: threading.Thread | None = None,
    stop_event: threading.Event | None = None,
    term_sent: bool = False,
    grace_seconds: float | None = None,
    kill_wait_timeout: float = 5.0,
) -> None:
    effective_grace = (
        _TERM_GRACE_SECONDS if grace_seconds is None else max(0.0, float(grace_seconds))
    )
    if stop_event is not None:
        stop_event.set()
    try:
        if not term_sent:
            _signal_process_group(proc, signal.SIGTERM)
        if not _wait_until_group_dead(proc, effective_grace):
            _signal_process_group(proc, signal.SIGKILL)
            try:
                proc.wait(timeout=max(1.0, kill_wait_timeout))
            except (OSError, subprocess.TimeoutExpired):
                pass
            _wait_until_pgid_gone(proc.pid, kill_wait_timeout)
    finally:
        if stop_event is not None:
            stop_event.set()
        if comm_thread is not None and comm_thread.is_alive():
            comm_thread.join(timeout=max(1.0, kill_wait_timeout))
        if proc.returncode is None:
            try:
                proc.wait(timeout=max(1.0, kill_wait_timeout))
            except (OSError, subprocess.TimeoutExpired):
                pass
        _close_popen_pipes(proc)


def _start_cleanup_thread(
    loop: asyncio.AbstractEventLoop,
    proc: subprocess.Popen[Any],
    *,
    comm_thread: threading.Thread,
    stop_event: threading.Event,
    grace_seconds: float | None = None,
) -> asyncio.Future[None]:
    cleanup_done: asyncio.Future[None] = loop.create_future()

    def _runner() -> None:
        try:
            _terminate_and_reap_process_group(
                proc,
                comm_thread=comm_thread,
                stop_event=stop_event,
                term_sent=True,
                grace_seconds=grace_seconds,
            )
        finally:
            try:
                loop.call_soon_threadsafe(
                    lambda: None if cleanup_done.done() else cleanup_done.set_result(None)
                )
            except RuntimeError:
                pass

    cleanup_thread = threading.Thread(
        target=_runner, name=f"t3-cli-cleanup-{proc.pid}", daemon=False
    )
    try:
        cleanup_thread.start()
    except BaseException:
        _terminate_and_reap_process_group(
            proc,
            comm_thread=comm_thread,
            stop_event=stop_event,
            term_sent=True,
            grace_seconds=grace_seconds,
        )
        raise
    return cleanup_done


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
        timeout_seconds: float = 60,
    ) -> None:
        _validate_timeout_seconds(timeout_seconds)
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
        timeout_float = _validate_timeout_seconds(self._timeout_seconds)
        binary = self.resolve_binary()
        cmd = [str(binary), *args]
        env = _build_subprocess_env(self._t3_home)

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=(
                    subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL
                ),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
        except OSError as exc:
            raise T3ClientError(f"Failed to execute T3 CLI: {exc}") from exc

        loop = asyncio.get_running_loop()
        done_future: asyncio.Future[tuple[bytes, bytes]] = loop.create_future()
        stop_event = threading.Event()
        poll_lock = threading.Lock()
        comm_thread = threading.Thread(
            target=_communicate_thread,
            args=(proc, stdin_bytes, stop_event, poll_lock, loop, done_future),
            name=f"t3-cli-io-{proc.pid}",
            daemon=True,
        )
        try:
            comm_thread.start()
        except BaseException:
            _terminate_and_reap_process_group(
                proc,
                comm_thread=None,
                stop_event=stop_event,
                term_sent=False,
            )
            raise

        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                done_future, timeout=timeout_float
            )
        except BaseException as exc:
            with poll_lock:
                stop_event.set()
            _signal_process_group(proc, signal.SIGTERM)
            cleanup_done = _start_cleanup_thread(
                loop, proc, comm_thread=comm_thread, stop_event=stop_event
            )
            if isinstance(exc, asyncio.TimeoutError):
                await cleanup_done
                raise T3ClientError(
                    f"T3 CLI timed out after {self._timeout_seconds}s"
                ) from exc
            if isinstance(exc, asyncio.CancelledError):
                await cleanup_done
            raise

        try:
            returncode = proc.returncode
            if returncode is None:
                if _child_exit_status_no_reap(proc) is True:
                    returncode = proc.poll()
                if returncode is None:
                    returncode = await asyncio.to_thread(proc.wait)
            if comm_thread.is_alive():
                await asyncio.to_thread(comm_thread.join)
        finally:
            if comm_thread.is_alive():
                stop_event.set()
                comm_thread.join(timeout=1.0)
            _close_popen_pipes(proc)

        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        if returncode != 0:
            detail = stderr.strip() or stdout.strip() or f"exit code {returncode}"
            raise T3ClientError(f"T3 CLI failed ({returncode}): {detail[:500]}")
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
