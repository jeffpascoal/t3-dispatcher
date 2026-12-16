from __future__ import annotations

import time
from typing import Any

from fastmcp import FastMCP
from fastmcp.server.dependencies import get_access_token
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .audit import AuditLogger, AuditPostExecutionError
from .auth import RegistrationGateMiddleware, build_auth_provider
from .config import Settings
from .policy import PolicyError, ScopePolicy
from .t3_client import T3Client

SERVER_INSTRUCTIONS = (
    "Bridge to a local T3 Code server within a configured workspace root. "
    "Use t3_list_projects to discover available projects, t3_create_project to "
    "register a new project directory under the allowed root, t3_start_thread to "
    "open a new task thread, t3_list_threads and t3_get_thread to inspect progress, "
    "and t3_send_message to send follow-up instructions to an existing thread."
)


def _current_actor() -> tuple[str, str]:
    token = get_access_token()
    if token is None:
        return ("local-unauthenticated", "none")
    claims = token.claims or {}
    login = claims.get("login")
    if login:
        return (str(login), "github_oauth")
    method = str(claims.get("auth_method") or "bearer")
    return (str(token.subject or token.client_id or "unknown"), method)


def create_mcp_server(
    settings: Settings,
    *,
    t3_client: T3Client | None = None,
    audit_logger: AuditLogger | None = None,
) -> FastMCP:
    policy = ScopePolicy(
        allowed_root=settings.allowed_root,
        deny_patterns=settings.deny_patterns,
        deny_providers=settings.deny_providers,
        allowed_providers=settings.allowed_providers,
        default_provider=settings.default_provider,
        default_model=settings.default_model,
        max_message_bytes=settings.max_message_bytes,
    )
    client = t3_client or T3Client(
        t3_home=settings.t3_home,
        t3_bin=settings.t3_bin,
        timeout_seconds=settings.cli_timeout_seconds,
    )
    audit = audit_logger or AuditLogger(settings.state_dir)
    auth = build_auth_provider(settings)

    mcp = FastMCP(
        name="t3-dispatcher",
        instructions=SERVER_INSTRUCTIONS,
        auth=auth,
    )

    def _require_allowed_project(project_id: str) -> dict[str, Any]:
        project = client.find_project_by_id(project_id, include_archived=True)
        if project is None:
            raise PolicyError(f"Unknown projectId: {project_id}")
        policy.assert_project_allowed(project.workspace_root, title=project.title)
        return project.to_dict()

    def _record_post_mutation_audit(
        *,
        tool: str,
        actor: str,
        auth_method: str,
        duration_ms: int,
        project_id: str | None = None,
        thread_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        message: str | None = None,
    ) -> None:
        try:
            audit.record(
                tool=tool,
                actor=actor,
                auth_method=auth_method,
                project_id=project_id,
                thread_id=thread_id,
                provider=provider,
                model=model,
                decision="allow",
                message=message,
                duration_ms=duration_ms,
            )
        except Exception as audit_exc:
            raise AuditPostExecutionError(
                tool=tool,
                audit_error=audit_exc,
                project_id=project_id,
                thread_id=thread_id,
            ) from audit_exc

    @mcp.tool()
    def t3_list_projects(include_archived: bool = False) -> dict[str, Any]:
        """List all T3 Code projects inside the allowed workspace root."""
        t0 = time.monotonic()
        actor, auth_method = _current_actor()
        try:
            projects = [
                p.to_dict()
                for p in client.list_projects(include_archived=include_archived)
                if policy.is_project_allowed(p.workspace_root, title=p.title)
            ]
            audit.record(
                tool="t3_list_projects",
                actor=actor,
                auth_method=auth_method,
                decision="allow",
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            return {
                "allowedRoot": str(settings.allowed_root),
                "projects": projects,
            }
        except Exception as exc:
            audit.record(
                tool="t3_list_projects",
                actor=actor,
                auth_method=auth_method,
                decision="error",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise

    @mcp.tool()
    async def t3_create_project(
        path: str,
        title: str | None = None,
        create_directory: bool = True,
    ) -> dict[str, Any]:
        """Create (optional) and register a new T3 Code project inside the allowed workspace root.

        Args:
            path: Relative name/subpath under the allowed root, or an absolute path inside it.
            title: Optional display title for the project.
            create_directory: Create the directory on disk if it does not exist yet.
        """
        t0 = time.monotonic()
        actor, auth_method = _current_actor()
        audit.ensure_ready()
        try:
            resolved = policy.resolve_new_project_path(path, title=title or "")
            project = await client.create_project(
                resolved,
                title=title,
                create_directory=create_directory,
            )
        except PolicyError as exc:
            audit.record(
                tool="t3_create_project",
                actor=actor,
                auth_method=auth_method,
                decision="deny",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise
        except Exception as exc:
            audit.record(
                tool="t3_create_project",
                actor=actor,
                auth_method=auth_method,
                decision="error",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise

        _record_post_mutation_audit(
            tool="t3_create_project",
            actor=actor,
            auth_method=auth_method,
            project_id=project.get("projectId") if isinstance(project, dict) else None,
            duration_ms=int((time.monotonic() - t0) * 1000),
        )
        return project

    @mcp.tool()
    async def t3_list_threads(
        project_id: str,
        limit: int = 20,
    ) -> dict[str, Any]:
        """List recent threads for an allowed T3 Code project, newest first."""
        t0 = time.monotonic()
        actor, auth_method = _current_actor()
        try:
            _require_allowed_project(project_id)
            clamped_limit = max(1, min(limit, 50))
            threads = await client.list_threads(project_id, limit=clamped_limit)
            audit.record(
                tool="t3_list_threads",
                actor=actor,
                auth_method=auth_method,
                project_id=project_id,
                decision="allow",
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            return {"projectId": project_id, "threads": threads}
        except PolicyError as exc:
            audit.record(
                tool="t3_list_threads",
                actor=actor,
                auth_method=auth_method,
                project_id=project_id,
                decision="deny",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise
        except Exception as exc:
            audit.record(
                tool="t3_list_threads",
                actor=actor,
                auth_method=auth_method,
                project_id=project_id,
                decision="error",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise

    @mcp.tool()
    async def t3_start_thread(
        project_id: str,
        message: str,
        title: str | None = None,
        generate_title: bool = False,
        provider: str | None = None,
        model: str | None = None,
        options: list[str] | None = None,
        worktree: str | None = None,
        branch: str | None = None,
    ) -> dict[str, Any]:
        """Start a new T3 Code thread in an allowed project and return its metadata."""
        t0 = time.monotonic()
        actor, auth_method = _current_actor()
        audit.ensure_ready()
        try:
            _require_allowed_project(project_id)
            provider, model = policy.resolve_provider(provider, model, options)
            policy.validate_message(message)

            result = await client.start_thread(
                project_id,
                message,
                title=title,
                generate_title=generate_title,
                provider=provider,
                model=model,
                options=options,
                worktree=worktree,
                branch=branch,
            )
        except PolicyError as exc:
            audit.record(
                tool="t3_start_thread",
                actor=actor,
                auth_method=auth_method,
                project_id=project_id,
                provider=provider,
                model=model,
                decision="deny",
                reason=str(exc),
                message=message,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise
        except Exception as exc:
            audit.record(
                tool="t3_start_thread",
                actor=actor,
                auth_method=auth_method,
                project_id=project_id,
                provider=provider,
                model=model,
                decision="error",
                reason=str(exc),
                message=message,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise

        thread_id = (
            result.get("threadId")
            or (result.get("thread") or {}).get("threadId")
            if isinstance(result, dict)
            else None
        )
        _record_post_mutation_audit(
            tool="t3_start_thread",
            actor=actor,
            auth_method=auth_method,
            project_id=project_id,
            thread_id=thread_id,
            provider=provider,
            model=model,
            message=message,
            duration_ms=int((time.monotonic() - t0) * 1000),
        )
        return result

    @mcp.tool()
    async def t3_get_thread(
        thread_id: str,
        messages: int = 5,
    ) -> dict[str, Any]:
        """Read a thread's current status and latest messages if it belongs to an allowed project."""
        t0 = time.monotonic()
        actor, auth_method = _current_actor()
        project_id: str | None = None
        try:
            meta = await client.get_thread(thread_id, messages=0)
            thread = meta.get("thread") if isinstance(meta, dict) else None
            raw_project_id = thread.get("projectId") if isinstance(thread, dict) else None
            if not isinstance(raw_project_id, str) or not raw_project_id.strip():
                raise PolicyError("Thread does not belong to an allowed project")
            project_id = raw_project_id
            _require_allowed_project(project_id)

            if messages <= 0:
                data = meta
            else:
                data = await client.get_thread(thread_id, messages=messages)
                data_thread = data.get("thread") if isinstance(data, dict) else None
                data_project_id = (
                    data_thread.get("projectId") if isinstance(data_thread, dict) else None
                )
                if data_project_id != project_id:
                    raise PolicyError(
                        "Thread projectId changed during read; refusing to return messages"
                    )

            audit.record(
                tool="t3_get_thread",
                actor=actor,
                auth_method=auth_method,
                project_id=project_id,
                thread_id=thread_id,
                decision="allow",
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            return data
        except PolicyError as exc:
            audit.record(
                tool="t3_get_thread",
                actor=actor,
                auth_method=auth_method,
                project_id=project_id,
                thread_id=thread_id,
                decision="deny",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise
        except Exception as exc:
            audit.record(
                tool="t3_get_thread",
                actor=actor,
                auth_method=auth_method,
                project_id=project_id,
                thread_id=thread_id,
                decision="error",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise

    @mcp.tool()
    async def t3_send_message(
        thread_id: str,
        message: str,
    ) -> dict[str, Any]:
        """Send a follow-up message to an existing thread inside an allowed project."""
        t0 = time.monotonic()
        actor, auth_method = _current_actor()
        project_id: str | None = None
        thread_provider: str | None = None
        audit.ensure_ready()
        try:
            policy.validate_message(message)
            existing = await client.get_thread(thread_id, messages=0)
            thread = existing.get("thread") if isinstance(existing, dict) else None
            project_id = thread.get("projectId") if isinstance(thread, dict) else None
            if not project_id:
                raise PolicyError("Thread does not belong to an allowed project")
            _require_allowed_project(project_id)
            thread_provider = thread.get("providerInstanceId")
            thread_provider = str(thread_provider) if thread_provider else None
            policy.validate_thread_provider(thread_provider)

            result = await client.send_message(thread_id, message)
        except PolicyError as exc:
            audit.record(
                tool="t3_send_message",
                actor=actor,
                auth_method=auth_method,
                project_id=project_id,
                thread_id=thread_id,
                provider=thread_provider,
                decision="deny",
                reason=str(exc),
                message=message,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise
        except Exception as exc:
            audit.record(
                tool="t3_send_message",
                actor=actor,
                auth_method=auth_method,
                project_id=project_id,
                thread_id=thread_id,
                provider=thread_provider,
                decision="error",
                reason=str(exc),
                message=message,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise

        _record_post_mutation_audit(
            tool="t3_send_message",
            actor=actor,
            auth_method=auth_method,
            project_id=project_id,
            thread_id=thread_id,
            provider=thread_provider,
            message=message,
            duration_ms=int((time.monotonic() - t0) * 1000),
        )
        return result

    return mcp


def create_http_app(
    settings: Settings,
    *,
    t3_client: T3Client | None = None,
    audit_logger: AuditLogger | None = None,
):
    mcp = create_mcp_server(
        settings,
        t3_client=t3_client,
        audit_logger=audit_logger,
    )
    middleware = [
        Middleware(
            RegistrationGateMiddleware,
            allow_register=settings.allow_register,
        )
    ]
    app = mcp.http_app(path="/mcp", middleware=middleware)

    async def healthz(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "register_open": settings.allow_register,
            }
        )

    app.routes.insert(0, Route("/healthz", endpoint=healthz, methods=["GET"]))
    return app
