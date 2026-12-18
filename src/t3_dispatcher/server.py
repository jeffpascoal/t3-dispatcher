from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any

from fastmcp import FastMCP
from fastmcp.server.auth import AccessToken, MultiAuth
from fastmcp.server.dependencies import get_access_token
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .audit import (
    AuditLogger,
    AuditPostExecutionError,
    contains_secret_pattern,
    is_safe_logical_client_id,
    redact_reason,
)
from .auth import (
    GITHUB_OAUTH_SOURCE_ID,
    STATIC_BEARER_SOURCE_ID,
    RegistrationGateMiddleware,
    build_auth_provider,
)
from .config import Settings
from .idempotency import (
    IdempotencyPostExecutionError,
    IdempotencyPreEffectError,
    IdempotencyStore,
    IdempotencyUncertainExecutionError,
    _redact_free_text_metadata_tokens,
    _redact_message_text,
    build_idempotency_scope,
    compute_start_thread_fingerprint,
    sanitize_start_thread_response,
    validate_idempotency_key,
)
from .policy import ClientPolicy, PolicyError, ScopePolicy
from .t3_client import (
    T3Client,
    T3ClientError,
    _validate_cli_option,
    _validate_cli_title,
    _validate_cli_token,
)

SERVER_INSTRUCTIONS = (
    "Bridge to a local T3 Code server within a configured workspace root. "
    "Use t3_list_projects to discover available projects, t3_create_project to "
    "register a new project directory under the allowed root, t3_start_thread to "
    "open a new task thread, t3_list_threads and t3_get_thread to inspect progress, "
    "and t3_send_message to send follow-up instructions to an existing thread."
)


_KNOWN_MULTIAUTH_SOURCES: frozenset[str] = frozenset(
    {GITHUB_OAUTH_SOURCE_ID, STATIC_BEARER_SOURCE_ID}
)
_MULTIAUTH_SOURCE_TO_METHOD: dict[str, str] = {
    GITHUB_OAUTH_SOURCE_ID: "github_oauth",
    STATIC_BEARER_SOURCE_ID: "bearer",
}
_AUDIT_AUTH_METHOD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", re.ASCII)
_ERR_MULTIAUTH_INVALID = "Invalid MultiAuth envelope: not authorized"
_ERR_MULTIAUTH_SOURCE = "Unrecognized MultiAuth source: not authorized"
_ERR_MULTIAUTH_BINDING = "Authentication source does not match claims: not authorized"
_ERR_AUTH_REQUIRED = "Authentication required: not authorized"
_ERR_AUTH_METHOD_UNSUPPORTED = "Authentication method is not authorized"
_IDENTITY_POLICY_ERRORS: frozenset[str] = frozenset(
    {
        _ERR_MULTIAUTH_INVALID,
        _ERR_MULTIAUTH_SOURCE,
        _ERR_MULTIAUTH_BINDING,
        _ERR_AUTH_REQUIRED,
        _ERR_AUTH_METHOD_UNSUPPORTED,
    }
)


def _audit_policy_reason(exc: PolicyError, message: str | None = None) -> str:
    raw = str(exc)
    if raw in _IDENTITY_POLICY_ERRORS:
        return raw
    return _redact_message_text(raw, message) if message is not None else raw


def _sanitize_provider_policy_error(exc: PolicyError) -> PolicyError:
    msg = str(exc)
    if msg.startswith("Provider '") and msg.endswith("' is not allowed"):
        return PolicyError("Provider is not allowed")
    if msg.startswith("Provider '") and msg.endswith("' is not in the allowed list"):
        return PolicyError("Provider is not in the allowed list")
    if msg.startswith("`provider` '") and msg.endswith("' requires `model`"):
        return PolicyError("`provider` requires `model`")
    return exc


@dataclass(frozen=True)
class ResolvedIdentity:
    actor: str
    audit_actor: str
    auth_method: str
    policy_client_id: str | None
    idempotency_client_id: str | None
    audit_client_id: str | None
    auth_source: str | None
    identity_error: str | None = None


def _is_safe_logical_client_id(value: object) -> bool:
    return is_safe_logical_client_id(value)


def _safe_audit_actor(candidate: object, *, fallback: str = "invalid-identity") -> str:
    if _is_safe_logical_client_id(candidate):
        assert isinstance(candidate, str)
        return candidate
    return fallback


def _safe_audit_auth_method(raw: object) -> str:
    if isinstance(raw, str):
        stripped = raw.strip()
        if (
            _AUDIT_AUTH_METHOD_RE.fullmatch(stripped) is not None
            and not contains_secret_pattern(stripped)
        ):
            return stripped
    return "invalid_auth_method"


def _parse_multiauth_envelope(
    token: AccessToken,
) -> tuple[str, str] | tuple[None, str]:
    orig = token.original_client_id
    if not _is_safe_logical_client_id(orig):
        return (None, _ERR_MULTIAUTH_INVALID)
    assert isinstance(orig, str)

    raw_qualified = token.client_id
    if not isinstance(raw_qualified, str):
        return (None, _ERR_MULTIAUTH_INVALID)
    try:
        parsed = json.loads(raw_qualified)
    except (ValueError, TypeError):
        return (None, _ERR_MULTIAUTH_INVALID)
    if not isinstance(parsed, list) or len(parsed) != 4:
        return (None, _ERR_MULTIAUTH_INVALID)

    source_id, raw_cid, raw_iss, raw_sub = parsed
    if not isinstance(source_id, str) or source_id not in _KNOWN_MULTIAUTH_SOURCES:
        return (None, _ERR_MULTIAUTH_SOURCE)
    if not isinstance(raw_cid, str) or raw_cid != orig:
        return (None, _ERR_MULTIAUTH_INVALID)

    claims = token.claims if isinstance(token.claims, dict) else {}
    issuer = claims.get("iss")
    expected_iss = str(issuer) if issuer is not None else None
    if (raw_iss is not None and not isinstance(raw_iss, str)) or raw_iss != expected_iss:
        return (None, _ERR_MULTIAUTH_INVALID)

    if (raw_sub is not None and not isinstance(raw_sub, str)) or raw_sub != token.subject:
        return (None, _ERR_MULTIAUTH_INVALID)

    canonical = json.dumps(
        [source_id, orig, expected_iss, token.subject],
        separators=(",", ":"),
    )
    if raw_qualified != canonical:
        return (None, _ERR_MULTIAUTH_INVALID)

    return (source_id, orig)


def _resolve_token_identity(
    token: AccessToken | None,
    *,
    require_auth: bool = False,
    expect_multiauth: bool | None = None,
) -> ResolvedIdentity:
    require_auth_eff = require_auth or (expect_multiauth is True)
    if token is None:
        return ResolvedIdentity(
            actor="local-unauthenticated",
            audit_actor="local-unauthenticated",
            auth_method="none",
            policy_client_id=None,
            idempotency_client_id=None,
            audit_client_id=None,
            auth_source=None,
            identity_error=_ERR_AUTH_REQUIRED if require_auth_eff else None,
        )

    claims = token.claims if isinstance(token.claims, dict) else {}
    auth_method_claim = claims.get("auth_method")
    raw_login = claims.get("login")
    valid_login: str | None = None
    if isinstance(raw_login, str):
        stripped_login = raw_login.strip()
        if stripped_login and _is_safe_logical_client_id(stripped_login):
            valid_login = stripped_login

    orig = token.original_client_id
    if expect_multiauth is False and orig is not None:
        return ResolvedIdentity(
            actor="invalid-identity",
            audit_actor="invalid-identity",
            auth_method="invalid_multiauth",
            policy_client_id=None,
            idempotency_client_id=None,
            audit_client_id=None,
            auth_source=None,
            identity_error=_ERR_MULTIAUTH_INVALID,
        )
    if expect_multiauth is True and orig is None:
        return ResolvedIdentity(
            actor="invalid-identity",
            audit_actor="invalid-identity",
            auth_method="invalid_multiauth",
            policy_client_id=None,
            idempotency_client_id=None,
            audit_client_id=None,
            auth_source=None,
            identity_error=_ERR_MULTIAUTH_INVALID,
        )

    if orig is not None:
        source_id, parsed_value = _parse_multiauth_envelope(token)
        if source_id is None:
            return ResolvedIdentity(
                actor="invalid-identity",
                audit_actor="invalid-identity",
                auth_method="invalid_multiauth",
                policy_client_id=None,
                idempotency_client_id=None,
                audit_client_id=None,
                auth_source=None,
                identity_error=parsed_value,
            )
        raw_cid = parsed_value
        expected_method = _MULTIAUTH_SOURCE_TO_METHOD[source_id]
        if expected_method == "github_oauth":
            if (
                valid_login is not None
                and auth_method_claim in (None, "", "github_oauth")
            ):
                return ResolvedIdentity(
                    actor=valid_login,
                    audit_actor=valid_login,
                    auth_method="github_oauth",
                    policy_client_id=None,
                    idempotency_client_id=token.client_id,
                    audit_client_id=raw_cid,
                    auth_source=source_id,
                    identity_error=None,
                )
            return ResolvedIdentity(
                actor="invalid-identity",
                audit_actor="invalid-identity",
                auth_method="invalid_multiauth",
                policy_client_id=None,
                idempotency_client_id=None,
                audit_client_id=None,
                auth_source=source_id,
                identity_error=_ERR_MULTIAUTH_BINDING,
            )

        if auth_method_claim == "bearer":
            actor = str(token.subject or raw_cid)
            return ResolvedIdentity(
                actor=actor,
                audit_actor=_safe_audit_actor(actor, fallback="invalid-identity"),
                auth_method="bearer",
                policy_client_id=raw_cid,
                idempotency_client_id=token.client_id,
                audit_client_id=raw_cid,
                auth_source=source_id,
                identity_error=None,
            )
        return ResolvedIdentity(
            actor="invalid-identity",
            audit_actor="invalid-identity",
            auth_method="invalid_multiauth",
            policy_client_id=None,
            idempotency_client_id=None,
            audit_client_id=None,
            auth_source=source_id,
            identity_error=_ERR_MULTIAUTH_BINDING,
        )

    raw_cid = str(token.client_id) if token.client_id is not None else ""
    safe_audit_cid = raw_cid if _is_safe_logical_client_id(raw_cid) else None

    if auth_method_claim == "bearer":
        actor = str(token.subject or token.client_id or "unknown")
        return ResolvedIdentity(
            actor=actor,
            audit_actor=_safe_audit_actor(actor, fallback="unknown"),
            auth_method="bearer",
            policy_client_id=raw_cid,
            idempotency_client_id=raw_cid,
            audit_client_id=safe_audit_cid,
            auth_source=None,
            identity_error=None,
        )

    if valid_login is not None and auth_method_claim in (None, "", "github_oauth"):
        return ResolvedIdentity(
            actor=valid_login,
            audit_actor=valid_login,
            auth_method="github_oauth",
            policy_client_id=None,
            idempotency_client_id=raw_cid,
            audit_client_id=safe_audit_cid,
            auth_source=None,
            identity_error=None,
        )

    if auth_method_claim == "github_oauth":
        actor = str(token.subject or token.client_id or "unknown")
        return ResolvedIdentity(
            actor=actor,
            audit_actor=_safe_audit_actor(actor, fallback="invalid-identity"),
            auth_method="invalid_github_oauth",
            policy_client_id=None,
            idempotency_client_id=None,
            audit_client_id=safe_audit_cid,
            auth_source=None,
            identity_error=_ERR_AUTH_METHOD_UNSUPPORTED,
        )

    if auth_method_claim in (None, ""):
        actor = str(token.subject or token.client_id or "unknown")
        return ResolvedIdentity(
            actor=actor,
            audit_actor=_safe_audit_actor(actor, fallback="unknown"),
            auth_method="bearer",
            policy_client_id=raw_cid,
            idempotency_client_id=raw_cid,
            audit_client_id=safe_audit_cid,
            auth_source=None,
            identity_error=None,
        )

    actor = str(token.subject or token.client_id or "unknown")
    return ResolvedIdentity(
        actor=actor,
        audit_actor=_safe_audit_actor(actor, fallback="invalid-identity"),
        auth_method=_safe_audit_auth_method(auth_method_claim),
        policy_client_id=None,
        idempotency_client_id=None,
        audit_client_id=safe_audit_cid,
        auth_source=None,
        identity_error=_ERR_AUTH_METHOD_UNSUPPORTED,
    )


def _current_identity(
    *,
    require_auth: bool = False,
    expect_multiauth: bool | None = None,
) -> ResolvedIdentity:
    return _resolve_token_identity(
        get_access_token(),
        require_auth=require_auth,
        expect_multiauth=expect_multiauth,
    )


def _current_actor() -> tuple[str, str]:
    identity = _current_identity()
    return (identity.actor, identity.auth_method)


def _extract_thread_id(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    thread_id = payload.get("threadId")
    if not thread_id and isinstance(payload.get("thread"), dict):
        thread_id = payload["thread"].get("threadId")
    return str(thread_id) if thread_id else None


def _validate_start_thread_cli_args(
    *,
    project_id: str,
    title: str | None,
    provider: str | None,
    model: str | None,
    options: list[str] | None,
    worktree: str | None,
    branch: str | None,
) -> None:
    """Enforce the #5 CLI argument checks before audit preflight and idempotency reserve."""
    _validate_cli_token("project_id", project_id)
    _validate_cli_title(title)
    if provider is not None:
        _validate_cli_token("provider", provider)
    if model is not None:
        _validate_cli_token("model", model)
    validated_options = (
        [_validate_cli_option(opt) for opt in options]
        if options is not None
        else []
    )
    if worktree is not None:
        _validate_cli_token("worktree", worktree)
    if branch is not None:
        _validate_cli_token("branch", branch)
    if bool(provider) != bool(model):
        raise T3ClientError("`provider` and `model` must be provided together")
    if validated_options and not (provider and model):
        raise T3ClientError("`options` requires both `provider` and `model`")
    if branch and not worktree:
        raise T3ClientError("`branch` requires `worktree`")


def create_mcp_server(
    settings: Settings,
    *,
    t3_client: T3Client | None = None,
    audit_logger: AuditLogger | None = None,
    idempotency_store: IdempotencyStore | None = None,
) -> FastMCP:
    if settings.client_policies_file is not None and settings.client_policies is None:
        raise ValueError(
            "client_policies must be loaded when client_policies_file is set"
        )
    if settings.insecure_no_auth and (
        settings.client_policies_file is not None or settings.client_policies is not None
    ):
        raise ValueError(
            "T3_DISPATCHER_CLIENT_POLICIES_FILE cannot be combined with "
            "T3_DISPATCHER_INSECURE_NO_AUTH=true"
        )
    client_policies = settings.client_policies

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
    store = (
        idempotency_store
        if idempotency_store is not None
        else IdempotencyStore(settings.state_dir)
    )
    auth = build_auth_provider(settings)
    auth_required = auth is not None
    is_multiauth = isinstance(auth, MultiAuth)

    mcp = FastMCP(
        name="t3-dispatcher",
        instructions=SERVER_INSTRUCTIONS,
        auth=auth,
    )

    def _authorize_identity(identity: ResolvedIdentity) -> ClientPolicy | None:
        if identity.identity_error is not None:
            raise PolicyError(identity.identity_error)
        if client_policies is None:
            return None
        return client_policies.resolve_for_identity(
            auth_method=identity.auth_method,
            client_id=identity.policy_client_id,
        )

    def _require_allowed_project(
        project_id: str,
        *,
        client_policy: ClientPolicy | None = None,
    ) -> dict[str, Any]:
        if client_policy is not None:
            client_policy.assert_project_allowed(project_id)
        project = client.find_project_by_id(project_id, include_archived=True)
        if project is None:
            raise PolicyError("Unknown projectId")
        policy.assert_project_allowed(project.workspace_root, title=project.title)
        return project.to_dict()

    def _record_post_mutation_audit(
        *,
        tool: str,
        actor: str,
        auth_method: str,
        duration_ms: int,
        client_id: str | None = None,
        auth_source: str | None = None,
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
                client_id=client_id,
                auth_source=auth_source,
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
            ) from None

    @mcp.tool()
    def t3_list_projects(include_archived: bool = False) -> dict[str, Any]:
        """List all T3 Code projects inside the allowed workspace root."""
        t0 = time.monotonic()
        identity = _current_identity(
            require_auth=auth_required,
            expect_multiauth=is_multiauth,
        )
        try:
            client_policy = _authorize_identity(identity)
            projects = [
                p.to_dict()
                for p in client.list_projects(include_archived=include_archived)
                if policy.is_project_allowed(p.workspace_root, title=p.title)
                and (
                    client_policy is None
                    or client_policy.is_project_allowed(p.project_id)
                )
            ]
            audit.record(
                tool="t3_list_projects",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                decision="allow",
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            return {
                "allowedRoot": str(settings.allowed_root),
                "projects": projects,
            }
        except PolicyError as exc:
            audit.record(
                tool="t3_list_projects",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                decision="deny",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise
        except Exception as exc:
            audit.record(
                tool="t3_list_projects",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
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
        identity = _current_identity(
            require_auth=auth_required,
            expect_multiauth=is_multiauth,
        )
        audit.ensure_ready()
        try:
            client_policy = _authorize_identity(identity)
            if client_policy is not None:
                client_policy.assert_create_project_allowed()
            resolved = policy.resolve_new_project_path(path, title=title or "")
            project = await client.create_project(
                resolved,
                title=title,
                create_directory=create_directory,
            )
        except PolicyError as exc:
            audit.record(
                tool="t3_create_project",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                decision="deny",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise
        except Exception as exc:
            audit.record(
                tool="t3_create_project",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                decision="error",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise

        _record_post_mutation_audit(
            tool="t3_create_project",
            actor=identity.audit_actor,
            auth_method=identity.auth_method,
            client_id=identity.audit_client_id,
            auth_source=identity.auth_source,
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
        identity = _current_identity(
            require_auth=auth_required,
            expect_multiauth=is_multiauth,
        )
        audit_project_id: str | None = None
        try:
            client_policy = _authorize_identity(identity)
            _require_allowed_project(project_id, client_policy=client_policy)
            audit_project_id = project_id
            clamped_limit = max(1, min(limit, 50))
            threads = await client.list_threads(project_id, limit=clamped_limit)
            audit.record(
                tool="t3_list_threads",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                project_id=audit_project_id,
                decision="allow",
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            return {"projectId": project_id, "threads": threads}
        except PolicyError as exc:
            audit.record(
                tool="t3_list_threads",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                project_id=audit_project_id,
                decision="deny",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise
        except Exception as exc:
            audit.record(
                tool="t3_list_threads",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                project_id=audit_project_id,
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
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Start a new T3 Code thread in an allowed project and return its metadata."""
        t0 = time.monotonic()
        identity = _current_identity(
            require_auth=auth_required,
            expect_multiauth=is_multiauth,
        )
        audit_project_id: str | None = None
        audit_provider: str | None = None
        audit_model: str | None = None
        try:
            client_policy = _authorize_identity(identity)
            _validate_cli_token("project_id", project_id)
            _require_allowed_project(project_id, client_policy=client_policy)
            audit_project_id = project_id
            try:
                provider, model = policy.resolve_provider(provider, model, options)
            except PolicyError as exc:
                raise _sanitize_provider_policy_error(exc) from None
            audit_provider, audit_model = provider, model
            policy.validate_message(message)
            _validate_start_thread_cli_args(
                project_id=project_id,
                title=title,
                provider=provider,
                model=model,
                options=options,
                worktree=worktree,
                branch=branch,
            )
            validated_key = (
                validate_idempotency_key(idempotency_key)
                if idempotency_key is not None
                else None
            )
        except PolicyError as exc:
            try:
                audit.record(
                    tool="t3_start_thread",
                    actor=identity.audit_actor,
                    auth_method=identity.auth_method,
                    client_id=identity.audit_client_id,
                    auth_source=identity.auth_source,
                    project_id=audit_project_id,
                    provider=audit_provider,
                    model=audit_model,
                    decision="deny",
                    reason=_audit_policy_reason(exc, message),
                    message=message,
                    duration_ms=int((time.monotonic() - t0) * 1000),
                )
            except Exception:
                pass
            raise
        except Exception as exc:
            safe_reason = _redact_message_text(
                redact_reason(str(exc)),
                message,
                allow_short_substrings=True,
            )
            try:
                audit.record(
                    tool="t3_start_thread",
                    actor=identity.audit_actor,
                    auth_method=identity.auth_method,
                    client_id=identity.audit_client_id,
                    auth_source=identity.auth_source,
                    project_id=audit_project_id,
                    provider=audit_provider,
                    model=audit_model,
                    decision="error",
                    reason=safe_reason,
                    message=message,
                    duration_ms=int((time.monotonic() - t0) * 1000),
                )
            except Exception:
                pass
            has_unmasked_chain = exc.__cause__ is not None or (
                exc.__context__ is not None and not exc.__suppress_context__
            )
            if safe_reason != str(exc) or has_unmasked_chain:
                raise RuntimeError(safe_reason) from None
            raise

        audit.ensure_ready()
        replayed = False
        try:
            if validated_key is None:
                raw_result = await client.start_thread(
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
                result = (
                    _redact_free_text_metadata_tokens(raw_result, message=message)
                    if isinstance(raw_result, dict)
                    else raw_result
                )
            else:
                scope_key = build_idempotency_scope(
                    client_id=identity.idempotency_client_id,
                    actor=identity.actor,
                )
                fingerprint = compute_start_thread_fingerprint(
                    project_id=project_id,
                    message=message,
                    title=title,
                    generate_title=generate_title,
                    provider=provider,
                    model=model,
                    options=options,
                    worktree=worktree,
                    branch=branch,
                )
                async with store.key_lock(scope_key, validated_key):
                    reservation = store.reserve(
                        scope_key,
                        validated_key,
                        project_id,
                        fingerprint,
                    )
                    if reservation.status == "replayed":
                        assert reservation.response is not None
                        result = _redact_free_text_metadata_tokens(
                            reservation.response,
                            message=message,
                        )
                        replayed = True
                    else:
                        assert reservation.reservation_id is not None
                        try:
                            raw_result = await client.start_thread(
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
                        except asyncio.CancelledError as start_exc:
                            current_task = asyncio.current_task()
                            if current_task is not None and current_task.cancelling() > 0:
                                raise
                            raise IdempotencyUncertainExecutionError(
                                tool="t3_start_thread",
                                idempotency_key=validated_key,
                                execution_error=start_exc,
                                project_id=project_id,
                                message=message,
                            ) from None
                        except Exception as start_exc:
                            if getattr(start_exc, "before_effect", False) is True:
                                try:
                                    store.abort(
                                        scope_key,
                                        validated_key,
                                        project_id,
                                        fingerprint,
                                        reservation_id=reservation.reservation_id,
                                    )
                                except Exception as abort_exc:
                                    safe_abort = _redact_message_text(
                                        redact_reason(str(abort_exc)),
                                        message,
                                        allow_short_substrings=True,
                                    )
                                    if getattr(abort_exc, "rollback_failed", False) is True:
                                        raise RuntimeError(
                                            "t3_start_thread failed before effect, releasing "
                                            "the in_flight idempotency reservation failed, and "
                                            "rollback also failed; on-disk reservation state is "
                                            "uncertain and requires reconciliation: "
                                            f"{safe_abort}"
                                        ) from None
                                    raise RuntimeError(
                                        "t3_start_thread failed before effect and releasing "
                                        "the in_flight idempotency reservation failed; "
                                        "reservation remains in_flight fail-closed and "
                                        f"requires reconciliation: {safe_abort}"
                                    ) from None
                                safe_start = _redact_message_text(
                                    redact_reason(str(start_exc)),
                                    message,
                                    allow_short_substrings=True,
                                )
                                if isinstance(start_exc, PolicyError):
                                    raise PolicyError(safe_start) from None
                                raise IdempotencyPreEffectError(safe_start) from None
                            raise IdempotencyUncertainExecutionError(
                                tool="t3_start_thread",
                                idempotency_key=validated_key,
                                execution_error=start_exc,
                                project_id=project_id,
                                message=message,
                            ) from None
                        if not isinstance(raw_result, dict):
                            raise RuntimeError(
                                "t3_start_thread backend returned a non-dict result; "
                                "reservation remains in_flight fail-closed and requires reconciliation"
                            ) from None
                        sanitized_result = sanitize_start_thread_response(
                            raw_result,
                            message=message,
                        )
                        created_thread_id = _extract_thread_id(
                            sanitized_result
                        ) or _extract_thread_id(raw_result)
                        try:
                            result = store.complete(
                                scope_key,
                                validated_key,
                                project_id,
                                fingerprint,
                                sanitized_result,
                                reservation_id=reservation.reservation_id,
                            )
                        except Exception as persist_exc:
                            raise IdempotencyPostExecutionError(
                                tool="t3_start_thread",
                                idempotency_key=validated_key,
                                persistence_error=persist_exc,
                                project_id=project_id,
                                thread_id=created_thread_id,
                                message=message,
                            ) from None
        except IdempotencyPostExecutionError as exc:
            try:
                audit.record(
                    tool="t3_start_thread",
                    actor=identity.audit_actor,
                    auth_method=identity.auth_method,
                    client_id=identity.audit_client_id,
                    auth_source=identity.auth_source,
                    project_id=audit_project_id,
                    thread_id=exc.thread_id,
                    provider=audit_provider,
                    model=audit_model,
                    decision="error",
                    reason=_redact_message_text(
                        str(exc),
                        message,
                        allow_short_substrings=True,
                    ),
                    message=message,
                    duration_ms=int((time.monotonic() - t0) * 1000),
                )
            except Exception:
                pass
            raise
        except PolicyError as exc:
            audit.record(
                tool="t3_start_thread",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                project_id=audit_project_id,
                provider=audit_provider,
                model=audit_model,
                decision="deny",
                reason=_audit_policy_reason(exc, message),
                message=message,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise
        except Exception as exc:
            safe_reason = _redact_message_text(
                redact_reason(str(exc)),
                message,
                allow_short_substrings=True,
            )
            audit.record(
                tool="t3_start_thread",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                project_id=audit_project_id,
                provider=audit_provider,
                model=audit_model,
                decision="error",
                reason=safe_reason,
                message=message,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            has_unmasked_chain = exc.__cause__ is not None or (
                exc.__context__ is not None and not exc.__suppress_context__
            )
            if safe_reason != str(exc) or has_unmasked_chain:
                raise RuntimeError(safe_reason) from None
            raise

        thread_id = _extract_thread_id(result)
        if replayed:
            audit.record(
                tool="t3_start_thread",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                project_id=audit_project_id,
                thread_id=thread_id,
                provider=audit_provider,
                model=audit_model,
                decision="allow",
                reason="idempotent_replay",
                message=message,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            return result

        _record_post_mutation_audit(
            tool="t3_start_thread",
            actor=identity.audit_actor,
            auth_method=identity.auth_method,
            client_id=identity.audit_client_id,
            auth_source=identity.auth_source,
            project_id=audit_project_id,
            thread_id=thread_id,
            provider=audit_provider,
            model=audit_model,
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
        identity = _current_identity(
            require_auth=auth_required,
            expect_multiauth=is_multiauth,
        )
        audit_project_id: str | None = None
        audit_thread_id: str | None = None
        try:
            client_policy = _authorize_identity(identity)
            audit_thread_id = thread_id
            meta = await client.get_thread(thread_id, messages=0)
            thread = meta.get("thread") if isinstance(meta, dict) else None
            raw_project_id = thread.get("projectId") if isinstance(thread, dict) else None
            if not isinstance(raw_project_id, str) or not raw_project_id.strip():
                raise PolicyError("Thread does not belong to an allowed project")
            project_id = raw_project_id
            _require_allowed_project(project_id, client_policy=client_policy)
            audit_project_id = project_id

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
                _require_allowed_project(data_project_id, client_policy=client_policy)

            audit.record(
                tool="t3_get_thread",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                project_id=audit_project_id,
                thread_id=audit_thread_id,
                decision="allow",
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            return data
        except PolicyError as exc:
            audit.record(
                tool="t3_get_thread",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                project_id=audit_project_id,
                thread_id=audit_thread_id,
                decision="deny",
                reason=str(exc),
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise
        except Exception as exc:
            audit.record(
                tool="t3_get_thread",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                project_id=audit_project_id,
                thread_id=audit_thread_id,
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
        identity = _current_identity(
            require_auth=auth_required,
            expect_multiauth=is_multiauth,
        )
        audit_project_id: str | None = None
        audit_thread_id: str | None = None
        thread_provider: str | None = None
        audit.ensure_ready()
        try:
            client_policy = _authorize_identity(identity)
            audit_thread_id = thread_id
            policy.validate_message(message)
            existing = await client.get_thread(thread_id, messages=0)
            thread = existing.get("thread") if isinstance(existing, dict) else None
            project_id = thread.get("projectId") if isinstance(thread, dict) else None
            if not project_id:
                raise PolicyError("Thread does not belong to an allowed project")
            _require_allowed_project(project_id, client_policy=client_policy)
            audit_project_id = project_id
            thread_provider = thread.get("providerInstanceId")
            thread_provider = str(thread_provider) if thread_provider else None
            try:
                policy.validate_thread_provider(thread_provider)
            except PolicyError as exc:
                raise _sanitize_provider_policy_error(exc) from None

            result = await client.send_message(thread_id, message)
        except PolicyError as exc:
            audit.record(
                tool="t3_send_message",
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                project_id=audit_project_id,
                thread_id=audit_thread_id,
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
                actor=identity.audit_actor,
                auth_method=identity.auth_method,
                client_id=identity.audit_client_id,
                auth_source=identity.auth_source,
                project_id=audit_project_id,
                thread_id=audit_thread_id,
                provider=thread_provider,
                decision="error",
                reason=str(exc),
                message=message,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            raise

        _record_post_mutation_audit(
            tool="t3_send_message",
            actor=identity.audit_actor,
            auth_method=identity.auth_method,
            client_id=identity.audit_client_id,
            auth_source=identity.auth_source,
            project_id=audit_project_id,
            thread_id=audit_thread_id,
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
    idempotency_store: IdempotencyStore | None = None,
):
    mcp = create_mcp_server(
        settings,
        t3_client=t3_client,
        audit_logger=audit_logger,
        idempotency_store=idempotency_store,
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
