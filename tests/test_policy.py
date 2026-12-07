from __future__ import annotations

from pathlib import Path

import pytest

from t3_dispatcher.policy import PolicyError, ScopePolicy


def test_allows_projects_under_root_and_blocks_outside(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    inside = root / "app-a"
    inside.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()

    policy = ScopePolicy(allowed_root=root, deny_patterns=("restricted",))

    assert policy.is_project_allowed(inside, title="App A")
    assert not policy.is_project_allowed(outside, title="Other")
    assert not policy.is_project_allowed(root / "restricted-repo", title="Normal")
    assert not policy.is_project_allowed(inside, title="Restricted Project")


def test_blocks_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "secret-dir"
    outside.mkdir()
    escape = root / "link-out"
    escape.symlink_to(outside)

    policy = ScopePolicy(allowed_root=root)

    with pytest.raises(PolicyError, match="outside"):
        policy.assert_project_allowed(escape)

    with pytest.raises(PolicyError, match="outside"):
        policy.resolve_new_project_path("link-out/sub")


def test_resolve_new_project_path(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    policy = ScopePolicy(allowed_root=root, deny_patterns=("corp",))

    assert policy.resolve_new_project_path("new-service") == (root / "new-service").resolve()
    assert policy.resolve_new_project_path(str(root / "nested" / "pkg")) == (
        root / "nested" / "pkg"
    ).resolve()

    with pytest.raises(PolicyError, match="subdirectory"):
        policy.resolve_new_project_path(".")

    with pytest.raises(PolicyError, match="outside"):
        policy.resolve_new_project_path("../escape")

    with pytest.raises(PolicyError, match="denied"):
        policy.resolve_new_project_path("corp-tool")

    with pytest.raises(PolicyError, match="denied"):
        policy.resolve_new_project_path("clean-dir", title="Corp App")


def test_provider_and_message_validation(tmp_path: Path) -> None:
    policy = ScopePolicy(
        allowed_root=tmp_path,
        deny_providers=("restricted",),
        allowed_providers=("alpha", "beta"),
        max_message_bytes=128,
    )

    assert policy.resolve_provider("alpha", "m1") == ("alpha", "m1")

    with pytest.raises(PolicyError, match="provider is required"):
        policy.resolve_provider(None, None)

    with pytest.raises(PolicyError, match="not allowed"):
        policy.resolve_provider("restricted-prod", "m")

    with pytest.raises(PolicyError, match="allowed list"):
        policy.resolve_provider("gamma", "m")

    assert policy.validate_message("hello") == b"hello"
    with pytest.raises(PolicyError, match="empty"):
        policy.validate_message("   ")
    with pytest.raises(PolicyError, match="maximum size"):
        policy.validate_message("x" * 200)


def test_resolve_provider_injects_default_and_keeps_case(tmp_path: Path) -> None:
    policy = ScopePolicy(
        allowed_root=tmp_path,
        allowed_providers=("claudeagent_team",),
        default_provider="claudeAgent_team",
        default_model="opus",
    )
    assert policy.resolve_provider(None, None) == ("claudeAgent_team", "opus")
    assert policy.resolve_provider("  ", None) == ("claudeAgent_team", "opus")
    # The default provider in any case gets the canonical id; the model is never filled in.
    assert policy.resolve_provider("claudeagent_team", "sonnet") == ("claudeAgent_team", "sonnet")
    with pytest.raises(PolicyError, match="requires `model`"):
        policy.resolve_provider("CLAUDEAGENT_TEAM", None)
    with pytest.raises(PolicyError, match="requires `provider`"):
        policy.resolve_provider(None, "sonnet")
    # Options never ride on a default pair the caller did not choose.
    with pytest.raises(PolicyError, match="`options` requires"):
        policy.resolve_provider(None, None, ["effort=high"])
    with pytest.raises(PolicyError, match="`options` requires"):
        policy.resolve_provider("claudeAgent_team", None, ["effort=high"])
    assert policy.resolve_provider("claudeAgent_team", "opus", ["effort=high"]) == (
        "claudeAgent_team",
        "opus",
    )


def test_resolve_provider_requires_model_for_non_default(tmp_path: Path) -> None:
    policy = ScopePolicy(
        allowed_root=tmp_path,
        allowed_providers=("team", "other"),
        default_provider="team",
        default_model="opus",
    )
    with pytest.raises(PolicyError, match="requires `model`"):
        policy.resolve_provider("other", None)
    assert policy.resolve_provider("other", "m") == ("other", "m")


def test_resolve_provider_legacy_without_allowlist(tmp_path: Path) -> None:
    policy = ScopePolicy(allowed_root=tmp_path, deny_providers=("codex",))
    assert policy.resolve_provider(None, None) == (None, None)
    with pytest.raises(PolicyError, match="requires `provider`"):
        policy.resolve_provider(None, "gpt")
    with pytest.raises(PolicyError, match="not allowed"):
        policy.resolve_provider("codex_main", "gpt")


def test_validate_thread_provider(tmp_path: Path) -> None:
    strict = ScopePolicy(
        allowed_root=tmp_path,
        deny_providers=("codex",),
        allowed_providers=("team",),
    )
    strict.validate_thread_provider("Team")
    with pytest.raises(PolicyError, match="allowed list"):
        strict.validate_thread_provider("personal")
    with pytest.raises(PolicyError, match="not allowed"):
        strict.validate_thread_provider("codex_main")
    with pytest.raises(PolicyError, match="unknown"):
        strict.validate_thread_provider(None)

    legacy = ScopePolicy(allowed_root=tmp_path, deny_providers=("codex",))
    legacy.validate_thread_provider(None)
    legacy.validate_thread_provider("anything")
    with pytest.raises(PolicyError, match="not allowed"):
        legacy.validate_thread_provider("codex_main")
