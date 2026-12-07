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

    policy.validate_provider(None)
    policy.validate_provider("alpha")

    with pytest.raises(PolicyError, match="not allowed"):
        policy.validate_provider("restricted-prod")

    with pytest.raises(PolicyError, match="allowed list"):
        policy.validate_provider("gamma")

    assert policy.validate_message("hello") == b"hello"
    with pytest.raises(PolicyError, match="empty"):
        policy.validate_message("   ")
    with pytest.raises(PolicyError, match="maximum size"):
        policy.validate_message("x" * 200)
