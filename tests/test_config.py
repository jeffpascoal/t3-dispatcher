from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import pytest

from t3_dispatcher.config import Settings


def _write_env_file(path: Path, content: str, mode: int = 0o600) -> Path:
    path.write_text(content, encoding="utf-8")
    os.chmod(path, mode)
    return path


def test_env_file_valid_0600_loads_and_env_overrides(tmp_path: Path) -> None:
    allowed_root = tmp_path / "root"
    env_file = _write_env_file(
        tmp_path / "dispatcher.env",
        "\n".join(
            [
                f"T3_DISPATCHER_ALLOWED_ROOT={allowed_root}",
                "T3_DISPATCHER_INSECURE_NO_AUTH=true",
                "T3_DISPATCHER_PORT=4000",
                "T3_DISPATCHER_HOST=127.0.0.1",
            ]
        )
        + "\n",
    )

    settings = Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(env_file)})
    assert settings.allowed_root == allowed_root.resolve()
    assert settings.port == 4000
    assert settings.insecure_no_auth is True

    overridden = Settings.from_env(
        {
            "T3_DISPATCHER_ENV_FILE": str(env_file),
            "T3_DISPATCHER_PORT": "4001",
        }
    )
    assert overridden.port == 4001
    assert overridden.allowed_root == allowed_root.resolve()


def test_env_file_mode_0400_accepted(tmp_path: Path) -> None:
    env_file = _write_env_file(
        tmp_path / "dispatcher.env",
        "\n".join(
            [
                f"T3_DISPATCHER_ALLOWED_ROOT={tmp_path}",
                "T3_DISPATCHER_INSECURE_NO_AUTH=true",
            ]
        )
        + "\n",
        mode=0o400,
    )

    settings = Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(env_file)})
    assert settings.insecure_no_auth is True


def test_env_file_missing_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.env"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(missing)})


@pytest.mark.parametrize("mode", [0o644, 0o640])
def test_env_file_permissive_mode_rejected(tmp_path: Path, mode: int) -> None:
    env_file = _write_env_file(
        tmp_path / "dispatcher.env",
        f"T3_DISPATCHER_ALLOWED_ROOT={tmp_path}\nT3_DISPATCHER_INSECURE_NO_AUTH=true\n",
        mode=mode,
    )
    with pytest.raises(PermissionError, match="0600"):
        Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(env_file)})


def test_env_file_symlink_rejected(tmp_path: Path) -> None:
    target = _write_env_file(
        tmp_path / "real.env",
        f"T3_DISPATCHER_ALLOWED_ROOT={tmp_path}\nT3_DISPATCHER_INSECURE_NO_AUTH=true\n",
        mode=0o600,
    )
    link = tmp_path / "link.env"
    os.symlink(target, link)
    with pytest.raises(PermissionError, match="symlink"):
        Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(link)})


def test_env_file_directory_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "envdir"
    directory.mkdir(mode=0o700)
    os.chmod(directory, 0o700)
    with pytest.raises(PermissionError, match="regular file"):
        Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(directory)})


def test_env_file_fifo_rejected_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "env.fifo"
    os.mkfifo(fifo, 0o600)
    os.chmod(fifo, 0o600)

    def _timeout_handler(signum: int, frame: object) -> None:
        raise TimeoutError("Opening FIFO blocked instead of failing immediately")

    previous_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(2)
    started = time.monotonic()
    try:
        with pytest.raises(PermissionError, match="regular file"):
            Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(fifo)})
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)

    assert time.monotonic() - started < 1.0


def test_env_file_trailing_space_only_spaced_file_loads(tmp_path: Path) -> None:
    spaced = _write_env_file(
        tmp_path / "sample ",
        "\n".join(
            [
                f"T3_DISPATCHER_ALLOWED_ROOT={tmp_path}",
                "T3_DISPATCHER_INSECURE_NO_AUTH=true",
                "T3_DISPATCHER_PORT=4001",
            ]
        )
        + "\n",
    )

    settings = Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(spaced)})
    assert settings.port == 4001


def test_env_file_trailing_space_does_not_fallback_to_stripped_name(
    tmp_path: Path,
) -> None:
    _write_env_file(
        tmp_path / "sample",
        "\n".join(
            [
                f"T3_DISPATCHER_ALLOWED_ROOT={tmp_path}",
                "T3_DISPATCHER_INSECURE_NO_AUTH=true",
                "T3_DISPATCHER_PORT=4002",
            ]
        )
        + "\n",
    )
    missing_spaced = tmp_path / "sample "

    with pytest.raises(FileNotFoundError, match="does not exist"):
        Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(missing_spaced)})


def test_env_file_trailing_space_prefers_exact_path_over_stripped_sibling(
    tmp_path: Path,
) -> None:
    spaced = _write_env_file(
        tmp_path / "sample ",
        "\n".join(
            [
                f"T3_DISPATCHER_ALLOWED_ROOT={tmp_path}",
                "T3_DISPATCHER_INSECURE_NO_AUTH=true",
                "T3_DISPATCHER_PORT=4001",
            ]
        )
        + "\n",
    )
    _write_env_file(
        tmp_path / "sample",
        "\n".join(
            [
                f"T3_DISPATCHER_ALLOWED_ROOT={tmp_path}",
                "T3_DISPATCHER_INSECURE_NO_AUTH=true",
                "T3_DISPATCHER_PORT=4002",
            ]
        )
        + "\n",
    )

    settings = Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(spaced)})
    assert settings.port == 4001


@pytest.mark.parametrize("raw", ["", "   "])
def test_env_file_empty_or_whitespace_treated_as_absent(
    tmp_path: Path, raw: str
) -> None:
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
            "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
            "T3_DISPATCHER_ENV_FILE": raw,
        }
    )
    assert settings.allowed_root == tmp_path.resolve()


def _write_tokens_and_policies(
    tmp_path: Path,
    *,
    policy_name: str = "policies.json",
    policy_content: str = '{"version": 1, "clients": {"aquiles": {"allowed_project_ids": ["p-bruno"]}}}',
    policy_mode: int = 0o600,
) -> tuple[Path, Path]:
    tokens = tmp_path / "tokens.sha256"
    tokens.write_text("aquiles:" + ("a" * 64) + "\n", encoding="utf-8")
    os.chmod(tokens, 0o600)
    policies = tmp_path / policy_name
    policies.write_text(policy_content, encoding="utf-8")
    os.chmod(policies, policy_mode)
    return tokens, policies


def test_client_policies_file_unset_or_empty_is_absent(tmp_path: Path) -> None:
    tokens, _ = _write_tokens_and_policies(tmp_path)
    s_unset = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
            "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens),
        }
    )
    assert s_unset.client_policies_file is None
    assert s_unset.client_policies is None

    s_empty = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
            "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens),
            "T3_DISPATCHER_CLIENT_POLICIES_FILE": "",
        }
    )
    assert s_empty.client_policies_file is None
    assert s_empty.client_policies is None


@pytest.mark.parametrize("raw", ["   ", "\t\n"])
def test_client_policies_file_whitespace_only_rejected(
    tmp_path: Path, raw: str
) -> None:
    tokens, _ = _write_tokens_and_policies(tmp_path)
    with pytest.raises(ValueError, match="T3_DISPATCHER_CLIENT_POLICIES_FILE"):
        Settings.from_env(
            {
                "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
                "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens),
                "T3_DISPATCHER_CLIENT_POLICIES_FILE": raw,
            }
        )


@pytest.mark.parametrize("mode", [0o600, 0o400])
def test_client_policies_file_valid_loads_directly_and_via_env_file(
    tmp_path: Path, mode: int
) -> None:
    tokens, policies = _write_tokens_and_policies(tmp_path, policy_mode=mode)
    try:
        direct = Settings.from_env(
            {
                "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
                "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens),
                "T3_DISPATCHER_CLIENT_POLICIES_FILE": str(policies),
            }
        )
        assert direct.client_policies_file == policies
        assert direct.client_policies is not None
        cp = direct.client_policies.resolve_for_identity(
            auth_method="bearer", client_id="aquiles"
        )
        assert cp is not None
        assert cp.allowed_project_ids == frozenset({"p-bruno"})

        env_file = _write_env_file(
            tmp_path / "dispatcher.env",
            "\n".join(
                [
                    f"T3_DISPATCHER_ALLOWED_ROOT={tmp_path}",
                    f"T3_DISPATCHER_BEARER_TOKENS_FILE={tokens}",
                    f"T3_DISPATCHER_CLIENT_POLICIES_FILE={policies}",
                ]
            )
            + "\n",
        )
        from_env_file = Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(env_file)})
        assert from_env_file.client_policies_file == policies
        assert from_env_file.client_policies is not None
        assert "aquiles" in from_env_file.client_policies.clients
    finally:
        os.chmod(policies, 0o600)


def test_client_policies_file_preserves_trailing_space_literal(tmp_path: Path) -> None:
    tokens, _ = _write_tokens_and_policies(
        tmp_path,
        policy_name="policies.json",
        policy_content='{"version": 1, "clients": {"stripped": {"allowed_project_ids": ["p1"]}}}',
    )
    missing_spaced = tmp_path / "policies.json "
    with pytest.raises(FileNotFoundError):
        Settings.from_env(
            {
                "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
                "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens),
                "T3_DISPATCHER_CLIENT_POLICIES_FILE": str(missing_spaced),
            }
        )

    missing_spaced.write_text(
        '{"version": 1, "clients": {"spaced": {"allowed_project_ids": ["p2"]}}}',
        encoding="utf-8",
    )
    os.chmod(missing_spaced, 0o600)
    settings = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
            "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens),
            "T3_DISPATCHER_CLIENT_POLICIES_FILE": str(missing_spaced),
        }
    )
    assert settings.client_policies_file == missing_spaced
    assert settings.client_policies is not None
    assert "spaced" in settings.client_policies.clients
    assert "stripped" not in settings.client_policies.clients


def test_client_policies_file_via_env_file_quoting_and_whitespace(
    tmp_path: Path,
) -> None:
    tokens, _ = _write_tokens_and_policies(
        tmp_path,
        policy_name="policies.json",
        policy_content='{"version": 1, "clients": {"stripped": {"allowed_project_ids": ["p1"]}}}',
    )
    spaced = tmp_path / "policies.json "

    # Double-quoted trailing-space path in .env does not fall back to stripped sibling.
    env_quoted_spaced = _write_env_file(
        tmp_path / "quoted-spaced.env",
        "\n".join(
            [
                f"T3_DISPATCHER_ALLOWED_ROOT={tmp_path}",
                f"T3_DISPATCHER_BEARER_TOKENS_FILE={tokens}",
                f'T3_DISPATCHER_CLIENT_POLICIES_FILE="{spaced}"',
            ]
        )
        + "\n",
    )
    with pytest.raises(FileNotFoundError):
        Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(env_quoted_spaced)})

    spaced.write_text(
        '{"version": 1, "clients": {"spaced": {"allowed_project_ids": ["p2"]}}}',
        encoding="utf-8",
    )
    os.chmod(spaced, 0o600)
    settings_spaced = Settings.from_env(
        {"T3_DISPATCHER_ENV_FILE": str(env_quoted_spaced)}
    )
    assert settings_spaced.client_policies_file == spaced
    assert settings_spaced.client_policies is not None
    assert "spaced" in settings_spaced.client_policies.clients
    assert "stripped" not in settings_spaced.client_policies.clients

    # Double-quoted whitespace-only value in .env is preserved by python-dotenv and rejected.
    env_quoted_ws = _write_env_file(
        tmp_path / "quoted-ws.env",
        "\n".join(
            [
                f"T3_DISPATCHER_ALLOWED_ROOT={tmp_path}",
                f"T3_DISPATCHER_BEARER_TOKENS_FILE={tokens}",
                'T3_DISPATCHER_CLIENT_POLICIES_FILE="   "',
            ]
        )
        + "\n",
    )
    with pytest.raises(ValueError, match="T3_DISPATCHER_CLIENT_POLICIES_FILE"):
        Settings.from_env({"T3_DISPATCHER_ENV_FILE": str(env_quoted_ws)})

    # Unquoted whitespace-only value in .env is stripped to "" by python-dotenv (treated as unset).
    env_unquoted_ws = _write_env_file(
        tmp_path / "unquoted-ws.env",
        "\n".join(
            [
                f"T3_DISPATCHER_ALLOWED_ROOT={tmp_path}",
                f"T3_DISPATCHER_BEARER_TOKENS_FILE={tokens}",
                "T3_DISPATCHER_CLIENT_POLICIES_FILE=   ",
            ]
        )
        + "\n",
    )
    settings_unquoted_ws = Settings.from_env(
        {"T3_DISPATCHER_ENV_FILE": str(env_unquoted_ws)}
    )
    assert settings_unquoted_ws.client_policies_file is None
    assert settings_unquoted_ws.client_policies is None


def test_client_policies_file_rejected_with_insecure_no_auth_or_no_auth(
    tmp_path: Path,
) -> None:
    tokens, policies = _write_tokens_and_policies(tmp_path)

    with pytest.raises(ValueError, match="T3_DISPATCHER_INSECURE_NO_AUTH"):
        Settings.from_env(
            {
                "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
                "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
                "T3_DISPATCHER_CLIENT_POLICIES_FILE": str(policies),
            }
        )

    with pytest.raises(ValueError, match="T3_DISPATCHER_INSECURE_NO_AUTH"):
        Settings.from_env(
            {
                "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
                "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens),
                "T3_DISPATCHER_INSECURE_NO_AUTH": "true",
                "T3_DISPATCHER_CLIENT_POLICIES_FILE": str(policies),
            }
        )

    with pytest.raises(ValueError, match="No authentication configured"):
        Settings.from_env(
            {
                "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
                "T3_DISPATCHER_CLIENT_POLICIES_FILE": str(policies),
            }
        )


def test_settings_validate_rejects_client_policies_file_without_registry(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    tokens, policies = _write_tokens_and_policies(tmp_path)
    valid = Settings.from_env(
        {
            "T3_DISPATCHER_ALLOWED_ROOT": str(tmp_path),
            "T3_DISPATCHER_BEARER_TOKENS_FILE": str(tokens),
            "T3_DISPATCHER_CLIENT_POLICIES_FILE": str(policies),
        }
    )
    broken = replace(valid, client_policies=None)
    with pytest.raises(ValueError, match="client_policies"):
        broken.validate()

    insecure_with_registry = replace(
        valid, client_policies_file=None, insecure_no_auth=True
    )
    with pytest.raises(ValueError, match="T3_DISPATCHER_INSECURE_NO_AUTH"):
        insecure_with_registry.validate()
