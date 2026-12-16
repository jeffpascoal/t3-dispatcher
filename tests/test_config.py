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
