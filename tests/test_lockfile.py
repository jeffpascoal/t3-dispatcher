from __future__ import annotations

import re
import shlex
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
README_PATH = REPO_ROOT / "README.md"
REQUIREMENTS_LOCK_PATH = REPO_ROOT / "requirements.lock"
REQUIREMENTS_DEV_LOCK_PATH = REPO_ROOT / "requirements-dev.lock"
REQUIREMENTS_BUILD_LOCK_PATH = REPO_ROOT / "requirements-build.lock"
SYSTEMD_EXAMPLE_PATH = REPO_ROOT / "deploy" / "systemd" / "t3-dispatcher.service.example"

_PINNED_SPEC_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9][A-Za-z0-9._+-]*)$")
_SHA256_HASH_RE = re.compile(r"^--hash=sha256:([0-9a-f]{64})$")


def _join_logical_lines(content: str) -> list[tuple[int, str]]:
    """Join backslash-continued lines, returning (start_lineno, logical_line)."""
    logical: list[tuple[int, str]] = []
    buf: list[str] = []
    start_line = 0

    for lineno, raw_line in enumerate(content.splitlines(), start=1):
        stripped = raw_line.strip()
        if not buf:
            if not stripped or stripped.startswith("#"):
                continue
            start_line = lineno
        if stripped.endswith("\\"):
            buf.append(stripped[:-1].strip())
            continue
        buf.append(stripped)
        logical.append((start_line, " ".join(part for part in buf if part)))
        buf = []

    if buf:
        raise ValueError(f"Line {start_line}: dangling backslash continuation at end of lockfile")

    return logical


def parse_and_validate_lockfile(
    content: str,
    *,
    base_dir: Path | None = None,
    _seen_files: set[Path] | None = None,
) -> dict[str, tuple[str, list[str]]]:
    """Validate pip --require-hashes lockfile content and return {canonical_name: (version, hashes)}."""
    entries: dict[str, tuple[str, list[str]]] = {}
    seen_files = set() if _seen_files is None else _seen_files

    for lineno, line in _join_logical_lines(content):
        tokens = shlex.split(line, comments=True)
        if not tokens:
            continue

        if tokens[0] in {"-r", "--requirement"}:
            if len(tokens) != 2:
                raise ValueError(f"Line {lineno}: invalid requirement include directive: {line!r}")
            if base_dir is None:
                raise ValueError(f"Line {lineno}: -r include requires base_dir")
            nested_path = (base_dir / tokens[1]).resolve()
            if nested_path in seen_files:
                raise ValueError(f"Line {lineno}: cyclic lockfile include: {nested_path}")
            seen_files.add(nested_path)
            nested_entries = parse_and_validate_lockfile(
                nested_path.read_text(encoding="utf-8"),
                base_dir=nested_path.parent,
                _seen_files=seen_files,
            )
            for pkg, value in nested_entries.items():
                if pkg in entries:
                    raise ValueError(f"Line {lineno}: duplicate package {pkg!r} from include")
                entries[pkg] = value
            continue

        spec = tokens[0]
        match = _PINNED_SPEC_RE.match(spec)
        if not match:
            raise ValueError(
                f"Line {lineno}: requirement must be pinned with exact '==': {spec!r}"
            )

        pkg_name = canonicalize_name(match.group(1))
        version = match.group(2)
        if pkg_name in entries:
            raise ValueError(f"Line {lineno}: duplicate package entry {pkg_name!r}")

        hashes: list[str] = []
        for token in tokens[1:]:
            hash_match = _SHA256_HASH_RE.match(token)
            if not hash_match:
                raise ValueError(
                    f"Line {lineno}: invalid or unsupported option/hash token {token!r} for {pkg_name}"
                )
            hashes.append(hash_match.group(1))

        if not hashes:
            raise ValueError(
                f"Line {lineno}: package {pkg_name}=={version} is missing --hash=sha256:<64 hex>"
            )

        entries[pkg_name] = (version, hashes)

    if not entries:
        raise ValueError("Lockfile contains no pinned packages")

    return entries


def validate_systemd_service(content: str) -> dict[str, str]:
    """Validate hardening and interpreter hygiene in a systemd --user unit file."""
    directives: dict[str, str] = {}
    multi_directives: dict[str, list[str]] = {}
    in_service = False
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            in_service = line == "[Service]"
            continue
        if in_service and "=" in line:
            key, val = line.split("=", 1)
            k = key.strip()
            v = val.strip()
            directives[k] = v
            multi_directives.setdefault(k, []).append(v)

    working_dir = directives.get("WorkingDirectory", "")
    if not working_dir or working_dir in {"%h", "~", "/"}:
        raise ValueError(
            f"WorkingDirectory must point to a dedicated project/runtime directory, got {working_dir!r}"
        )

    exec_start = directives.get("ExecStart", "")
    if not exec_start:
        raise ValueError("ExecStart is missing")
    exec_tokens = shlex.split(exec_start)
    has_isolated = "-I" in exec_tokens
    has_env_and_nosite = "-E" in exec_tokens and "-s" in exec_tokens
    if not (has_isolated or has_env_and_nosite):
        raise ValueError(
            f"ExecStart must enable Python interpreter hygiene (-I or -E -s), got {exec_start!r}"
        )

    unset_env: set[str] = set()
    for val in multi_directives.get("UnsetEnvironment", []):
        unset_env.update(val.split())
    if "PYTHONPATH" not in unset_env:
        raise ValueError("UnsetEnvironment must scrub PYTHONPATH")

    if directives.get("NoNewPrivileges") != "yes":
        raise ValueError("NoNewPrivileges=yes is required")
    if "PrivateTmp" in directives:
        raise ValueError(
            "PrivateTmp is a silent no-op in unprivileged systemd --user units; "
            "use RuntimeDirectory + TMPDIR instead"
        )
    if directives.get("RuntimeDirectory") != "t3-dispatcher":
        raise ValueError("RuntimeDirectory=t3-dispatcher is required")
    if directives.get("RuntimeDirectoryMode") != "0700":
        raise ValueError("RuntimeDirectoryMode=0700 is required")

    env_assignments: set[str] = set()
    for val in multi_directives.get("Environment", []):
        env_assignments.update(shlex.split(val))
    if "TMPDIR=%t/t3-dispatcher" not in env_assignments:
        raise ValueError("Environment=TMPDIR=%t/t3-dispatcher is required")

    if directives.get("UMask") != "0077":
        raise ValueError("UMask=0077 is required")
    if directives.get("LimitCORE") != "0":
        raise ValueError("LimitCORE=0 is required")

    return directives


def test_requirements_lock_is_pinned_and_hashed() -> None:
    entries = parse_and_validate_lockfile(
        REQUIREMENTS_LOCK_PATH.read_text(encoding="utf-8"),
        base_dir=REQUIREMENTS_LOCK_PATH.parent,
    )
    assert len(entries) >= 2
    for pkg, (ver, hashes) in entries.items():
        assert Version(ver) is not None, f"Invalid version for {pkg}: {ver}"
        assert len(hashes) >= 1
        assert len(hashes) == len(set(hashes)), f"Duplicate hashes for {pkg}"


def test_requirements_lock_covers_direct_runtime_dependencies() -> None:
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    direct_deps = pyproject["project"]["dependencies"]
    locked = parse_and_validate_lockfile(
        REQUIREMENTS_LOCK_PATH.read_text(encoding="utf-8"),
        base_dir=REQUIREMENTS_LOCK_PATH.parent,
    )

    for raw_dep in direct_deps:
        req = Requirement(raw_dep)
        name = canonicalize_name(req.name)
        assert name in locked, f"Direct runtime dependency {name!r} missing from requirements.lock"
        locked_ver = Version(locked[name][0])
        assert req.specifier.contains(locked_ver, prereleases=True), (
            f"Locked version {name}=={locked_ver} does not satisfy {raw_dep!r}"
        )


def test_requirements_dev_lock_covers_direct_dev_dependencies() -> None:
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    dev_deps = pyproject["project"]["optional-dependencies"]["dev"]
    locked = parse_and_validate_lockfile(
        REQUIREMENTS_DEV_LOCK_PATH.read_text(encoding="utf-8"),
        base_dir=REQUIREMENTS_DEV_LOCK_PATH.parent,
    )

    for raw_dep in dev_deps:
        req = Requirement(raw_dep)
        name = canonicalize_name(req.name)
        assert name in locked, f"Direct dev dependency {name!r} missing from requirements-dev.lock"
        locked_ver = Version(locked[name][0])
        assert req.specifier.contains(locked_ver, prereleases=True), (
            f"Locked version {name}=={locked_ver} does not satisfy {raw_dep!r}"
        )


def test_requirements_build_lock_covers_build_system_requires() -> None:
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    build_deps = pyproject["build-system"]["requires"]
    locked = parse_and_validate_lockfile(
        REQUIREMENTS_BUILD_LOCK_PATH.read_text(encoding="utf-8"),
        base_dir=REQUIREMENTS_BUILD_LOCK_PATH.parent,
    )

    assert "setuptools" in locked
    for raw_dep in build_deps:
        req = Requirement(raw_dep)
        name = canonicalize_name(req.name)
        assert name in locked, f"Build dependency {name!r} missing from requirements-build.lock"
        locked_ver = Version(locked[name][0])
        assert req.specifier.contains(locked_ver, prereleases=True), (
            f"Locked build version {name}=={locked_ver} does not satisfy {raw_dep!r}"
        )


def test_readme_documents_hashed_install_without_build_isolation() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    assert "--require-hashes -r requirements-build.lock -r requirements.lock" in readme
    assert "--require-hashes -r requirements-build.lock -r requirements-dev.lock" in readme
    assert "pip install --no-build-isolation --no-deps -e ." in readme
    # Guard against unhashed build isolation in editable install instructions.
    assert "pip install --no-deps -e ." not in readme


def test_systemd_service_example_hardening() -> None:
    directives = validate_systemd_service(SYSTEMD_EXAMPLE_PATH.read_text(encoding="utf-8"))
    assert directives["WorkingDirectory"] != "%h"
    assert "-m t3_dispatcher" in directives["ExecStart"]


@pytest.mark.parametrize(
    ("bad_content", "expected_error"),
    [
        ("uvicorn==0.55.0\n", "missing --hash=sha256"),
        ("uvicorn==0.55.0 --hash=sha256:deadbeef\n", "invalid or unsupported option/hash"),
        ("uvicorn==0.55.0 --hash=md5:" + ("a" * 32) + "\n", "invalid or unsupported option/hash"),
        (
            "uvicorn>=0.30.0 --hash=sha256:" + ("a" * 64) + "\n",
            "pinned with exact '=='",
        ),
        (
            "uvicorn --hash=sha256:" + ("a" * 64) + "\n",
            "pinned with exact '=='",
        ),
        ("-e .\n", "pinned with exact '=='"),
    ],
)
def test_lockfile_validator_rejects_unpinned_or_unhashed_lines(
    bad_content: str, expected_error: str
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        parse_and_validate_lockfile(bad_content)


_VALID_SERVICE_LINES = [
    "[Service]",
    "WorkingDirectory=%h/projetos/pessoal/t3-dispatcher",
    "ExecStart=%h/projetos/pessoal/t3-dispatcher/.venv/bin/python -I -B -m t3_dispatcher",
    "UnsetEnvironment=PYTHONPATH PYTHONSTARTUP",
    "NoNewPrivileges=yes",
    "RuntimeDirectory=t3-dispatcher",
    "RuntimeDirectoryMode=0700",
    "Environment=TMPDIR=%t/t3-dispatcher",
    "UMask=0077",
    "LimitCORE=0",
]


def _mutate_service(*, drop: str | None = None, replace: tuple[str, str] | None = None, add: str | None = None) -> str:
    lines = list(_VALID_SERVICE_LINES)
    if drop is not None:
        lines = [line for line in lines if not line.startswith(drop)]
    if replace is not None:
        prefix, new_line = replace
        lines = [new_line if line.startswith(prefix) else line for line in lines]
    if add is not None:
        lines.append(add)
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    ("bad_unit", "expected_error"),
    [
        (
            _mutate_service(replace=("WorkingDirectory=", "WorkingDirectory=%h")),
            "WorkingDirectory",
        ),
        (
            _mutate_service(replace=("ExecStart=", "ExecStart=/venv/bin/t3-dispatcher")),
            "Python interpreter hygiene",
        ),
        (
            _mutate_service(add="PrivateTmp=yes"),
            "PrivateTmp",
        ),
        (
            _mutate_service(drop="UnsetEnvironment="),
            "UnsetEnvironment must scrub PYTHONPATH",
        ),
        (
            _mutate_service(drop="NoNewPrivileges="),
            "NoNewPrivileges=yes",
        ),
        (
            _mutate_service(drop="RuntimeDirectory="),
            "RuntimeDirectory=t3-dispatcher",
        ),
        (
            _mutate_service(drop="RuntimeDirectoryMode="),
            "RuntimeDirectoryMode=0700",
        ),
        (
            _mutate_service(drop="Environment=TMPDIR="),
            "Environment=TMPDIR=%t/t3-dispatcher",
        ),
        (
            _mutate_service(drop="UMask="),
            "UMask=0077",
        ),
        (
            _mutate_service(drop="LimitCORE="),
            "LimitCORE=0",
        ),
    ],
)
def test_systemd_validator_rejects_unhardened_unit(
    bad_unit: str, expected_error: str
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        validate_systemd_service(bad_unit)
