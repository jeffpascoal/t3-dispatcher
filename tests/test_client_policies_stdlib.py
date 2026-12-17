from __future__ import annotations

import errno
import json
import os
import signal
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from t3_dispatcher.audit import AuditLogger
from t3_dispatcher.policy import (
    CLIENT_POLICIES_SCHEMA_VERSION,
    MAX_CLIENT_ID_LEN,
    MAX_PROJECT_ID_LEN,
    ClientPolicy,
    ClientPolicyRegistry,
    PolicyError,
    ScopePolicy,
    load_client_policies_file,
)


def _write_policy_file(path: Path, data: object, *, mode: int = 0o600) -> Path:
    raw = data if isinstance(data, (bytes, bytearray)) else (
        data.encode("utf-8") if isinstance(data, str) else json.dumps(data).encode("utf-8")
    )
    path.write_bytes(raw)
    os.chmod(path, mode)
    return path


class TestClientPolicyModels(unittest.TestCase):
    def test_client_policy_defaults_immutability_and_checks(self) -> None:
        cp = ClientPolicy(allowed_project_ids=frozenset({"proj-a", "proj-b"}))
        self.assertFalse(cp.allow_create_project)
        self.assertTrue(cp.is_project_allowed("proj-a"))
        self.assertFalse(cp.is_project_allowed("proj-c"))
        self.assertFalse(cp.is_project_allowed("PROJ-A"))

        cp.assert_project_allowed("proj-a")
        with self.assertRaises(PolicyError) as ctx:
            cp.assert_project_allowed("proj-secret-other")
        err_msg = str(ctx.exception)
        self.assertNotIn("proj-a", err_msg)
        self.assertNotIn("proj-b", err_msg)
        self.assertNotIn("proj-secret-other", err_msg)

        with self.assertRaises(PolicyError):
            cp.assert_create_project_allowed()

        with self.assertRaises(Exception):
            cp.allow_create_project = True  # type: ignore[misc]

        cp_create = ClientPolicy(
            allowed_project_ids=frozenset(),
            allow_create_project=True,
        )
        cp_create.assert_create_project_allowed()
        self.assertFalse(cp_create.is_project_allowed("proj-a"))

    def test_client_policy_rejects_non_bool_allow_create_project(self) -> None:
        for bad in (0, 1, "false", None):
            with self.assertRaises(ValueError):
                ClientPolicy(
                    allowed_project_ids=frozenset(),
                    allow_create_project=bad,  # type: ignore[arg-type]
                )

    def test_registry_resolve_for_identity_and_immutability(self) -> None:
        source = {
            "aquiles": ClientPolicy(
                allowed_project_ids=frozenset({"proj-bruno"}),
                allow_create_project=False,
            )
        }
        registry = ClientPolicyRegistry(clients=source)
        # Mutating caller dict must not affect registry.
        source["injected"] = ClientPolicy(
            allowed_project_ids=frozenset({"proj-x"}), allow_create_project=True
        )
        self.assertNotIn("injected", registry.clients)
        with self.assertRaises(TypeError):
            registry.clients["other"] = ClientPolicy(allowed_project_ids=frozenset())  # type: ignore[index]

        # Listed bearer succeeds (case-sensitive).
        resolved = registry.resolve_for_identity(auth_method="bearer", client_id="aquiles")
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertEqual(resolved.allowed_project_ids, frozenset({"proj-bruno"}))

        # Case-sensitivity: "Aquiles" != "aquiles".
        with self.assertRaises(PolicyError):
            registry.resolve_for_identity(auth_method="bearer", client_id="Aquiles")

        # Unlisted / empty / None bearer fails closed.
        for cid in ("unknown-bot", "", None):
            with self.assertRaises(PolicyError) as ctx:
                registry.resolve_for_identity(auth_method="bearer", client_id=cid)
            self.assertNotIn("proj-bruno", str(ctx.exception))
            self.assertNotIn("aquiles", str(ctx.exception))

        # github_oauth keeps global ScopePolicy (returns None).
        self.assertIsNone(
            registry.resolve_for_identity(auth_method="github_oauth", client_id="any-oauth-client")
        )
        self.assertIsNone(
            registry.resolve_for_identity(auth_method="github_oauth", client_id=None)
        )

        # invalid_github_oauth, none, empty, unknown all fail closed.
        for bad_method in ("invalid_github_oauth", "none", "", "custom_jwt", "GITHUB_OAUTH"):
            with self.assertRaises(PolicyError):
                registry.resolve_for_identity(auth_method=bad_method, client_id="aquiles")

    def test_intersection_with_scope_policy_never_widens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "allowed"
            root.mkdir()
            inside_ok = root / "bruno-app"
            inside_ok.mkdir()
            inside_denied = root / "corp-secret"
            inside_denied.mkdir()
            outside = Path(tmp) / "outside-app"
            outside.mkdir()

            scope = ScopePolicy(allowed_root=root, deny_patterns=("corp",))
            client_policy = ClientPolicy(
                allowed_project_ids=frozenset({"p-ok", "p-denied", "p-outside"})
            )

            self.assertTrue(
                scope.is_project_allowed(inside_ok) and client_policy.is_project_allowed("p-ok")
            )
            self.assertFalse(
                scope.is_project_allowed(inside_denied)
                and client_policy.is_project_allowed("p-denied")
            )
            self.assertFalse(
                scope.is_project_allowed(outside) and client_policy.is_project_allowed("p-outside")
            )


class TestLoadClientPoliciesFile(unittest.TestCase):
    def test_loads_valid_0600_and_0400_and_empty_clients_and_projects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            payload = {
                "version": CLIENT_POLICIES_SCHEMA_VERSION,
                "clients": {
                    "aquiles": {
                        "allowed_project_ids": ["proj-bruno", "proj-shared"],
                    },
                    "Aquiles": {
                        "allowed_project_ids": [],
                        "allow_create_project": True,
                    },
                },
            }
            p600 = _write_policy_file(base / "policies600.json", payload, mode=0o600)
            reg600 = load_client_policies_file(str(p600))
            aq = reg600.resolve_for_identity(auth_method="bearer", client_id="aquiles")
            assert aq is not None
            self.assertEqual(aq.allowed_project_ids, frozenset({"proj-bruno", "proj-shared"}))
            self.assertFalse(aq.allow_create_project)

            aq_upper = reg600.resolve_for_identity(auth_method="bearer", client_id="Aquiles")
            assert aq_upper is not None
            self.assertEqual(aq_upper.allowed_project_ids, frozenset())
            self.assertTrue(aq_upper.allow_create_project)

            p400 = _write_policy_file(
                base / "policies400.json",
                {"version": 1, "clients": {}},
                mode=0o400,
            )
            try:
                reg400 = load_client_policies_file(p400)
                self.assertEqual(len(reg400.clients), 0)
            finally:
                os.chmod(p400, 0o600)

    def test_trailing_space_literal_preserved_no_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _write_policy_file(
                base / "policies.json",
                {"version": 1, "clients": {"stripped": {"allowed_project_ids": ["p1"]}}},
                mode=0o600,
            )
            missing_spaced = base / "policies.json "
            with self.assertRaises(FileNotFoundError):
                load_client_policies_file(str(missing_spaced))

            spaced = _write_policy_file(
                missing_spaced,
                {"version": 1, "clients": {"spaced": {"allowed_project_ids": ["p2"]}}},
                mode=0o600,
            )
            reg = load_client_policies_file(str(spaced))
            self.assertIn("spaced", reg.clients)
            self.assertNotIn("stripped", reg.clients)

    def test_rejects_empty_whitespace_and_invalid_path_names(self) -> None:
        for bad in ("", "   ", "\t\n"):
            with self.assertRaises(ValueError):
                load_client_policies_file(bad)

        for bad_name in ("/", ".", ".."):
            with self.assertRaises(PermissionError):
                load_client_policies_file(bad_name)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PermissionError):
                load_client_policies_file(f"{tmp}/..")

    def test_rejects_missing_file_and_missing_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_client_policies_file(Path(tmp) / "missing.json")
            with self.assertRaises(FileNotFoundError):
                load_client_policies_file(Path(tmp) / "no-such-dir" / "policies.json")

    def test_rejects_symlink_file_and_symlink_immediate_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            real_dir = base / "real"
            real_dir.mkdir(mode=0o700)
            real_file = _write_policy_file(
                real_dir / "policies.json",
                {"version": 1, "clients": {}},
                mode=0o600,
            )

            file_link = real_dir / "link.json"
            os.symlink(real_file, file_link)
            with self.assertRaises(PermissionError):
                load_client_policies_file(file_link)

            parent_link = base / "dir-link"
            os.symlink(real_dir, parent_link)
            with self.assertRaises(PermissionError):
                load_client_policies_file(parent_link / "policies.json")

    def test_rejects_directory_fifo_and_hard_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            dir_target = base / "adir"
            dir_target.mkdir(mode=0o700)
            with self.assertRaises(PermissionError):
                load_client_policies_file(dir_target)

            fifo = base / "policies.fifo"
            os.mkfifo(fifo, 0o600)
            os.chmod(fifo, 0o600)

            def _timeout_handler(signum: int, frame: object) -> None:
                raise TimeoutError("FIFO open blocked")

            prev = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(2)
            started = time.monotonic()
            try:
                with self.assertRaises(PermissionError):
                    load_client_policies_file(fifo)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev)
            self.assertLess(time.monotonic() - started, 1.0)

            orig = _write_policy_file(
                base / "orig.json",
                {"version": 1, "clients": {}},
                mode=0o600,
            )
            hl = base / "hardlink.json"
            os.link(orig, hl)
            with self.assertRaises(PermissionError):
                load_client_policies_file(hl)

    def test_rejects_wrong_owner_and_forbidden_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = _write_policy_file(
                base / "policies.json",
                {"version": 1, "clients": {}},
                mode=0o600,
            )

            real_uid = os.stat(path).st_uid
            with mock.patch("t3_dispatcher.policy.os.geteuid", return_value=real_uid + 1):
                with self.assertRaises(PermissionError):
                    load_client_policies_file(path)

            for bad_mode in (0o000, 0o200, 0o644, 0o640, 0o604, 0o700):
                os.chmod(path, bad_mode)
                try:
                    with self.assertRaises(PermissionError, msg=f"mode {oct(bad_mode)}"):
                        load_client_policies_file(path)
                finally:
                    os.chmod(path, 0o600)

            # Explicitly exercise fstat mode guard for 0o000, 0o200, and special bits
            # (even when running non-root where open() itself would fail EACCES).
            real_fstat = os.fstat
            for synthetic_mode in (
                stat.S_IFREG | 0o000,
                stat.S_IFREG | 0o200,
                stat.S_IFREG | 0o4600,
                stat.S_IFREG | 0o2600,
                stat.S_IFREG | 0o1600,
            ):
                def _fake_fstat(fd: int, _mode: int = synthetic_mode) -> os.stat_result:
                    st = real_fstat(fd)
                    if stat.S_ISREG(st.st_mode):
                        return os.stat_result((_mode, *st[1:]))
                    return st

                with mock.patch("t3_dispatcher.policy.os.fstat", side_effect=_fake_fstat):
                    with self.assertRaises(PermissionError, msg=f"synthetic {oct(synthetic_mode)}"):
                        load_client_policies_file(path)

    def test_parent_toctou_swap_and_safe_close_under_eio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = _write_policy_file(
                base / "policies.json",
                {"version": 1, "clients": {}},
                mode=0o600,
            )
            real_fstat = os.fstat
            dir_fstat_calls = 0

            def _swapped_dir_fstat(fd: int) -> os.stat_result:
                nonlocal dir_fstat_calls
                st = real_fstat(fd)
                if stat.S_ISDIR(st.st_mode):
                    dir_fstat_calls += 1
                    if dir_fstat_calls == 2:
                        return os.stat_result((st.st_mode, st.st_ino + 999999, *st[2:]))
                return st

            with mock.patch("t3_dispatcher.policy.os.fstat", side_effect=_swapped_dir_fstat):
                with self.assertRaises(PermissionError):
                    load_client_policies_file(path)

            # Simulate EIO on closing probe_fd: must NOT double-close probe_fd and MUST close dir_fd.
            real_close = os.close
            closed_fds: list[int] = []
            first_close_failed = False

            def _eio_first_close(fd: int) -> None:
                nonlocal first_close_failed
                closed_fds.append(fd)
                real_close(fd)
                if not first_close_failed:
                    first_close_failed = True
                    raise OSError(errno.EIO, "simulated close EIO")

            with mock.patch("t3_dispatcher.policy.os.close", side_effect=_eio_first_close):
                with self.assertRaises(OSError) as ctx:
                    load_client_policies_file(path)
                self.assertEqual(ctx.exception.errno, errno.EIO)
            # Both probe_fd and dir_fd were closed exactly once (no double close, no leak).
            self.assertEqual(len(closed_fds), 2)
            self.assertEqual(len(set(closed_fds)), 2)

    def test_rejects_oversized_invalid_utf8_malformed_duplicate_keys_and_constants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # Exact 65_536 bytes accepted (valid JSON version 1 padded with JSON whitespace).
            core = b'{"version":1,"clients":{}}'
            exact_bytes = core + b" " * (65_536 - len(core))
            self.assertEqual(len(exact_bytes), 65_536)
            exact = _write_policy_file(base / "exact.json", exact_bytes, mode=0o600)
            self.assertEqual(len(load_client_policies_file(exact).clients), 0)

            # Exact 65_537 bytes rejected (valid JSON version 1 padded with JSON whitespace).
            oversized_bytes = core + b" " * (65_537 - len(core))
            self.assertEqual(len(oversized_bytes), 65_537)
            oversized = _write_policy_file(base / "big.json", oversized_bytes, mode=0o600)
            with self.assertRaisesRegex(ValueError, r"exceeds maximum size"):
                load_client_policies_file(oversized)

            # Read-time size check even if fstat reported <= 65_536 bytes and payload is valid JSON of 65_537 bytes.
            real_fstat = os.fstat

            def _small_fstat(fd: int) -> os.stat_result:
                st = real_fstat(fd)
                if stat.S_ISREG(st.st_mode):
                    items = list(st)
                    items[6] = 65_536  # st_size <= 65_536
                    return os.stat_result(items)
                return st

            with mock.patch("t3_dispatcher.policy.os.fstat", side_effect=_small_fstat):
                with self.assertRaisesRegex(ValueError, r"exceeds maximum size"):
                    load_client_policies_file(oversized)

            # Invalid UTF-8.
            bad_utf8 = _write_policy_file(base / "badutf8.json", b"\xff\xfe", mode=0o600)
            with self.assertRaises(ValueError):
                load_client_policies_file(bad_utf8)

            # Malformed JSON.
            bad_json = _write_policy_file(base / "malformed.json", "{not-json", mode=0o600)
            with self.assertRaises(ValueError):
                load_client_policies_file(bad_json)

            # Duplicate keys at top level, clients level, and client object level.
            for raw_dup in (
                '{"version": 1, "version": 1, "clients": {}}',
                '{"version": 1, "clients": {"a": {"allowed_project_ids": []}, "a": {"allowed_project_ids": ["p1"]}}}',
                '{"version": 1, "clients": {"a": {"allowed_project_ids": [], "allowed_project_ids": ["p1"]}}}',
            ):
                p = _write_policy_file(base / "dup.json", raw_dup, mode=0o600)
                with self.assertRaises(ValueError):
                    load_client_policies_file(p)

            # JSON constants NaN / Infinity / -Infinity inside a payload with valid version == 1.
            for const in ("NaN", "Infinity", "-Infinity"):
                p = _write_policy_file(
                    base / "const.json",
                    f'{{"version": 1, "clients": {{"bot": {{"allowed_project_ids": [{const}]}}}}}}',
                    mode=0o600,
                )
                with self.assertRaisesRegex(ValueError, r"Invalid JSON constant"):
                    load_client_policies_file(p)

    def test_strict_schema_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            invalid_payloads: list[object] = [
                [],
                "not-an-object",
                {"clients": {}},
                {"version": 2, "clients": {}},
                {"version": 0, "clients": {}},
                {"version": "1", "clients": {}},
                {"version": True, "clients": {}},
                {"version": 1.0, "clients": {}},
                {"version": 1},
                {"version": 1, "clients": {}, "extra": 1},
                {"version": 1, "clients": []},
                {"version": 1, "clients": None},
                # Invalid client_id values.
                {"version": 1, "clients": {"": {"allowed_project_ids": []}}},
                {"version": 1, "clients": {"   ": {"allowed_project_ids": []}}},
                {"version": 1, "clients": {"bad id": {"allowed_project_ids": []}}},
                {"version": 1, "clients": {"bad\nid": {"allowed_project_ids": []}}},
                {"version": 1, "clients": {"bad\x7fid": {"allowed_project_ids": []}}},
                {"version": 1, "clients": {"bad\u0080id": {"allowed_project_ids": []}}},
                {"version": 1, "clients": {"bad\u009fid": {"allowed_project_ids": []}}},
                {"version": 1, "clients": {"a:b": {"allowed_project_ids": []}}},
                {"version": 1, "clients": {"#comment": {"allowed_project_ids": []}}},
                {"version": 1, "clients": {"a" * (MAX_CLIENT_ID_LEN + 1): {"allowed_project_ids": []}}},
                # Invalid client entry structure.
                {"version": 1, "clients": {"bot": []}},
                {"version": 1, "clients": {"bot": {}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": [], "unknown": True}}},
                # Invalid allowed_project_ids.
                {"version": 1, "clients": {"bot": {"allowed_project_ids": "p1"}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": [123]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": [""]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["p 1"]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["p\x01"]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["p\u0080"]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["p\u009f"]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["-flag"]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["*"]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["proj-*"]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["proj-?"]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["a/b"]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["a\\b"]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["p" * (MAX_PROJECT_ID_LEN + 1)]}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": ["p1", "p1"]}}},
                # Invalid allow_create_project.
                {"version": 1, "clients": {"bot": {"allowed_project_ids": [], "allow_create_project": 0}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": [], "allow_create_project": 1}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": [], "allow_create_project": "false"}}},
                {"version": 1, "clients": {"bot": {"allowed_project_ids": [], "allow_create_project": None}}},
            ]
            for idx, payload in enumerate(invalid_payloads):
                p = _write_policy_file(base / f"bad-{idx}.json", payload, mode=0o600)
                with self.assertRaises(ValueError, msg=f"payload #{idx}: {payload!r}"):
                    load_client_policies_file(p)

            # C1 control characters (U+0080 and U+009F) fail specifically on control-char check.
            for ch in ("\u0080", "\u009f"):
                p_cid = _write_policy_file(
                    base / f"c1-cid-{ord(ch):x}.json",
                    {"version": 1, "clients": {f"bot{ch}id": {"allowed_project_ids": []}}},
                    mode=0o600,
                )
                with self.assertRaisesRegex(ValueError, r"control characters"):
                    load_client_policies_file(p_cid)

                p_pid = _write_policy_file(
                    base / f"c1-pid-{ord(ch):x}.json",
                    {"version": 1, "clients": {"bot": {"allowed_project_ids": [f"proj{ch}id"]}}},
                    mode=0o600,
                )
                with self.assertRaisesRegex(ValueError, r"control characters"):
                    load_client_policies_file(p_pid)

            # Max lengths accepted.
            valid_max = _write_policy_file(
                base / "valid-max.json",
                {
                    "version": 1,
                    "clients": {
                        "c" * MAX_CLIENT_ID_LEN: {
                            "allowed_project_ids": ["p" * MAX_PROJECT_ID_LEN],
                            "allow_create_project": False,
                        }
                    },
                },
                mode=0o600,
            )
            reg = load_client_policies_file(valid_max)
            self.assertIn("c" * MAX_CLIENT_ID_LEN, reg.clients)


class TestAuditLoggerClientIdStdlib(unittest.TestCase):
    def test_record_includes_client_id_only_when_not_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit = AuditLogger(Path(tmp) / "state")
            without_id = audit.record(
                tool="t3_list_projects",
                actor="local-unauthenticated",
                auth_method="none",
                decision="allow",
                duration_ms=1,
            )
            self.assertNotIn("client_id", without_id)

            with_id = audit.record(
                tool="t3_list_projects",
                actor="aquiles",
                auth_method="bearer",
                client_id="aquiles",
                decision="allow",
                duration_ms=2,
            )
            self.assertEqual(with_id["client_id"], "aquiles")

            lines = [
                json.loads(line)
                for line in audit.path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(lines), 2)
            self.assertNotIn("client_id", lines[0])
            self.assertEqual(lines[1]["client_id"], "aquiles")


if __name__ == "__main__":
    unittest.main()
