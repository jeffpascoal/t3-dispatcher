"""CLI regression tests for the exit-zero bypass rule of the quality floor guard."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parents[1] / "scripts" / "quality" / "floor-guard.mjs"
WORKFLOW = ".github/workflows/ci.yml"
# Built by concatenation so this file never contains the bypass text itself.
OR = "|" + "|"


def run_guard(tmp_path: Path, added_line: str) -> tuple[int, dict]:
    diff = tmp_path / "change.diff"
    diff.write_text(
        f"diff --git a/{WORKFLOW} b/{WORKFLOW}\n"
        f"--- a/{WORKFLOW}\n"
        f"+++ b/{WORKFLOW}\n"
        "@@ -0,0 +1 @@\n"
        f"+{added_line}\n",
        encoding="utf-8",
    )
    # The timeout kills a hung CLI; it is not a performance budget.
    result = subprocess.run(
        ["node", str(GUARD), "--diff", str(diff), "--json"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.stdout, result.stderr
    return result.returncode, json.loads(result.stdout)


def test_long_whitespace_run_finishes_without_findings(tmp_path: Path) -> None:
    code, report = run_guard(tmp_path, f"run: x {OR}" + " " * 160_000 + "x")

    assert code == 0
    assert report == {"ok": True, "findings": []}


@pytest.mark.parametrize(
    "command",
    ["exit 0", "(exit 0)", "( exit 0 )", "(  exit 0)", "exit '0'", 'exit "0"'],
)
def test_exit_zero_bypass_is_flagged(tmp_path: Path, command: str) -> None:
    code, report = run_guard(tmp_path, f"run: x {OR} {command}")

    assert code == 1
    assert report["ok"] is False
    assert [(f["file"], f["line"], f["kind"]) for f in report["findings"]] == [
        (WORKFLOW, 1, "suppression")
    ]
