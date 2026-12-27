"""Behaviour tests for ``scripts/check_subsystem_coverage.py``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parent.parent / "scripts" / "check_subsystem_coverage.py"
)
SUBSYSTEMS = ("lmm", "jlinalg", "kinship", "io")

pytestmark = pytest.mark.tier0


def _check(tmp_path: Path, percent: dict[str, int]) -> subprocess.CompletedProcess[str]:
    report = tmp_path / "coverage.json"
    files = {
        f"src/jamma/{name}/module.py": {
            "executed_lines": list(range(covered)),
            "missing_lines": list(range(covered, 100)),
        }
        for name, covered in percent.items()
    }
    report.write_text(json.dumps({"files": files}))
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(report)],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_every_subsystem_at_85_percent_passes(tmp_path):
    proc = _check(tmp_path, dict.fromkeys(SUBSYSTEMS, 85))

    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("subsystem", SUBSYSTEMS)
def test_losing_a_quarter_of_one_subsystem_fails(tmp_path, subsystem):
    """The other subsystems stay high, so only that floor can catch it."""
    proc = _check(tmp_path, {**dict.fromkeys(SUBSYSTEMS, 95), subsystem: 70})

    assert proc.returncode == 1, proc.stdout
    assert f"src/jamma/{subsystem}/" in proc.stderr


def test_low_total_fails_while_every_subsystem_passes(tmp_path):
    """Only the whole-package floor sees modules outside the four subsystems."""
    proc = _check(tmp_path, {**dict.fromkeys(SUBSYSTEMS, 85), "core": 0})

    assert proc.returncode == 1, proc.stdout
    assert "src/jamma/ " in proc.stderr
    assert not any(f"src/jamma/{name}/" in proc.stderr for name in SUBSYSTEMS)


def test_root_conftest_does_not_import_jamma():
    """An xdist worker loads it before slipcover starts to record coverage.

    A module imported by then counts only the lines that ran at import.
    """
    code = "import sys, tests.conftest; sys.exit('jamma' in sys.modules)"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=SCRIPT.parent.parent,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert proc.returncode == 0, proc.stderr
