"""Tests that the seed rotation workflow gives each seed different test inputs."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.tier0

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "flaky-detect.yml"

_PROBE = """
from hypothesis import given, strategies as st

drawn = []

@given(st.integers())
def test_draw(value):
    drawn.append(value)

def test_report():
    print("DRAWN", drawn)
"""


@pytest.fixture(scope="module")
def jobs() -> dict:
    return yaml.safe_load(_WORKFLOW.read_text())["jobs"]


def _pick_seeds(jobs: dict, requested: str, output: Path) -> list[int]:
    """Run the workflow's own seed script and return the seeds it outputs."""
    (step,) = jobs["pick-seeds"]["steps"]
    subprocess.run(
        ["bash", "-c", step["run"]],
        env={**os.environ, "SEEDS": requested, "GITHUB_OUTPUT": str(output)},
        check=True,
    )
    name, _, value = output.read_text().strip().partition("=")
    assert name == "seeds"
    return json.loads(value)


def test_each_run_draws_new_seeds(jobs, tmp_path):
    first = _pick_seeds(jobs, "", tmp_path / "first")
    second = _pick_seeds(jobs, "", tmp_path / "second")
    assert len(set(first)) == 10
    assert all(0 <= seed < 2**32 for seed in first)
    assert set(first) != set(second)


def test_a_manual_run_uses_the_seeds_it_was_given(jobs, tmp_path):
    assert _pick_seeds(jobs, "7,42", tmp_path / "out") == [7, 42]


def _drawn_under_ci(jobs: dict, seed: int, probe: Path) -> str:
    """Return what a property test draws with the workflow's Hypothesis options."""
    (run,) = [
        step["run"]
        for step in jobs["rotate-seeds"]["steps"]
        if "pytest" in step.get("run", "")
    ]
    options = [
        word.replace("$SEED", str(seed))
        for word in shlex.split(run)
        if word.startswith("--hypothesis")
    ]
    command = [sys.executable, "-m", "pytest", str(probe), *options]
    command += ["-s", "-c", os.devnull, f"--rootdir={probe.parent}"]
    command += ["-p", "tests.conftest", "-p", "no:randomly", "-p", "no:cacheprovider"]
    result = subprocess.run(
        command,
        cwd=_REPO_ROOT,
        env={**os.environ, "CI": "true"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return next(line for line in result.stdout.splitlines() if "DRAWN" in line)


def test_property_tests_draw_different_inputs_for_each_seed(jobs, tmp_path):
    """Hypothesis ignores its seed when it detects CI, unless a profile says not to."""
    probe = tmp_path / "test_probe.py"
    probe.write_text(_PROBE)
    with ThreadPoolExecutor() as pool:
        first, repeat, other = pool.map(
            lambda seed: _drawn_under_ci(jobs, seed, probe), (1, 1, 2)
        )
    assert first == repeat
    assert first != other


def test_a_cancelled_run_files_no_issue(jobs):
    """Cancelling the run skips the issue job; any other unsuccessful result files one.

    The step does not test for `failure` alone, so that a seed job stopped by its
    timeout is still reported.
    """
    summary = jobs["flake-summary"]
    (issue_step,) = [step for step in summary["steps"] if "triage" in step["uses"]]
    assert summary["if"] == "${{ !cancelled() }}"
    assert issue_step["if"] == "needs.rotate-seeds.result != 'success'"
