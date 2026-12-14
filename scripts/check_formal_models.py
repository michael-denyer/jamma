#!/usr/bin/env python3
"""Check the TLA+ and Lean models in tla/ and lean/ (docs/TESTING.md section 4).

Usage: check_formal_models.py --tla | --lean

FORMAL_VERIFY_DIR names the formal-verify skill directory of agent-formal-verify.
TLA+ runs on everystate. Three matrices hold rows that fail on purpose;
EXPECTED_FAILURES pins each to the invariant it breaks, and any other FAIL line,
or an expected row that passes, fails the check. Every mutation must be detected.

Exit 0 when every check passed, 1 when one failed, 3 when a tool is missing.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TLA_MODELS = (
    "ChunkPipeline",
    "JoiningThreadPool",
    "LocoWorkers",
    "MatrixWriter",
    "SpawnPool",
    "TimedProgress",
    "EigenCache",
    "OutputBatch",
)
LEAN_MODELS = ("ChunkSlots", "MatrixBlocks", "TempNames")

EXPECTED_FAILURES = {
    ("ChunkPipeline", "slots=1 items=3 unsafe-boundary workers=1"): "Ownership",
    ("EigenCache", "cex legacy+tear+power"): "LocoFallsBack",
    ("OutputBatch", "cex-entry-int"): "CleanupNamed",
    ("OutputBatch", "cex-window-restore"): "NoForeignClobber",
    ("OutputBatch", "cex-window-target"): "NoForeignClobber",
    ("OutputBatch", "cex-window-discard"): "NoForeignClobber",
    ("OutputBatch", "cex-window-aside"): "NoForeignClobber",
    ("OutputBatch", "cex-window-unlink"): "NoForeignClobber",
    ("OutputBatch", "cex-window-stage"): "AllOrNothing",
}

FAIL_LINE = re.compile(
    r"^FAIL (?P<model>\S+) (?P<row>.+?) in [\d.]+s: "
    r"Error: Invariant (?P<invariant>\w+) is violated\.$"
)
LEAN_PASS = re.compile(
    r"^PASS .*kernel replay passed, \d+ witnesses checked, 0 absent, 0 unavailable",
    re.MULTILINE,
)
SUMMARY_LINE = re.compile(
    r"^SUMMARY (?P<passed>\d+) of (?P<runs>\d+) runs passed"
    r"(?:, (?P<reached>\d+) of (?P<reaches>\d+) reach checks passed)?"
)


def matrix_problems(model: str, output: str, returncode: int) -> list[str]:
    """Compare one tlc-matrix.sh run against EXPECTED_FAILURES.

    A matrix with no expected failure must exit 0, which also covers verdicts
    that print no FAIL line, such as an INCOMPLETE action check. A matrix with
    expected failures must exit 1, and its SUMMARY must count exactly those
    rows as failed and every reach check as passed.

    Args:
        model: Matrix name, such as ``OutputBatch``.
        output: Everything tlc-matrix.sh printed.
        returncode: The exit code of tlc-matrix.sh.

    Returns:
        One message per problem; empty when the run is as expected.
    """
    lines = output.splitlines()
    problems = []
    expected = sum(1 for key in EXPECTED_FAILURES if key[0] == model)
    if returncode != (1 if expected else 0):
        problems.append(f"{model}: tlc-matrix.sh exited {returncode}")
    summary = next(filter(None, map(SUMMARY_LINE.match, lines)), None)
    if summary is None:
        problems.append(f"{model}: no SUMMARY line, so the matrix did not finish")
    else:
        failed_runs = int(summary["runs"]) - int(summary["passed"])
        if failed_runs != expected:
            problems.append(f"{model}: {failed_runs} runs failed, expected {expected}")
        if summary["reaches"] and summary["reached"] != summary["reaches"]:
            problems.append(f"{model}: a reach check failed")
    failed = set()
    for line in lines:
        if not line.startswith("FAIL "):
            continue
        match = FAIL_LINE.match(line)
        key = (match["model"], match["row"]) if match else None
        if match and EXPECTED_FAILURES.get(key) == match["invariant"]:
            failed.add(key)
        else:
            problems.append(f"{model}: unexpected {line}")
    for key, invariant in EXPECTED_FAILURES.items():
        if key[0] == model and key not in failed:
            problems.append(
                f"{model}: row '{key[1]}' should violate {invariant} and did not"
            )
    return problems


def run(*command: str | Path) -> subprocess.CompletedProcess[str]:
    """Run a command from the repository root and print its output."""
    print(f"$ {' '.join(map(str, command))}", flush=True)
    result = subprocess.run(
        [str(part) for part in command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    print(result.stdout + result.stderr, end="", flush=True)
    return result


def check_tla(scripts: Path) -> list[str]:
    """Run every TLA+ matrix and mutation set on everystate."""
    if run("bash", scripts / "setup.sh", "tla").returncode != 0:
        raise SystemExit(3)
    problems = []
    for model in TLA_MODELS:
        result = run(
            "bash", scripts / "tlc-matrix.sh", ROOT / "tla" / f"{model}.matrix"
        )
        output = result.stdout + result.stderr
        problems += matrix_problems(model, output, result.returncode)
        mutations = run(
            "python3", scripts / "mutate.py", ROOT / "tla" / f"{model}.mutations"
        )
        if mutations.returncode != 0:
            problems.append(f"{model}: mutate.py exited {mutations.returncode}")
    return problems


def check_lean(scripts: Path) -> list[str]:
    """Build and audit the Lean models, then run their mutation sets."""
    lean = ROOT / "lean"
    if run("bash", scripts / "setup.sh", "lean", lean).returncode != 0:
        raise SystemExit(3)
    problems = []
    audit = run("bash", scripts / "lean-check.sh", lean)
    if audit.returncode != 0 or not LEAN_PASS.search(audit.stdout):
        problems.append("lean-check.sh did not report a full PASS")
    for model in LEAN_MODELS:
        mutations = run(
            "python3", scripts / "mutate.py", lean / "Model" / f"{model}.mutations"
        )
        if mutations.returncode != 0:
            problems.append(f"{model}: mutate.py exited {mutations.returncode}")
    return problems


def main(argv: list[str]) -> int:
    """Run the TLA+ or the Lean checks and report every problem."""
    if argv not in (["--tla"], ["--lean"]):
        print(__doc__, file=sys.stderr)
        return 2
    skill = os.environ.get("FORMAL_VERIFY_DIR")
    if not skill:
        print("FORMAL_VERIFY_DIR is not set", file=sys.stderr)
        return 3
    scripts = Path(skill) / "scripts"
    os.environ["TLC_ENGINE"] = "everystate"
    problems = check_tla(scripts) if argv == ["--tla"] else check_lean(scripts)
    for problem in problems:
        print(f"PROBLEM {problem}", file=sys.stderr)
    print(f"{len(problems)} problems", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
