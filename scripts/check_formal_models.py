#!/usr/bin/env python3
"""Check the TLA+ and Lean models in tla/ and lean/ (docs/TESTING.md section 4).

Usage: check_formal_models.py --tla | --lean

FORMAL_VERIFY_DIR names the formal-verify skill directory of agent-formal-verify.
Every tla/<Spec>.tla and lean/Model/<Model>.lean is checked. TLA+ runs on
everystate. Every tla/<Spec>.matrix must pass in full. The rows that fail on
purpose sit in tla/<Spec>.cex.matrix, apart from the passing rows, so tlc.py
still checks that every action of <Spec> fired. EXPECTED_FAILURES pins each of
those rows to the invariant it breaks; any other FAIL line, or a pinned row that
passes, fails the check. Every mutation must be detected.

Exit 0 when every check passed, 1 when one failed, 3 when a tool is missing.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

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


def model_names(pattern: str) -> list[str]:
    """Name every model source under ROOT that matches ``pattern``.

    The names come from the ``.tla`` and ``.lean`` sources, so a model added
    without its ``.matrix`` or ``.mutations`` file fails instead of being skipped.
    """
    names = sorted(path.stem for path in ROOT.glob(pattern))
    if not names:
        raise SystemExit(f"no model matches {ROOT / pattern}")
    return names


def matrix_problems(matrix: str, output: str, returncode: int) -> list[str]:
    """Compare one tlc-matrix.sh run against EXPECTED_FAILURES.

    A matrix with no expected failure must exit 0, which also covers verdicts
    that print no FAIL line, such as an INCOMPLETE action check. A matrix with
    expected failures must exit 1, and its SUMMARY must count exactly those
    rows as failed and every reach check as passed.

    Args:
        matrix: Matrix file name without ``.matrix``, such as ``OutputBatch``
            or ``OutputBatch.cex``. Only a ``.cex`` matrix has expected failures.
        output: Everything tlc-matrix.sh printed.
        returncode: The exit code of tlc-matrix.sh.

    Returns:
        One message per problem; empty when the run is as expected.
    """
    spec, _, kind = matrix.partition(".")
    pinned = {
        key: invariant
        for key, invariant in EXPECTED_FAILURES.items()
        if kind == "cex" and key[0] == spec
    }
    lines = output.splitlines()
    problems = []
    expected = len(pinned)
    if returncode != (1 if expected else 0):
        problems.append(f"{matrix}: tlc-matrix.sh exited {returncode}")
    summary = next(filter(None, map(SUMMARY_LINE.match, lines)), None)
    if summary is None:
        problems.append(f"{matrix}: no SUMMARY line, so the matrix did not finish")
    else:
        failed_runs = int(summary["runs"]) - int(summary["passed"])
        if failed_runs != expected:
            problems.append(f"{matrix}: {failed_runs} runs failed, expected {expected}")
        if summary["reaches"] and summary["reached"] != summary["reaches"]:
            problems.append(f"{matrix}: a reach check failed")
    failed = set()
    for line in lines:
        if not line.startswith("FAIL "):
            continue
        match = FAIL_LINE.match(line)
        key = (match["model"], match["row"]) if match else None
        if match and pinned.get(key) == match["invariant"]:
            failed.add(key)
        else:
            problems.append(f"{matrix}: unexpected {line}")
    for key, invariant in pinned.items():
        if key not in failed:
            problems.append(
                f"{matrix}: row '{key[1]}' should violate {invariant} and did not"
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
    for model in model_names("tla/*.tla"):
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
    for spec in sorted({spec for spec, _ in EXPECTED_FAILURES}):
        result = run(
            "bash", scripts / "tlc-matrix.sh", ROOT / "tla" / f"{spec}.cex.matrix"
        )
        output = result.stdout + result.stderr
        problems += matrix_problems(f"{spec}.cex", output, result.returncode)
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
    for model in model_names("lean/Model/*.lean"):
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
