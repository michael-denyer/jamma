"""Tests for scripts/check_formal_models.py.

The checker decides whether a tlc-matrix.sh run is as expected: the rows that
fail on purpose fail with their pinned invariant, and nothing else fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.tier0


def _load_script_module():
    """Import check_formal_models as a module under test."""
    script_dir = Path(__file__).resolve().parent.parent / "scripts"
    sys.path.insert(0, str(script_dir))
    try:
        import check_formal_models as checker
    finally:
        if sys.path and sys.path[0] == str(script_dir):
            sys.path.pop(0)
    return checker


checker = _load_script_module()

PASS_ROW = "PASS ChunkPipeline slots=2 items=0 failure=none workers=1 in 0.0s: 4 states"
EXPECTED_ROW = (
    "FAIL ChunkPipeline slots=1 items=3 unsafe-boundary workers=1 in 0.0s: "
    "Error: Invariant Ownership is violated."
)
ONE_FAILED = "SUMMARY 1 of 2 runs passed, 1158 distinct states in total"
NONE_FAILED = "SUMMARY 2 of 2 runs passed, 1158 distinct states in total"
TWO_FAILED = "SUMMARY 1 of 3 runs passed, 1158 distinct states in total"
LOCO_PASS = "PASS LocoWorkers w1 in 0.1s: 9 states"
LOCO_SUMMARY = "SUMMARY 15 of 15 runs passed, 21210 distinct states in total"


def _output(*lines: str) -> str:
    return "\n".join(lines) + "\n"


def _problems(model: str, returncode: int, *lines: str) -> list[str]:
    return checker.matrix_problems(model, _output(*lines), returncode)


def test_expected_failure_alone_is_clean():
    assert _problems("ChunkPipeline.cex", 1, PASS_ROW, EXPECTED_ROW, ONE_FAILED) == []


def test_model_without_expected_failures_passes_clean():
    assert _problems("LocoWorkers", 0, LOCO_PASS, LOCO_SUMMARY) == []


def test_unexpected_failing_row_is_reported():
    extra = (
        "FAIL ChunkPipeline slots=2 items=3 failure=none workers=1 in 0.0s: "
        "Error: Invariant Order is violated."
    )
    problems = _problems("ChunkPipeline.cex", 1, EXPECTED_ROW, extra, TWO_FAILED)
    assert problems == [
        "ChunkPipeline.cex: 2 runs failed, expected 1",
        f"ChunkPipeline.cex: unexpected {extra}",
    ]


def test_expected_row_that_passes_is_reported():
    problems = _problems("ChunkPipeline.cex", 0, PASS_ROW, NONE_FAILED)
    assert problems == [
        "ChunkPipeline.cex: tlc-matrix.sh exited 0",
        "ChunkPipeline.cex: 0 runs failed, expected 1",
        "ChunkPipeline.cex: row 'slots=1 items=3 unsafe-boundary workers=1' "
        "should violate Ownership and did not",
    ]


def test_expected_row_breaking_another_invariant_is_reported():
    other = EXPECTED_ROW.replace("Ownership", "Partition")
    problems = _problems("ChunkPipeline.cex", 1, other, ONE_FAILED)
    assert problems == [
        f"ChunkPipeline.cex: unexpected {other}",
        "ChunkPipeline.cex: row 'slots=1 items=3 unsafe-boundary workers=1' "
        "should violate Ownership and did not",
    ]


def test_failure_that_is_not_a_violation_is_reported():
    crash = (
        "FAIL ChunkPipeline slots=1 items=3 unsafe-boundary workers=1 in 0.0s: "
        "Error: parse error in ChunkPipeline.tla"
    )
    problems = _problems("ChunkPipeline.cex", 1, crash, ONE_FAILED)
    assert f"ChunkPipeline.cex: unexpected {crash}" in problems
    assert any("should violate Ownership" in p for p in problems)


def test_missing_summary_is_reported():
    problems = _problems("ChunkPipeline.cex", 1, EXPECTED_ROW)
    assert problems == [
        "ChunkPipeline.cex: no SUMMARY line, so the matrix did not finish"
    ]


def test_clean_model_failing_without_fail_line_is_reported():
    incomplete = (
        "INCOMPLETE LocoWorkers actions: could not decide whether every action "
        "fired in run 'w1': 3 states left on queue"
    )
    problems = _problems("LocoWorkers", 1, LOCO_PASS, incomplete, LOCO_SUMMARY)
    assert problems == ["LocoWorkers: tlc-matrix.sh exited 1"]


def test_tool_error_exit_is_reported():
    problems = _problems("ChunkPipeline.cex", 2, PASS_ROW, EXPECTED_ROW, ONE_FAILED)
    assert problems == ["ChunkPipeline.cex: tlc-matrix.sh exited 2"]


def test_failed_reach_check_is_reported():
    summary = "SUMMARY 1 of 2 runs passed, 7 of 8 reach checks passed, 9 states"
    problems = _problems("ChunkPipeline.cex", 1, PASS_ROW, EXPECTED_ROW, summary)
    assert problems == ["ChunkPipeline.cex: a reach check failed"]


def test_pinned_row_in_the_main_matrix_is_reported():
    problems = _problems("ChunkPipeline", 1, PASS_ROW, EXPECTED_ROW, ONE_FAILED)
    assert problems == [
        "ChunkPipeline: tlc-matrix.sh exited 1",
        "ChunkPipeline: 1 runs failed, expected 0",
        f"ChunkPipeline: unexpected {EXPECTED_ROW}",
    ]


def test_every_expected_failure_names_a_model():
    pinned = {spec for spec, _ in checker.EXPECTED_FAILURES}
    assert pinned <= set(checker.model_names("tla/*.tla"))


@pytest.fixture
def formal_tree(tmp_path, monkeypatch):
    """Build an empty model tree beside tools that fail when their file is absent."""
    tools = tmp_path / "scripts"
    tools.mkdir()
    (tools / "setup.sh").write_text("exit 0\n")
    (tools / "tlc-matrix.sh").write_text('test -f "$1"\n')
    (tools / "lean-check.sh").write_text("exit 0\n")
    (tools / "mutate.py").write_text(
        "import pathlib, sys\nsys.exit(not pathlib.Path(sys.argv[1]).is_file())\n"
    )
    (tmp_path / "tla").mkdir()
    (tmp_path / "lean" / "Model").mkdir(parents=True)
    monkeypatch.setattr(checker, "ROOT", tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("check", "source", "tools"),
    [
        (checker.check_tla, "tla/Added.tla", ["tlc-matrix.sh", "mutate.py"]),
        (checker.check_lean, "lean/Model/Added.lean", ["mutate.py"]),
    ],
)
def test_model_added_without_its_checks_is_reported(formal_tree, check, source, tools):
    (formal_tree / source).touch()
    problems = check(formal_tree / "scripts")
    assert {f"Added: {tool} exited 1" for tool in tools} <= set(problems)


@pytest.mark.parametrize("check", [checker.check_tla, checker.check_lean])
def test_tree_without_models_fails(formal_tree, check):
    with pytest.raises(SystemExit, match="no model matches"):
        check(formal_tree / "scripts")


def test_cex_matrices_match_expected_failures():
    specs = {spec for spec, _ in checker.EXPECTED_FAILURES}
    found = {path.name for path in (checker.ROOT / "tla").glob("*.cex.matrix")}
    assert found == {f"{spec}.cex.matrix" for spec in specs}


@pytest.mark.parametrize("spec", sorted({s for s, _ in checker.EXPECTED_FAILURES}))
def test_main_matrix_holds_no_pinned_row(spec):
    rows = {
        line.removeprefix("run ").split(" | ")[0]
        for line in (checker.ROOT / "tla" / f"{spec}.matrix").read_text().splitlines()
        if line.startswith("run ")
    }
    assert not rows & {row for s, row in checker.EXPECTED_FAILURES if s == spec}


@pytest.mark.parametrize(
    ("output", "passes"),
    [
        (
            "PASS /x/lean: 255 declarations checked, no unfinished proof (sorry), "
            "no added axiom, kernel replay passed, 17 witnesses checked, 0 absent, "
            "0 unavailable, 4 properties without hypotheses\n",
            True,
        ),
        (
            "PASS /x/lean: 255 declarations checked, kernel replay unavailable, "
            "17 witnesses checked, 0 absent, 0 unavailable\n",
            False,
        ),
        (
            "PASS /x/lean: 255 declarations checked, kernel replay passed, "
            "15 witnesses checked, 2 absent, 0 unavailable\n",
            False,
        ),
    ],
)
def test_lean_pass_needs_kernel_replay_and_every_witness(output, passes):
    assert bool(checker.LEAN_PASS.search(output)) is passes


@pytest.mark.parametrize("spec", sorted({s for s, _ in checker.EXPECTED_FAILURES}))
def test_cex_matrix_checks_what_the_main_matrix_checks(spec):
    def first_block(name: str) -> list[str]:
        lines = (checker.ROOT / "tla" / name).read_text().splitlines()
        heads = [line for line in lines if line.startswith(("spec ", "check "))]
        second = [i for i, line in enumerate(heads) if line.startswith("spec ")][1:]
        return heads[: second[0]] if second else heads

    assert first_block(f"{spec}.cex.matrix") == first_block(f"{spec}.matrix")
