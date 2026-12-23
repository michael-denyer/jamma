"""Tests for scripts/check_doc_anchors.py.

The lint exists because 53 anchors in docs/CODEMAP.md rotted unnoticed before
7.2.0. A lint that passes on a clean tree but cannot detect the rot it was
written for is worse than none, so most of these drive it against a fake repo
carrying a known-stale anchor and assert that it fails and says why.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support import install_lint_script

pytestmark = pytest.mark.tier0

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "check_doc_anchors.py"

_MODULE = '''"""A stub module."""


def alpha() -> int:
    return 1


class Beta:
    def method(self) -> None:
        def inner() -> None:
            pass
'''


def _run(
    tmp_path: Path,
    doc_body: str,
    files: dict[str, str] | None = None,
    *,
    unconverted: dict[str, int] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Build a miniature git repo around ``doc_body`` and run the lint inside it.

    A real repo with the doc committed, because the lint enumerates its inputs
    with ``git ls-files``. That is what keeps it from carrying a third copy of the
    ignore list that .markdownlint-cli2.jsonc and lychee.toml both hold, and it
    means these tests exercise the same enumeration the pre-commit hook does.

    ``files`` adds tracked files by repo-relative path. ``unconverted`` replaces
    the lint's ``UNCONVERTED`` table, so that no test depends on its entries.
    """
    script_copy = install_lint_script(_SCRIPT, tmp_path / "scripts")
    if unconverted is not None:
        source, replaced = re.subn(
            r"^UNCONVERTED: dict\[str, int\] = .*$",
            f"UNCONVERTED: dict[str, int] = {unconverted!r}",
            script_copy.read_text(),
            flags=re.MULTILINE,
        )
        assert replaced == 1
        script_copy.write_text(source)

    tracked = {"src/stub.py": _MODULE, "docs/MAP.md": doc_body, **(files or {})}
    for name, body in tracked.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)

    for args in (
        ["init"],
        ["add", *tracked],
    ):
        subprocess.run(
            ["git", "-C", str(tmp_path), *args],
            capture_output=True,
            text=True,
            check=True,
        )

    return subprocess.run(
        [sys.executable, str(script_copy)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_anchor_on_the_right_line_passes(tmp_path: Path) -> None:
    result = _run(tmp_path, "| `alpha()` | [stub.py:4](../src/stub.py#L4) |\n")
    assert result.returncode == 0, result.stdout + result.stderr


def test_anchor_on_the_wrong_line_fails_and_names_the_real_one(
    tmp_path: Path,
) -> None:
    result = _run(tmp_path, "| `alpha()` | [stub.py:9](../src/stub.py#L9) |\n")
    assert result.returncode == 1
    assert "`alpha` is at ../src/stub.py#L4, not #L9" in result.stdout


def test_symbol_absent_from_the_file_fails(tmp_path: Path) -> None:
    result = _run(tmp_path, "| `gamma()` | [stub.py:4](../src/stub.py#L4) |\n")
    assert result.returncode == 1
    assert "`gamma` is not defined anywhere" in result.stdout


def test_line_past_end_of_file_fails(tmp_path: Path) -> None:
    result = _run(tmp_path, "| `alpha()` | [stub.py:900](../src/stub.py#L900) |\n")
    assert result.returncode == 1
    assert "past the end of the file" in result.stdout


def test_missing_target_file_fails(tmp_path: Path) -> None:
    result = _run(tmp_path, "| `alpha()` | [gone.py:4](../src/gone.py#L4) |\n")
    assert result.returncode == 1
    assert "does not exist" in result.stdout


def test_class_anchor_resolves(tmp_path: Path) -> None:
    result = _run(tmp_path, "| `Beta` | [stub.py:8](../src/stub.py#L8) |\n")
    assert result.returncode == 0, result.stdout + result.stderr


def test_unnamed_anchor_must_still_land_on_a_definition(tmp_path: Path) -> None:
    """Quick-Navigation rows label the link with a filename, not a symbol.

    There is no symbol to match, so the weaker check applies: the line has to
    define something. Line 5 is ``return 1``.
    """
    result = _run(tmp_path, "| Entry point | [stub.py:5](../src/stub.py#L5) |\n")
    assert result.returncode == 1
    assert "is not a definition" in result.stdout


def test_unnamed_anchor_on_a_definition_passes(tmp_path: Path) -> None:
    result = _run(tmp_path, "| Entry point | [stub.py:4](../src/stub.py#L4) |\n")
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_filename_in_backticks_is_not_read_as_a_symbol(tmp_path: Path) -> None:
    """``stub.py`` would otherwise be mistaken for a symbol named ``py``."""
    result = _run(
        tmp_path,
        "| `stub.py` rows | [`alpha`](../src/stub.py#L4) |\n",
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_keyword_in_backticks_is_not_read_as_a_symbol(tmp_path: Path) -> None:
    """A row saying "not a bare ``assert``" names no symbol.

    Falling back to the weaker definition check is right here; guessing
    ``assert`` and reporting it missing is a false positive.
    """
    result = _run(
        tmp_path,
        "| uses a guard, not bare `assert` | [stub.py:4](../src/stub.py#L4) |\n",
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_citations_by_name_pass(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        "",
        {
            "src/kernel.c": "static int kernel(void)\n{\n    return 0;\n}\n",
            "tla/Model.tla": (
                "(* src/stub.py::alpha, src/stub.py::Beta.method.inner and\n"
                "   src/kernel.c::kernel *)\n"
            ),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 symbol citations OK" in result.stdout


@pytest.mark.parametrize(
    ("citation", "match"),
    [
        ("stub.py:4", "stub.py:4"),
        ("src/stub.py:4-9", "src/stub.py:4-9"),
        ("src/stub.py#L52-L60", "#L52-L60"),
        ("src/stub.py::alpha:52", "::alpha:52"),
        ("(:136)", ":136"),
        ("at line 52", "line 52"),
        ("Lines 4-9", "Lines 4-9"),
        ("lines\n123-132", "lines 123-132"),
        ("at 639", "at 639"),
        ("639-646", "639-646"),
        ("(121)", "(121)"),
    ],
)
def test_a_line_citation_fails(tmp_path: Path, citation: str, match: str) -> None:
    result = _run(tmp_path, "", {"tla/Model.tla": f"(* read {citation} *)\n"})
    assert result.returncode == 1
    assert f"tla/Model.tla:1: line citation '{match}'" in result.stdout


def test_ordinary_numbers_in_prose_pass(tmp_path: Path) -> None:
    body = "On 2026-12-23, 0-20 workers ran 100 samples 10..20 times below 2^53.\n"
    result = _run(tmp_path, "", {"docs/formal-model.md": body})
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "formal",
    [
        "tla/Model.matrix",
        "tla/Model.cex.matrix",
        "tla/Model.mutations",
        "lean/Model/Model.lean",
        "lean/Model/Model.mutations",
        "docs/formal-model.md",
    ],
)
def test_every_kind_of_formal_file_is_read(tmp_path: Path, formal: str) -> None:
    result = _run(tmp_path, "", {formal: "see stub.py:4\n"})
    assert result.returncode == 1
    assert f"{formal}:1: line citation 'stub.py:4'" in result.stdout


@pytest.mark.parametrize(
    ("citation", "problem"),
    [
        ("src/stub.py::gamma", "`gamma` is not defined in src/stub.py"),
        ("src/stub.py::Beta.alpha", "`Beta.alpha` is not defined in src/stub.py"),
        ("src/gone.py::alpha", "src/gone.py does not exist"),
        ("src/kernel.c::other", "`other` is not defined in src/kernel.c"),
        ("src/stub.py`::alpha", "'src/stub.py`::' is not a citation"),
        ("src/stub.py::\nalpha", "'src/stub.py::' is not a citation"),
        ("scripts/run.sh::main", "'scripts/run.sh::' is not a citation"),
    ],
)
def test_a_citation_of_nothing_fails(
    tmp_path: Path, citation: str, problem: str
) -> None:
    files = {
        "src/kernel.c": "static int kernel(void)\n{\n    return 0;\n}\n",
        "tla/Model.tla": f"(* {citation} *)\n",
    }
    result = _run(tmp_path, "", files)
    assert result.returncode == 1
    assert problem in result.stdout


def test_a_line_citation_pinned_to_a_commit_passes(tmp_path: Path) -> None:
    result = _run(tmp_path, "", {"docs/formal-model.md": "stub.py:4-9@6ac76bd\n"})
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_commit_named_elsewhere_pins_nothing(tmp_path: Path) -> None:
    body = "(* Source read at 6ac76bd. See stub.py:4. *)\n"
    result = _run(tmp_path, "", {"tla/Model.tla": body})
    assert result.returncode == 1
    assert "line citation 'stub.py:4'" in result.stdout


def test_a_markdown_anchor_is_not_a_line_citation(tmp_path: Path) -> None:
    body = "[`alpha`](../src/stub.py#L4)\n"
    result = _run(tmp_path, "", {"docs/formal-model.md": body})
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        ("stub.py:4 stub.py:8", None),
        ("stub.py:4 stub.py:5 stub.py:8", "line citation 'stub.py:5'"),
        ("src/stub.py::alpha", "drop it from UNCONVERTED"),
    ],
)
def test_an_unconverted_file_may_only_lose_line_citations(
    tmp_path: Path, body: str, problem: str | None
) -> None:
    result = _run(
        tmp_path, "", {"tla/Old.tla": f"(* {body} *)\n"}, unconverted={"tla/Old.tla": 2}
    )
    assert result.returncode == (problem is not None), result.stdout + result.stderr
    assert (problem or "citations OK") in result.stdout


def test_the_real_repository_docs_are_clean() -> None:
    """The lint must pass on the tree it ships with, or it cannot gate."""
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    checked = re.search(r"and (\d+) symbol citations", result.stdout)
    assert checked is not None, result.stdout
    assert int(checked[1]) > 0, result.stdout
