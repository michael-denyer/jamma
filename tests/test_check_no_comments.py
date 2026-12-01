"""Tests for scripts/check_no_comments.py.

The lint ratchets comment lines per file against a committed baseline and can
delete comment blocks by id. Covers the ratchet in both directions, the
directive exemptions, comment markers inside string literals, deletion that
leaves code unchanged, and the committed tree itself.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support import install_lint_script

pytestmark = pytest.mark.tier0

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "check_no_comments.py"


def _tree(tmp_path: Path, files: dict[str, str], baseline: dict | None) -> Path:
    """Build a git repo holding ``files``, the lint, and optionally a baseline."""
    script = install_lint_script(_SCRIPT, tmp_path / "scripts")
    for rel, text in files.items():
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
    if baseline is not None:
        (tmp_path / "scripts" / "comment_baseline.json").write_text(
            json.dumps(baseline)
        )
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", *files], check=True)
    return script


def _run(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_new_comment_in_a_clean_file_fails(tmp_path):
    script = _tree(tmp_path, {"a.py": "x = 1  # set x\n"}, {})
    result = _run(script)
    assert result.returncode == 1
    assert "a.py: 1 comment lines, baseline allows 0" in result.stderr


def test_file_below_its_baseline_fails_until_the_baseline_is_lowered(tmp_path):
    script = _tree(tmp_path, {"a.py": "x = 1\n"}, {"a.py": 2})
    result = _run(script)
    assert result.returncode == 1
    assert "below its baseline of 2" in result.stderr

    assert _run(script, "--update-baseline").returncode == 0
    assert _run(script).returncode == 0


def test_update_baseline_refuses_to_raise_a_count(tmp_path):
    script = _tree(tmp_path, {"a.py": "# one\n# two\nx = 1\n"}, {"a.py": 1})
    result = _run(script, "--update-baseline")
    assert result.returncode == 1
    assert "Refusing to raise" in result.stderr
    baseline = json.loads((tmp_path / "scripts" / "comment_baseline.json").read_text())
    assert baseline == {"a.py": 1}


@pytest.mark.parametrize(
    "line",
    [
        "x: int = f()  # type: ignore[assignment]",
        "import os  # noqa: F401",
        "def f(): pass  # pragma: no cover",
        'flag = "-O3"  # allow-compile-flag-literal: build backend',
        "# allow-patch: dispatch spy",
        "# justified: tier2 scale run",
    ],
)
def test_directive_comments_are_exempt(tmp_path, line):
    script = _tree(tmp_path, {"a.py": f"{line}\n"}, {})
    result = _run(script)
    assert result.returncode == 0, result.stderr


def test_a_marker_reason_may_wrap_onto_the_lines_below(tmp_path):
    source = (
        "x = 1\n"
        "# allow-patch: the reason starts here\n"
        "# and wraps onto this line.\n"
        "y = 2\n"
        "# fmt: off\n"
        "# this one is prose\n"
    )
    script = _tree(tmp_path, {"a.py": source}, {})
    assert "a.py: 1 comment lines, baseline allows 0" in _run(script).stderr


def test_comment_markers_inside_strings_are_code(tmp_path):
    files = {
        "a.py": 's = "# not a comment"\n',
        "b.c": "const char *u = \"http://x/*y*/\";\nchar c = '/';\n",
    }
    script = _tree(tmp_path, files, {})
    result = _run(script)
    assert result.returncode == 0, result.stderr


def test_c_block_and_line_comments_count_every_line(tmp_path):
    source = "/* one\n   two */\nint x; // three\n"
    script = _tree(tmp_path, {"b.c": source}, {})
    result = _run(script)
    assert "b.c: 3 comment lines, baseline allows 0" in result.stderr


def test_shell_heredoc_body_is_not_a_comment(tmp_path):
    source = "#!/bin/sh\ncat <<EOF\n# literal text\nEOF\n# real comment\n"
    script = _tree(tmp_path, {"run.sh": source}, {})
    assert "run.sh: 1 comment lines" in _run(script).stderr


def test_delete_removes_blocks_and_leaves_the_code_unchanged(tmp_path):
    source = (
        "def f(x):\n"
        "    # explain\n"
        "    # more\n"
        "    y = x + 1  # inline\n"
        '    s = "# kept"\n'
        "    return y, s\n"
    )
    script = _tree(tmp_path, {"a.py": source}, {"a.py": 3})
    inventory = tmp_path / "inventory.jsonl"
    assert _run(script, "--extract", str(inventory)).returncode == 0
    ids = [json.loads(line)["id"] for line in inventory.read_text().splitlines()]
    assert len(ids) == 2
    (tmp_path / "ids.txt").write_text("\n".join(ids))

    assert _run(script, "--delete", str(tmp_path / "ids.txt")).returncode == 0

    after = (tmp_path / "a.py").read_text()
    assert "#" not in after.replace('"# kept"', "")
    assert ast.dump(ast.parse(after)) == ast.dump(ast.parse(source))


def test_delete_with_a_stale_id_fails(tmp_path):
    script = _tree(tmp_path, {"a.py": "x = 1  # c\n"}, {"a.py": 1})
    (tmp_path / "ids.txt").write_text("a.py:1:deadbeef\n")
    result = _run(script, "--delete", str(tmp_path / "ids.txt"))
    assert result.returncode == 1
    assert "a.py:1:deadbeef" in result.stderr
    assert (tmp_path / "a.py").read_text() == "x = 1  # c\n"


def test_committed_tree_matches_its_baseline():
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
