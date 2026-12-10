"""Tests for scripts/check_no_comments.py.

The lint ratchets the tree's comment lines against a committed baseline of
comment-text hashes and can delete comment blocks by id. Covers the ratchet in
both directions, renames, reworded comments, the directive exemptions, comment
markers inside literals in each language, deletion that leaves code unchanged,
and the committed tree itself.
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


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
    _git(root, "add", *files)


def _run(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _seeded(tmp_path: Path, before: dict[str, str]) -> Path:
    """Build a repo holding ``before`` and a baseline taken from it."""
    script = install_lint_script(_SCRIPT, tmp_path / "scripts")
    _git(tmp_path, "init")
    _write(tmp_path, before)
    assert _run(script, "--update-baseline").returncode == 0
    return script


def _count(tmp_path: Path, files: dict[str, str]) -> int:
    """Return how many comment lines the lint finds in ``files``."""
    script = _seeded(tmp_path, files)
    baseline = json.loads((tmp_path / "scripts" / "comment_baseline.json").read_text())
    assert _run(script).returncode == 0
    return sum(baseline.values())


def _extract_ids(script: Path, tmp_path: Path) -> list[str]:
    inventory = tmp_path / "inventory.jsonl"
    assert _run(script, "--extract", str(inventory)).returncode == 0
    return [json.loads(line)["id"] for line in inventory.read_text().splitlines()]


def _delete(
    script: Path, tmp_path: Path, ids: list[str]
) -> subprocess.CompletedProcess:
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("\n".join(ids))
    return _run(script, "--delete", str(ids_file))


def test_new_comment_fails_and_names_its_line(tmp_path):
    script = _seeded(tmp_path, {"a.py": "x = 1\n"})
    _write(tmp_path, {"a.py": "x = 1  # set x\n"})
    result = _run(script)
    assert result.returncode == 1
    assert "a.py:1: # set x" in result.stderr


def test_deleted_comment_fails_until_the_baseline_is_lowered(tmp_path):
    script = _seeded(tmp_path, {"a.py": "# one\nx = 1\n"})
    _write(tmp_path, {"a.py": "x = 1\n"})
    result = _run(script)
    assert result.returncode == 1
    assert "1 baseline comment line(s) no longer in the tree" in result.stderr

    assert _run(script, "--update-baseline").returncode == 0
    assert _run(script).returncode == 0


def test_update_baseline_refuses_to_admit_a_new_comment(tmp_path):
    script = _seeded(tmp_path, {"a.py": "# one\nx = 1\n"})
    _write(tmp_path, {"a.py": "# one\n# two\nx = 1\n"})
    result = _run(script, "--update-baseline")
    assert result.returncode == 1
    assert "Refusing to raise" in result.stderr
    assert "a.py:2: # two" in result.stderr


def test_renamed_file_passes_without_touching_the_baseline(tmp_path):
    script = _seeded(tmp_path, {"a.py": "# keep me\nx = 1\n"})
    _git(tmp_path, "mv", "a.py", "b.py")
    result = _run(script)
    assert result.returncode == 0, result.stderr


def test_replacing_a_comment_with_a_new_one_fails(tmp_path):
    script = _seeded(tmp_path, {"a.py": "# keep me\nx = 1\n"})
    _write(tmp_path, {"a.py": "# brand new prose comment\nx = 1\n"})
    result = _run(script)
    assert result.returncode == 1
    assert "a.py:1: # brand new prose comment" in result.stderr


@pytest.mark.parametrize(
    "line",
    [
        "x: int = f()  # type: ignore[assignment]",
        "x: int = f()  # ty: ignore[invalid-assignment]",
        "import os  # noqa: F401",
        "def f(): pass  # pragma: no cover",
        'flag = "-O3"  # allow-compile-flag-literal: build backend',
        "# allow-patch: dispatch spy",
        "# justified: tier2 scale run",
        "# -*- coding: utf-8 -*-",
    ],
)
def test_directive_comments_are_exempt(tmp_path, line):
    assert _count(tmp_path, {"a.py": f"{line}\nx = 1\n"}) == 0


@pytest.mark.parametrize(
    "source",
    [
        "# decoding: anything\nx = 1\n",
        "x = 1  # see the coding: rules\n",
        "x = 1\ny = 2\n# -*- coding: utf-8 -*-\n",
    ],
)
def test_coding_is_a_directive_only_on_the_first_two_lines(tmp_path, source):
    assert _count(tmp_path, {"a.py": source}) == 1


def test_a_marker_reason_may_wrap_onto_at_most_three_lines(tmp_path):
    source = (
        "# allow-patch: the reason starts here\n"
        "# one\n"
        "# two\n"
        "# three\n"
        "# four is prose\n"
        "x = 1\n"
        "# fmt: off\n"
        "# this is prose too\n"
    )
    assert _count(tmp_path, {"a.py": source}) == 2


def test_python_hash_inside_a_string_is_code(tmp_path):
    assert _count(tmp_path, {"a.py": 's = "# not a comment"\n'}) == 0


def test_c_comment_markers_inside_literals_are_code(tmp_path):
    source = (
        'const char *u = "http://x/*y*/";\n'
        "char c = '/';\n"
        'const char *s = "abc\\\n'
        '// still inside the string";\n'
    )
    assert _count(tmp_path, {"b.c": source}) == 0


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("int n = 1'000; // c\n", 1),
        ("int h = 0xFF'FF; // c\n", 1),
        ('char q = u8\'"\'; const char *s = "// not a comment";\n', 0),
        ("char a = u8'a'; // c\n", 1),
    ],
)
def test_cpp_digit_separators_and_prefixed_char_literals(tmp_path, source, expected):
    assert _count(tmp_path, {"b.cpp": source}) == expected


def test_c_block_and_line_comments_count_every_line(tmp_path):
    assert _count(tmp_path, {"b.c": "/* one\n   two */\nint x; // three\n"}) == 3


def test_c_doc_comments_above_a_file_scope_declaration_are_exempt(tmp_path):
    source = (
        "/** Return the rank; never negative. */\n"
        "int rank(void);\n"
        "/**\n"
        " * Multi-line contract.\n"
        " */\n"
        "int f(void);\n"
        "/**/ int g; /* plain */\n"
    )
    assert _count(tmp_path, {"b.h": source}) == 1


@pytest.mark.parametrize(
    "source",
    [
        "int f(void) {\n    /** prose in a body */\n    return 0;\n}\n",
        "int x = 1; /** trailing */\n",
        "/** floating, nothing below */\n\nint y;\n",
        "/** above a brace */\n{\n}\n",
    ],
)
def test_c_doc_comments_elsewhere_are_comments(tmp_path, source):
    assert _count(tmp_path, {"b.c": source}) == 1


def test_c_line_comment_continued_by_backslash_spans_both_lines(tmp_path):
    assert _count(tmp_path, {"b.c": "// note \\\nint b = 2;\nint c = 3;\n"}) == 2


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("#!/bin/sh\ncat <<EOF\n# literal text\nEOF\n# real comment\n", 1),
        ('msg="first\n# inside the string\nlast"\necho "$msg"\n', 0),
        ("echo hi  # trailing comment\n", 1),
        ('echo "$#" "${#name}" "a#b"\n', 0),
        ("echo 'it'\"'\"'s # quoted'\n", 0),
        ('x="$(echo "a # b")"\n', 0),
        ("x=$'it\\'s # quoted'\n", 0),
        ('x="$(echo "a" # real\n)"\n', 1),
        ("cat <<< abc\n# real comment\n", 1),
        ("( cd /tmp ) # real\n", 1),
    ],
)
def test_shell_comments(tmp_path, source, expected):
    assert _count(tmp_path, {"run.sh": source}) == expected


def test_delete_leaves_shell_that_still_parses(tmp_path):
    source = 'x="$(echo "a # b")"  # trailing\ny=$\'it\\\'s\'  # trailing\n'
    script = _seeded(tmp_path, {"run.sh": source})
    assert _delete(script, tmp_path, _extract_ids(script, tmp_path)).returncode == 0
    after = (tmp_path / "run.sh").read_text()
    assert after == 'x="$(echo "a # b")"  \ny=$\'it\\\'s\'  \n'
    assert subprocess.run(["bash", "-n", str(tmp_path / "run.sh")]).returncode == 0


@pytest.mark.parametrize(
    ("redirect", "payload", "delimiter"),
    [
        ("<<EOF", "  EOF", "EOF"),
        ("<<'EOF'", "\tEOF", "EOF"),
        ('<<"EOF"', "EOF ", "EOF"),
        ("<<EOF", "EOF\t", "EOF"),
        ("<<-EOF", "  EOF", "\tEOF"),
        ("<<-'EOF'", "\t EOF", "\t\tEOF"),
        ('<<-"EOF"', "EOF ", "EOF"),
        ("<<-EOF", "EOF\t", "EOF"),
    ],
)
def test_delete_preserves_heredoc_delimiter_whitespace(
    tmp_path, redirect, payload, delimiter
):
    source = (
        f"cat {redirect}\n{payload}\n# literal payload\n{delimiter}\n"
        "# delete this comment\nprintf 'done\\n'\n"
    )
    script = _seeded(tmp_path, {"run.sh": source})
    path = tmp_path / "run.sh"
    before = subprocess.run(["bash", str(path)], capture_output=True, check=True)
    ids = _extract_ids(script, tmp_path)

    assert _delete(script, tmp_path, ids).returncode == 0

    after = subprocess.run(["bash", str(path)], capture_output=True, check=True)
    assert after.stdout == before.stdout
    assert after.stderr == before.stderr == b""
    assert len(ids) == 1
    assert "# delete this comment" not in path.read_text()


@pytest.mark.parametrize(
    ("redirect", "delimiter"),
    [
        ("<<'END-DATA'", "END-DATA"),
        ("<<END-DATA", "END-DATA"),
        ('<<"END DATA"', "END DATA"),
        ("<<123", "123"),
    ],
)
def test_delete_preserves_nonword_heredoc_delimiters(tmp_path, redirect, delimiter):
    source = f"cat {redirect}\nEND\n# literal payload\n{delimiter}\n# remove\n"
    script = _seeded(tmp_path, {"run.sh": source})
    path = tmp_path / "run.sh"
    before = subprocess.run(["bash", str(path)], capture_output=True, check=True)
    ids = _extract_ids(script, tmp_path)

    assert _delete(script, tmp_path, ids).returncode == 0

    after = subprocess.run(["bash", str(path)], capture_output=True, check=True)
    assert after.stdout == before.stdout
    assert after.stderr == before.stderr == b""
    assert len(ids) == 1
    assert "# remove" not in path.read_text()


@pytest.mark.parametrize("continued", ["", "\\\n"])
def test_delete_preserves_multiple_heredoc_payloads(tmp_path, continued):
    source = (
        f"cat <<ONE {continued}<<-'TWO'\n# first payload\nONE\n"
        "\t# second payload\n\tTWO\n# remove\n"
    )
    script = _seeded(tmp_path, {"run.sh": source})
    path = tmp_path / "run.sh"
    before = subprocess.run(["bash", str(path)], capture_output=True, check=True)
    ids = _extract_ids(script, tmp_path)

    assert _delete(script, tmp_path, ids).returncode == 0

    after = subprocess.run(["bash", str(path)], capture_output=True, check=True)
    assert after.stdout == before.stdout == b"# second payload\n"
    assert after.stderr == before.stderr == b""
    assert "# first payload" in path.read_text()
    assert len(ids) == 1
    assert "# remove" not in path.read_text()


@pytest.mark.parametrize(
    "source",
    [
        'cat <<E"OF"\n# literal payload\nEOF\n',
        "cat <<\\EOF\n# literal payload\nEOF\n",
        "cat <<EOF\nprefix\\\nEOF\n# literal payload\nEOF\n",
    ],
)
def test_delete_refuses_unsupported_heredoc_without_writing_any_file(tmp_path, source):
    before = "x = 1  # remove\n"
    script = _seeded(tmp_path, {"a.py": before, "run.sh": ""})
    ids = _extract_ids(script, tmp_path)
    _write(tmp_path, {"run.sh": source})
    assert subprocess.run(["bash", "-n", str(tmp_path / "run.sh")]).returncode == 0

    result = _delete(script, tmp_path, ids)

    assert result.returncode == 1
    assert "heredoc" in result.stderr
    assert (tmp_path / "a.py").read_text() == before
    assert (tmp_path / "run.sh").read_text() == source


@pytest.mark.parametrize(
    "assignment",
    [
        "n=$((1 << 2)) # remove\n",
        "(( n = 1 << 2 )) # remove\n",
        'n="$((1 << 2))" # remove\n',
        "n=$(((1 << 2))) # remove\n",
        "n=$(($(printf 1 # remove\n) << 2))\n",
    ],
)
def test_delete_handles_arithmetic_shifts_as_code(tmp_path, assignment):
    script = _seeded(tmp_path, {"run.sh": assignment + 'printf "%s\\n" "$n"\n'})
    path = tmp_path / "run.sh"
    before = subprocess.run(["bash", str(path)], capture_output=True, check=True)
    ids = _extract_ids(script, tmp_path)
    assert len(ids) == 1

    assert _delete(script, tmp_path, ids).returncode == 0

    after = subprocess.run(["bash", str(path)], capture_output=True, check=True)
    assert after.stdout == before.stdout == b"4\n"
    assert after.stderr == before.stderr == b""
    assert "# remove" not in path.read_text()


@pytest.mark.parametrize(
    "source",
    [
        "printf '%s\\n' one \\\n# boundary\nprintf '%s\\n' two # keep\n",
        "printf '%s\\n' \\\none \\\n  # boundary\nprintf '%s\\n' two # keep\n",
        "printf '%s\\n' one \\\n# boundary \\\nprintf '%s\\n' two # keep\n",
        "printf '%s\\n' one\\  # boundary\nprintf '%s\\n' two # keep\n",
    ],
)
@pytest.mark.parametrize("delete_all", [False, True])
def test_delete_preserves_shell_command_boundaries(tmp_path, source, delete_all):
    script = _seeded(tmp_path, {"run.sh": source})
    path = tmp_path / "run.sh"
    before = subprocess.run(["bash", str(path)], capture_output=True, check=True)
    ids = _extract_ids(script, tmp_path)
    assert len(ids) == 2

    assert _delete(script, tmp_path, ids if delete_all else ids[:1]).returncode == 0

    after = subprocess.run(["bash", str(path)], capture_output=True, check=True)
    assert after.stdout == before.stdout
    assert after.stderr == before.stderr == b""
    assert "# boundary" not in path.read_text()
    assert ("# keep" in path.read_text()) is not delete_all


def test_delete_removes_blocks_and_leaves_the_code_unchanged(tmp_path):
    source = (
        "# file header\n"
        "\n"
        "def f(x):\n"
        "    # explain\n"
        "    # more\n"
        "    y = x + 1  # inline\n"
        '    s = "# kept"\n'
        "    return y, s\n"
    )
    script = _seeded(tmp_path, {"a.py": source})
    ids = _extract_ids(script, tmp_path)
    assert len(ids) == 3

    assert _delete(script, tmp_path, ids).returncode == 0

    after = (tmp_path / "a.py").read_text()
    assert after.startswith("def f(x):")
    assert "#" not in after.replace('"# kept"', "")
    assert ast.dump(ast.parse(after)) == ast.dump(ast.parse(source))


def test_delete_drops_the_continued_line_of_a_c_comment(tmp_path):
    script = _seeded(tmp_path, {"b.c": "// note \\\nint b = 2;\nint c = 3;\n"})
    assert _delete(script, tmp_path, _extract_ids(script, tmp_path)).returncode == 0
    assert (tmp_path / "b.c").read_text() == "int c = 3;\n"


def test_extract_distinguishes_identical_inline_comments(tmp_path):
    script = _seeded(tmp_path, {"b.c": "int /*units*/ a, /*units*/ b;\n"})
    ids = _extract_ids(script, tmp_path)
    assert len(ids) == len(set(ids)) == 2


@pytest.mark.parametrize(
    ("selected", "expected"),
    [(0, "int a, /*units*/ b;\n"), (1, "int /*units*/ a, b;\n")],
)
def test_delete_selects_one_identical_inline_comment(tmp_path, selected, expected):
    script = _seeded(tmp_path, {"b.c": "int /*units*/ a, /*units*/ b;\n"})
    ids = _extract_ids(script, tmp_path)

    assert _delete(script, tmp_path, [ids[selected]]).returncode == 0
    assert (tmp_path / "b.c").read_text() == expected


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("int /*units*/ a, /*units*/ b;\n", "int a, /*units*/ b;\n"),
        ("int /*units*/ /*units*/ a;\n", "int /*units*/ a;\n"),
    ],
)
def test_delete_rejects_stale_id_for_identical_inline_comment(tmp_path, before, after):
    script = _seeded(tmp_path, {"b.c": before})
    ids = _extract_ids(script, tmp_path)
    _write(tmp_path, {"b.c": after})

    result = _delete(script, tmp_path, [ids[0]])

    assert result.returncode == 1
    assert ids[0] in result.stderr
    assert (tmp_path / "b.c").read_text() == after


def test_delete_with_a_stale_id_fails_and_writes_nothing(tmp_path):
    script = _seeded(tmp_path, {"a.py": "x = 1  # c\n"})
    result = _delete(script, tmp_path, ["a.py:1:deadbeef"])
    assert result.returncode == 1
    assert "a.py:1:deadbeef" in result.stderr
    assert (tmp_path / "a.py").read_text() == "x = 1  # c\n"


def test_committed_tree_matches_its_baseline():
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
