#!/usr/bin/env python3
"""Ban ``--quiet``/``-q``/``--silent`` and hook-skip flags project-wide.

User-level CLAUDE.md rule "No Quiet Flags Anywhere": when a tool fails silently, you
can't diagnose the problem — you just see exit code 1 with no output. This
hook catches the same class of drift that `check_compile_flag_literals.py`
catches for compile flags. Scope: CI workflows, shell scripts, pre-commit
config, notebook ``%pip`` cells, and Python subprocess invocations.

Two banned categories:

  1. Quiet flags: ``--quiet``, ``-q``, ``--silent``, ``-s`` (when clearly
     a silencing flag, not ``-s`` for sort or similar). We match
     ``--quiet`` and ``--silent`` as the unambiguous forms, plus ``-q``
     when it follows a known command (pip, uv, apt-get, pytest, ruff).

  2. Hook-skip / signing-bypass flags: ``--no-verify`` (git commit),
     ``--no-gpg-sign``, ``-c commit.gpgsign=false``. These bypass the
     safety net — forbidden unless the user explicitly authorizes.

Exceptions (lines with ``# allow-quiet: <reason>`` are skipped). Reserved
for genuine use cases (e.g. ``ruff check --quiet`` in a diff-only context
where exit code IS the output).

Usage:
  uv run python scripts/check_quiet_flags.py            # repo-wide
  uv run python scripts/check_quiet_flags.py file1 f2   # specific files
"""

from __future__ import annotations

import io
import re
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path

import tree_sitter_bash
import yaml
from _lint_common import (
    display_path,
    read_batch,
    repo_root,
    report,
    report_unreadable,
    tracked_files,
)
from tree_sitter import Language, Parser, Query, QueryCursor
from yaml.tokens import AnchorToken, KeyToken, ScalarToken, TagToken, ValueToken

# What the hook scans when given no explicit args: CI, pre-commit config,
# shell scripts, and Python source. These are git pathspecs, so `*` crosses
# `/` and `src/*.py` reaches the whole package. Vendor directories, caches,
# and build artifacts need no exclusion list — git does not track them.
DEFAULT_PATHSPECS: tuple[str, ...] = (
    ".github/workflows/*.yml",
    ".github/workflows/*.yaml",
    ".pre-commit-config.yaml",
    "scripts/*.sh",
    "scripts/*.py",
    "src/*.py",
    "tests/*.py",
    "hatch_build.py",
)

# The two files that carry the banned flags as data rather than as
# invocations: this lint documents and matches them, and its test feeds
# them to it as fixtures. Both are tracked, so `tracked_files` cannot drop
# them and this is not a second copy of .gitignore.
SELF_EXCLUDE: frozenset[str] = frozenset(
    {
        "scripts/check_quiet_flags.py",
        "tests/test_check_quiet_flags.py",
    }
)

# Commands where ``-q`` unambiguously means "quiet". Extend as new tools
# land in CI. Ordering matters for the regex — longest match first.
COMMANDS_WITH_Q_AS_QUIET: tuple[str, ...] = (
    "pip",
    "uv",
    "apt-get",
    "apt",
    "pytest",
    "ruff",
    "prek",
    "pre-commit",
    "npm",
    "curl",
    "wget",
    "git",
)

# --quiet / --silent: unambiguous silencing flags.
LONG_QUIET_PATTERN = re.compile(r"(?<![A-Za-z0-9_])--(quiet|silent)(?![A-Za-z0-9_-])")

# -q / -s following a known command on the same line. Multiline shell
# constructs fall through; that's acceptable since pre-commit hooks run
# per-file and most invocations fit one logical line.
_CMD_ALT = "|".join(COMMANDS_WITH_Q_AS_QUIET)
SHORT_Q_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_/])(?:" + _CMD_ALT + r")\b"
    r"[^\n]*?(?<![A-Za-z0-9_])-q(?![A-Za-z0-9_=])",
)

# git commit --no-verify, --no-gpg-sign, -c commit.gpgsign=false.
HOOK_SKIP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("--no-verify", re.compile(r"(?<![A-Za-z0-9_])--no-verify(?![A-Za-z0-9_-])")),
    ("--no-gpg-sign", re.compile(r"(?<![A-Za-z0-9_])--no-gpg-sign(?![A-Za-z0-9_-])")),
    (
        "-c commit.gpgsign=false",
        re.compile(r"-c\s+commit\.gpgsign\s*=\s*false", re.IGNORECASE),
    ),
)

ALLOW_MARKER = "allow-quiet"
YAML_COMMENT = re.compile(r"#[^\n]*")
_BASH = Language(tree_sitter_bash.language())
_BASH_COMMENTS = Query(_BASH, "(comment) @comment")


def _iter_target_files(argv_files: list[str]) -> list[Path]:
    if argv_files:
        return [Path(f).resolve() for f in argv_files]
    root = repo_root()
    return [
        path
        for path in tracked_files(*DEFAULT_PATHSPECS)
        if path.relative_to(root).as_posix() not in SELF_EXCLUDE
        # The index still lists a file deleted from the worktree without
        # `git rm`. Reading it would fail the gate for an unrelated reason.
        and path.is_file()
    ]


def scan_line(line: str) -> list[str]:
    """Return violation descriptions found on a single line."""
    violations: list[str] = []

    if m := LONG_QUIET_PATTERN.search(line):
        violations.append(f"banned flag {m.group(0)!r}")
    if m := SHORT_Q_PATTERN.search(line):
        violations.append(f"banned short-form quiet flag in {m.group(0)!r}")
    for label, pattern in HOOK_SKIP_PATTERNS:
        if pattern.search(line):
            violations.append(f"banned hook-skip flag {label!r}")
    return violations


def _shell_columns(lines: list[str]) -> dict[int, int]:
    source = ("\n".join(lines) + "\n").encode()
    tree = Parser(_BASH).parse(source)
    comments = QueryCursor(_BASH_COMMENTS).captures(tree.root_node).get("comment", [])
    columns = {}
    for node in comments:
        row, byte_col = node.start_point
        columns[row] = len(lines[row].encode()[:byte_col].decode())
    return columns


def _findings(lines: list[str], columns: dict[int, int]) -> Iterator[tuple[int, str]]:
    for row, line in enumerate(lines):
        cut = columns.get(row, len(line))
        if ALLOW_MARKER not in line[cut:]:
            for finding in scan_line(line[:cut]):
                yield row, finding


def _yaml_findings(lines: list[str]) -> Iterator[tuple[int, str]]:
    """Check YAML tokens and the decoded shell commands in workflow run steps."""
    source = "\n".join(lines) + "\n"
    masked = list(source)
    exempt = set()
    tokens = list(yaml.scan(source, Loader=yaml.BaseLoader))
    previous_end = 0
    for token in tokens:
        start, end = token.start_mark.index, token.end_mark.index
        # Comments lie between YAML tokens, or on a block scalar's header.
        comment_end = start
        if isinstance(token, ScalarToken) and token.style in ("|", ">"):
            comment_end = source.index("\n", start)
        for comment in YAML_COMMENT.finditer(source, previous_end, comment_end):
            masked[comment.start() : comment.end()] = " " * len(comment.group())
            if ALLOW_MARKER in comment.group():
                exempt.add(source.count("\n", 0, comment.start()))
        previous_end = max(previous_end, end)

    significant = [t for t in tokens if not isinstance(t, (AnchorToken, TagToken))]
    runs = []
    for key, name, colon, value in zip(
        significant, significant[1:], significant[2:], significant[3:], strict=False
    ):
        if (
            isinstance(key, KeyToken)
            and isinstance(name, ScalarToken)
            and name.value == "run"
            and isinstance(colon, ValueToken)
            and isinstance(value, ScalarToken)
        ):
            runs.append(value)
            start, end = value.start_mark.index, value.end_mark.index
            masked[start:end] = re.sub(r"[^\n]", " ", source[start:end])

    for row, message in _findings("".join(masked).splitlines(), {}):
        if row not in exempt:
            yield row, message
    for value in runs:
        script = value.value.splitlines()
        for row, message in _findings(script, _shell_columns(script)):
            # A folded or escaped YAML string can put several source lines
            # into one command. In that case report the start of the scalar.
            physical = value.start_mark.line + (row + 1 if value.style == "|" else 0)
            if value.start_mark.line != value.end_mark.line or physical not in exempt:
                yield physical, message


def _file_findings(path: Path, lines: list[str]) -> Iterator[tuple[int, str]]:
    if path.suffix in {".yaml", ".yml"}:
        yield from _yaml_findings(lines)
    elif not any(scan_line(line) for line in lines):
        return
    elif path.suffix in {".py", ".pyi"}:
        source = "\n".join(lines) + "\n"
        columns = {
            token.start[0] - 1: token.start[1]
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.COMMENT
        }
        yield from _findings(lines, columns)
    else:
        yield from _findings(lines, _shell_columns(lines))


def main(argv: list[str]) -> int:
    root = repo_root()
    lines_by_path, unreadable = read_batch(_iter_target_files(argv), root=root)

    violations: list[str] = []
    for path, lines in lines_by_path.items():
        rel = display_path(path, root)
        try:
            violations.extend(
                f"{rel}:{row + 1}: {message}"
                for row, message in _file_findings(path, lines)
            )
        except (tokenize.TokenError, SyntaxError, yaml.YAMLError) as exc:
            violations.append(f"{rel}: could not tokenize source: {exc}")

    skipped = report_unreadable(unreadable)
    found = report(
        "Quiet / hook-skip flag drift detected:",
        violations,
        f"{len(violations)} violation(s). The user-level CLAUDE.md bans "
        "--quiet/-q/--silent project-wide: logs exist to be read. Hook-skip flags "
        "(--no-verify, --no-gpg-sign, -c commit.gpgsign=false) need "
        "explicit user authorization. Add '# allow-quiet: <reason>' on "
        "the line for a documented exception.",
    )
    return max(skipped, found)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
