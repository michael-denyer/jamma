#!/usr/bin/env python3
"""Ban new code comments, ratcheting the existing ones down to zero.

Code says what it does and docstrings say what it is for. Rationale that is
neither belongs in an ADR under ``docs/adr/``. A comment is any ``#`` comment
in Python or shell, or any ``//`` or ``/* */`` comment in C and C++. Docstrings
are not comments.

Directive comments that a tool reads are exempt: ``# type: ignore``,
``# noqa``, ``# pragma:``, ``# pyrefly:``, ``# fmt:``, ``# ruff:``, shebangs,
``shellcheck`` directives, and this repo's own lint escape hatches
(``allow-compile-flag-literal``, ``allow-home-path``, ``allow-patch``,
``allow-quiet``, and the ``# justified:`` marker on long test timeouts).

``scripts/comment_baseline.json`` records the comment lines each file still
carries. The check fails when a file has more comment lines than its baseline,
and also when it has fewer, so every deletion is locked in by lowering the
baseline in the same commit. ``--update-baseline`` lowers counts and refuses
to raise one.

Modes:
    (none)              Ratchet check against the baseline.
    --update-baseline   Rewrite the baseline from the tree. Never raises a count.
    --extract OUT       Write every comment block as JSON lines, with context.
    --delete IDS        Delete the blocks whose ids are listed in IDS.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

from _lint_common import display_path, repo_root, report, tracked_files

PATHSPECS = ("*.py", "*.pyi", "*.c", "*.h", "*.cpp", "*.sh")
BASELINE = Path("scripts/comment_baseline.json")
CONTEXT_LINES = 6

DIRECTIVE = re.compile(
    r"#\s*(type:|noqa\b|pragma:|pyrefly:|fmt:|ruff:|nosec\b|pylint:|mypy:|pyright:"
    r"|isort:|justified\b)"
    r"|^#!|coding[:=]|shellcheck\s"
    r"|allow-(compile-flag-literal|home-path|patch|quiet)\b"
)
REASONED = re.compile(r"allow-[a-z-]+\s*:|#\s*justified\b")
HEREDOC = re.compile(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?")


@dataclass(frozen=True)
class Comment:
    """One comment span, 1-based lines and 0-based columns, end exclusive."""

    start_line: int
    start_col: int
    end_line: int
    end_col: int


@dataclass(frozen=True)
class Block:
    """Adjacent full-line comments, or one inline comment, deleted as a unit."""

    path: str
    comments: tuple[Comment, ...]
    full_line: bool

    @property
    def start_line(self) -> int:
        return self.comments[0].start_line

    @property
    def end_line(self) -> int:
        return self.comments[-1].end_line

    def text(self, lines: list[str]) -> str:
        return "\n".join(_span_text(lines, c) for c in self.comments)

    def block_id(self, lines: list[str]) -> str:
        digest = hashlib.sha256(self.text(lines).encode()).hexdigest()[:8]
        return f"{self.path}:{self.start_line}:{digest}"


def _span_text(lines: list[str], c: Comment) -> str:
    if c.start_line == c.end_line:
        return lines[c.start_line - 1][c.start_col : c.end_col]
    parts = [lines[c.start_line - 1][c.start_col :]]
    parts.extend(lines[c.start_line : c.end_line - 1])
    parts.append(lines[c.end_line - 1][: c.end_col])
    return "\n".join(parts)


def python_comments(source: str) -> list[Comment]:
    """Return every non-directive ``#`` comment in Python source.

    A directive's reason may wrap onto the full-line comments directly below
    it. Those continuation lines belong to the directive and are exempt too.
    """
    found = []
    lines = source.split("\n")
    directive_row = -1
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        row, col = tok.start
        full_line = not lines[row - 1][:col].strip()
        if full_line and row == directive_row + 1:
            directive_row = row
            continue
        if DIRECTIVE.search(tok.string):
            directive_row = row if full_line and REASONED.search(tok.string) else -1
            continue
        found.append(Comment(row, col, row, col + len(tok.string)))
    return found


def shell_comments(source: str) -> list[Comment]:
    """Return full-line ``#`` comments in shell source, skipping heredoc bodies."""
    found = []
    terminator = None
    for row, line in enumerate(source.splitlines(), start=1):
        if terminator is not None:
            if line.strip() == terminator:
                terminator = None
            continue
        stripped = line.lstrip()
        if stripped.startswith("#") and not DIRECTIVE.search(stripped):
            col = len(line) - len(stripped)
            found.append(Comment(row, col, row, len(line)))
            continue
        match = HEREDOC.search(line)
        if match and not stripped.startswith("#"):
            terminator = match.group(1)
    return found


def c_comments(source: str) -> list[Comment]:
    """Return every ``//`` and ``/* */`` comment in C or C++ source.

    String and character literals are skipped, so ``"//"`` and ``'/'`` are
    code. Raw string literals are not recognised; the tree has none.
    """
    found = []
    lines = source.split("\n")
    row, col = 0, 0

    def peek(r: int, c: int) -> str:
        return lines[r][c] if c < len(lines[r]) else "\n"

    while row < len(lines):
        ch = peek(row, col)
        nxt = peek(row, col + 1) if ch != "\n" else ""
        if ch == "\n":
            row, col = row + 1, 0
        elif ch in "\"'":
            col += 1
            while row < len(lines):
                cur = peek(row, col)
                if cur == "\\":
                    col += 2
                elif cur == ch:
                    col += 1
                    break
                elif cur == "\n":
                    break
                else:
                    col += 1
        elif ch == "/" and nxt == "/":
            found.append(Comment(row + 1, col, row + 1, len(lines[row])))
            row, col = row + 1, 0
        elif ch == "/" and nxt == "*":
            start = (row, col)
            col += 2
            while row < len(lines):
                at = lines[row].find("*/", col)
                if at >= 0:
                    col = at + 2
                    break
                row, col = row + 1, 0
            found.append(Comment(start[0] + 1, start[1], row + 1, col))
        else:
            col += 1
    return found


def _is_full_line(lines: list[str], c: Comment) -> bool:
    before = lines[c.start_line - 1][: c.start_col]
    after = lines[c.end_line - 1][c.end_col :]
    return not before.strip() and not after.strip()


def comments_for(path: Path, source: str) -> list[Comment]:
    """Dispatch to the lexer for the file's language."""
    if path.suffix in {".py", ".pyi"}:
        return python_comments(source)
    if path.suffix == ".sh":
        return shell_comments(source)
    return c_comments(source)


def blocks_for(rel: str, lines: list[str], comments: list[Comment]) -> list[Block]:
    """Group adjacent full-line comments into blocks; inline ones stand alone."""
    blocks: list[Block] = []
    run: list[Comment] = []
    for c in comments:
        if not _is_full_line(lines, c):
            if run:
                blocks.append(Block(rel, tuple(run), True))
                run = []
            blocks.append(Block(rel, (c,), False))
            continue
        if run and c.start_line != run[-1].end_line + 1:
            blocks.append(Block(rel, tuple(run), True))
            run = []
        run.append(c)
    if run:
        blocks.append(Block(rel, tuple(run), True))
    return blocks


def comment_line_count(comments: list[Comment]) -> int:
    """Count the distinct source lines that carry a comment."""
    return len({r for c in comments for r in range(c.start_line, c.end_line + 1)})


def scan(root: Path) -> dict[str, tuple[list[str], list[Block], int]]:
    """Map each tracked code file to its lines, blocks and comment-line count."""
    result = {}
    for path in tracked_files(*PATHSPECS, root=root):
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        lines = source.split("\n")
        comments = comments_for(path, source)
        rel = display_path(path, root)
        result[rel] = (
            lines,
            blocks_for(rel, lines, comments),
            comment_line_count(comments),
        )
    return result


def delete_blocks(lines: list[str], blocks: list[Block]) -> list[str]:
    """Return ``lines`` with every comment in ``blocks`` removed.

    A line left blank by the removal is dropped. When dropping a full-line
    block leaves two blank lines touching, one of them goes too.
    """
    out = list(lines)
    spans = sorted(
        (c for b in blocks for c in b.comments),
        key=lambda c: (c.start_line, c.start_col),
    )
    for c in reversed(spans):
        first, last = c.start_line - 1, c.end_line - 1
        before = out[first][: c.start_col]
        after = out[last][c.end_col :]
        if before.strip() and after.strip():
            joined = before.rstrip() + " " + after.lstrip()
        elif before.strip():
            joined = before.rstrip()
        else:
            joined = before + after.lstrip() if after.strip() else ""
        if joined:
            out[first : last + 1] = [joined]
            continue
        del out[first : last + 1]
        if (
            0 < first < len(out)
            and not out[first - 1].strip()
            and not out[first].strip()
        ):
            del out[first]
    return out


def load_baseline(root: Path) -> dict[str, int]:
    path = root / BASELINE
    return json.loads(path.read_text()) if path.exists() else {}


def write_baseline(root: Path, counts: dict[str, int]) -> None:
    payload = {k: v for k, v in sorted(counts.items()) if v}
    (root / BASELINE).write_text(json.dumps(payload, indent=1) + "\n")


def check(root: Path) -> int:
    baseline = load_baseline(root)
    counts = {rel: n for rel, (_, _, n) in scan(root).items()}
    violations = []
    for rel in sorted(set(counts) | set(baseline)):
        have, allowed_n = counts.get(rel, 0), baseline.get(rel, 0)
        if have > allowed_n:
            violations.append(
                f"{rel}: {have} comment lines, baseline allows {allowed_n}"
            )
        elif have < allowed_n:
            violations.append(
                f"{rel}: {have} comment lines, below its baseline of {allowed_n}"
            )
    return report(
        "Comment ratchet failed:",
        violations,
        "New comments are banned; move rationale to docs/adr/ and delete the "
        "comment. A file below its baseline needs the lower count locked in: "
        "run scripts/check_no_comments.py --update-baseline and commit the result.",
    )


def update_baseline(root: Path) -> int:
    baseline = load_baseline(root)
    counts = {rel: n for rel, (_, _, n) in scan(root).items()}
    raised = [
        f"{rel}: {n} comment lines, baseline allows {baseline.get(rel, 0)}"
        for rel, n in sorted(counts.items())
        if n > baseline.get(rel, 0)
    ]
    if raised and (root / BASELINE).exists():
        return report(
            "Refusing to raise the comment baseline:",
            raised,
            "Delete the new comments instead.",
        )
    write_baseline(root, counts)
    return 0


def _marker(block: Block, row: int) -> str:
    return ">" if block.start_line <= row <= block.end_line else " "


def extract(root: Path, out: Path) -> int:
    with out.open("w") as fh:
        for rel, (lines, blocks, _) in scan(root).items():
            for b in blocks:
                lo = max(0, b.start_line - 1 - CONTEXT_LINES)
                hi = min(len(lines), b.end_line + CONTEXT_LINES)
                record = {
                    "id": b.block_id(lines),
                    "path": rel,
                    "start_line": b.start_line,
                    "end_line": b.end_line,
                    "full_line": b.full_line,
                    "text": b.text(lines),
                    "context": "\n".join(
                        f"{i + 1:>5}{_marker(b, i + 1)} {lines[i]}"
                        for i in range(lo, hi)
                    ),
                }
                fh.write(json.dumps(record) + "\n")
    return 0


def delete(root: Path, ids_file: Path) -> int:
    wanted = {
        line.strip() for line in ids_file.read_text().splitlines() if line.strip()
    }
    found = set()
    for rel, (lines, blocks, _) in scan(root).items():
        chosen = [b for b in blocks if b.block_id(lines) in wanted]
        if not chosen:
            continue
        found.update(b.block_id(lines) for b in chosen)
        (root / rel).write_text(
            "\n".join(delete_blocks(lines, chosen)), encoding="utf-8"
        )
    missing = sorted(wanted - found)
    return report(
        "Ids not found in the tree (stale extract, or already deleted):",
        missing,
        "Re-run --extract against the current tree.",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--update-baseline", action="store_true")
    mode.add_argument("--extract", type=Path, metavar="OUT")
    mode.add_argument("--delete", type=Path, metavar="IDS")
    args = parser.parse_args(argv)
    root = repo_root()
    if args.update_baseline:
        return update_baseline(root)
    if args.extract:
        return extract(root, args.extract)
    if args.delete:
        return delete(root, args.delete)
    return check(root)


if __name__ == "__main__":
    sys.exit(main())
