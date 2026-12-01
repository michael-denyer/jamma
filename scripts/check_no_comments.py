#!/usr/bin/env python3
"""Ban new code comments, ratcheting the existing ones down to zero.

Code says what it does and docstrings say what it is for. A lasting decision
belongs in a tracked doc and a known shortcut in an issue; see
``docs/DEVELOPMENT.md`` § Code Style. A comment is any ``#`` comment
in Python or shell, or any ``//`` or ``/* */`` comment in C and C++. Docstrings
are not comments, and neither are C and C++ ``/** */`` doc comments, which are
C's docstrings.

Directive comments that a tool reads are exempt: ``# type: ignore``,
``# noqa``, ``# pragma:``, ``# pyrefly:``, ``# fmt:``, ``# ruff:``, shebangs,
``shellcheck`` directives, and this repo's own lint escape hatches
(``allow-compile-flag-literal``, ``allow-home-path``, ``allow-patch``,
``allow-quiet``, and the ``# justified:`` marker on long test timeouts).

``scripts/comment_baseline.json`` is a multiset of hashes, one per comment
line still allowed, keyed by the line's stripped text and not by its file, so
renaming or moving a file needs no baseline change. The check fails when a
comment line's text is not in the baseline, which covers both a new comment
and a reworded one. It also fails when the baseline lists lines the tree no
longer has, so every deletion is locked in by lowering the baseline in the
same commit. ``--update-baseline`` drops entries and refuses to add one.

Modes:
    (none)              Ratchet check against the baseline.
    --update-baseline   Rewrite the baseline from the tree. Never adds an entry.
    --extract OUT       Write every comment block as JSON lines, with context.
    --delete IDS        Delete the blocks whose ids are listed in IDS.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import re
import sys
import tokenize
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from _lint_common import display_path, repo_root, report, tracked_files

PATHSPECS = ("*.py", "*.pyi", "*.c", "*.h", "*.cpp", "*.sh")
BASELINE = Path("scripts/comment_baseline.json")
CONTEXT_LINES = 6

DIRECTIVE = re.compile(
    r"#\s*(type:|noqa\b|pragma:|pyrefly:|fmt:|ruff:|nosec\b|pylint:|mypy:|pyright:"
    r"|isort:|justified\b)"
    r"|^#!|shellcheck\s"
    r"|allow-(compile-flag-literal|home-path|patch|quiet)\b"
)
CODING = re.compile(r"^#.*?\bcoding[:=]\s*[-\w.]+")
REASONED = re.compile(r"allow-[a-z-]+\s*:|#\s*justified\b")
MAX_REASON_LINES = 3
HEREDOC_START = re.compile(r"(?<!<)<<(?!<)")
HEREDOC = re.compile(
    r"<<(-?)[ \t]*(?:'([^']*)'|\"([^\"\\]*)\"|([A-Za-z0-9_./:-]+))"
    r"(?=[ \t;&|()<>]|$)"
)
SHELL_WORD_BREAK = " \t;|&()"


class UnsupportedHeredoc(ValueError):
    """The scanner cannot establish the heredoc's payload boundaries safely."""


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
        source = "\n".join(lines[self.start_line - 1 : self.end_line])
        digest = hashlib.sha256(source.encode()).hexdigest()[:8]
        return f"{self.path}:{self.start_line}:{self.comments[0].start_col}:{digest}"


def _row_slices(lines: list[str], c: Comment) -> Iterator[tuple[int, str]]:
    """Yield ``(row, text)`` for the part of each line the comment covers."""
    for row in range(c.start_line, c.end_line + 1):
        lo = c.start_col if row == c.start_line else 0
        hi = c.end_col if row == c.end_line else len(lines[row - 1])
        yield row, lines[row - 1][lo:hi]


def _span_text(lines: list[str], c: Comment) -> str:
    return "\n".join(text for _, text in _row_slices(lines, c))


def python_comments(source: str) -> list[Comment]:
    """Return every non-directive ``#`` comment in Python source.

    A lint marker's reason may wrap onto up to ``MAX_REASON_LINES`` full-line
    comments directly below it. Those lines belong to the marker and are
    exempt too. A PEP 263 ``coding`` declaration counts as a directive only on
    the first two lines, where Python reads it.
    """
    found = []
    lines = source.split("\n")
    directive_row, reason_lines = -1, 0
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        row, col = tok.start
        full_line = not lines[row - 1][:col].strip()
        if full_line and row == directive_row + 1 and reason_lines < MAX_REASON_LINES:
            directive_row, reason_lines = row, reason_lines + 1
            continue
        coding = full_line and row <= 2 and CODING.match(tok.string)
        if coding or DIRECTIVE.search(tok.string):
            reasoned = full_line and REASONED.search(tok.string)
            directive_row, reason_lines = (row if reasoned else -1), 0
            continue
        found.append(Comment(row, col, row, col + len(tok.string)))
    return found


def shell_comments(source: str) -> list[Comment]:
    """Return every ``#`` comment in shell source.

    Quoting is tracked on a stack that carries across lines, so a ``#``
    inside a string, a ``$'...'`` string, or a quoted ``$(...)`` is text,
    while a ``#`` back at command level inside ``$(...)`` is a comment. A
    ``#`` starts a comment only at the start of a word, so ``$#`` and
    ``${#name}`` are code. Heredoc bodies are skipped; ``<<<`` is a
    here-string, not a heredoc. Complete simple or quoted delimiters are
    supported, including queued heredocs. Nested heredocs, combined or
    escaped delimiter quoting, and continued body lines fail closed.
    """
    found = []
    stack: list[str] = []
    heredocs: collections.deque[tuple[str, bool]] = collections.deque()
    in_heredoc = False
    for row, line in enumerate(source.split("\n"), start=1):
        if in_heredoc:
            if line.endswith("\\"):
                raise UnsupportedHeredoc(f"Continued heredoc body at line {row}")
            delimiter, strip_tabs = heredocs[0]
            if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                heredocs.popleft()
                in_heredoc = bool(heredocs)
            continue
        continued = False
        i = 0
        while i < len(line):
            ch = line[i]
            top = stack[-1] if stack else None
            if top not in {"'", "$'"} and line.startswith("$((", i):
                stack.extend(("arithmetic", "arithmetic"))
                i += 2
            elif top == "arithmetic":
                if line.startswith("$(", i):
                    stack.append("(")
                    i += 1
                elif ch == "(":
                    stack.append("arithmetic")
                elif ch == ")":
                    stack.pop()
            elif top == "'":
                if ch == "'":
                    stack.pop()
            elif top == "$'":
                if ch == "\\":
                    i += 1
                elif ch == "'":
                    stack.pop()
            elif top == '"':
                if ch == "\\":
                    continued = i == len(line) - 1
                    i += 1
                elif ch == '"':
                    stack.pop()
                elif line.startswith("$(", i):
                    stack.append("(")
                    i += 1
            elif ch == "\\":
                continued = i == len(line) - 1
                i += 1
            elif line.startswith("$'", i):
                stack.append("$'")
                i += 1
            elif line.startswith("((", i):
                stack.extend(("arithmetic", "arithmetic"))
                i += 1
            elif ch in "'\"(":
                stack.append(ch)
            elif ch == ")" and top == "(":
                stack.pop()
            elif ch == "#" and (i == 0 or line[i - 1] in SHELL_WORD_BREAK):
                if not DIRECTIVE.search(line[i:]):
                    found.append(Comment(row, i, row, len(line)))
                break
            elif ch == "<" and HEREDOC_START.match(line, i):
                match = HEREDOC.match(line, i)
                if stack or match is None:
                    raise UnsupportedHeredoc(
                        f"Unsupported heredoc syntax at line {row}"
                    )
                delimiter = next(s for s in match.groups()[1:] if s is not None)
                heredocs.append((delimiter, match.group(1) == "-"))
                i = match.end()
                continue
            i += 1
        if heredocs and not stack and not continued:
            in_heredoc = True
    return found


def c_comments(source: str) -> list[Comment]:
    """Return every ``//`` and ``/* */`` comment in C or C++ source.

    String and character literals are skipped, so ``"//"`` and ``'/'`` are
    code, including a string continued onto the next line by a backslash. A
    ``//`` comment ending in a backslash continues onto the next line, as the
    preprocessor splices it. A quote inside a numeric literal is a C++ digit
    separator; one after a prefix such as ``u8`` opens a character literal.

    A ``/** ... */`` block is a doc comment, C's docstring, and is exempt when
    it starts in column 0, nothing follows it on its last line, and the next
    line is a file-scope declaration starting in column 0. Anywhere else it is
    an ordinary comment. Raw string literals are not recognised; the tree has
    none.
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
        elif ch == "'" and _in_number(lines[row], col):
            col += 1
        elif ch in "\"'":
            col += 1
            while row < len(lines):
                cur = peek(row, col)
                if cur == "\\" and col + 1 >= len(lines[row]):
                    row, col = row + 1, 0
                elif cur == "\\":
                    col += 2
                elif cur == ch:
                    col += 1
                    break
                elif cur == "\n":
                    break
                else:
                    col += 1
        elif ch == "/" and nxt == "/":
            end = row
            while lines[end].endswith("\\") and end + 1 < len(lines):
                end += 1
            found.append(Comment(row + 1, col, end + 1, len(lines[end])))
            row, col = end + 1, 0
        elif ch == "/" and nxt == "*":
            start = (row, col)
            col += 2
            while row < len(lines):
                at = lines[row].find("*/", col)
                if at >= 0:
                    col = at + 2
                    break
                row, col = row + 1, 0
            comment = Comment(start[0] + 1, start[1], row + 1, col)
            if not _is_doc_comment(lines, comment):
                found.append(comment)
        else:
            col += 1
    return found


def _in_number(line: str, col: int) -> bool:
    """Whether the quote at ``col`` sits inside a numeric literal."""
    j = col
    while j > 0 and (line[j - 1].isalnum() or line[j - 1] in "'._"):
        j -= 1
    return j < col and line[j].isdigit()


def _is_doc_comment(lines: list[str], c: Comment) -> bool:
    """Whether a block comment is a ``/** */`` docstring above a declaration."""
    first, last = lines[c.start_line - 1], lines[c.end_line - 1]
    if c.start_col != 0 or not first.startswith("/**") or first.startswith("/**/"):
        return False
    if last[c.end_col :].strip() or c.end_line >= len(lines):
        return False
    below = lines[c.end_line]
    return bool(below) and not below[0].isspace() and below[0] not in "{}#/"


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
        full_line = _is_full_line(lines, c)
        if run and (not full_line or c.start_line != run[-1].end_line + 1):
            blocks.append(Block(rel, tuple(run), True))
            run = []
        if full_line:
            run.append(c)
        else:
            blocks.append(Block(rel, (c,), False))
    if run:
        blocks.append(Block(rel, tuple(run), True))
    return blocks


def comment_lines(lines: list[str], comments: list[Comment]) -> list[tuple[int, str]]:
    """Return ``(row, text)`` for each source line carrying a comment.

    The text is the comment portion of that line, stripped, with several
    comments on one line joined by a space.
    """
    pieces: dict[int, list[str]] = collections.defaultdict(list)
    for c in comments:
        for row, text in _row_slices(lines, c):
            pieces[row].append(text.strip())
    return [(row, " ".join(p)) for row, p in sorted(pieces.items())]


def line_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ScannedFile:
    """One tracked code file: its lines, comment blocks, and comment lines."""

    lines: list[str]
    blocks: list[Block]
    comment_lines: list[tuple[int, str]]


def scan(root: Path) -> dict[str, ScannedFile]:
    """Map each tracked code file to its lines, blocks and comment lines."""
    result = {}
    for path in tracked_files(*PATHSPECS, root=root):
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        lines = source.split("\n")
        rel = display_path(path, root)
        try:
            comments = comments_for(path, source)
        except UnsupportedHeredoc as error:
            raise UnsupportedHeredoc(f"{rel}: {error}") from error
        result[rel] = ScannedFile(
            lines, blocks_for(rel, lines, comments), comment_lines(lines, comments)
        )
    return result


def tree_lines(scanned: dict[str, ScannedFile]) -> dict[str, list[str]]:
    """Map each comment-line key to the ``path:row: text`` sites that carry it."""
    sites: dict[str, list[str]] = collections.defaultdict(list)
    for rel, f in scanned.items():
        for row, text in f.comment_lines:
            sites[line_key(text)].append(f"{rel}:{row}: {text}")
    return sites


def unbaselined(sites: dict[str, list[str]], baseline: dict[str, int]) -> list[str]:
    """Return the sites of every comment line the baseline does not admit.

    When a text occurs more often than the baseline allows, every site of
    that text is listed, since any one of them may be the new copy.
    """
    return [
        site
        for key, found in sorted(sites.items(), key=lambda kv: kv[1][0])
        if len(found) > baseline.get(key, 0)
        for site in found
    ]


def delete_blocks(lines: list[str], blocks: list[Block]) -> list[str]:
    """Return ``lines`` with every comment in ``blocks`` removed.

    Shell whitespace and newlines are retained because they can separate
    commands. In other languages, a line left blank by removal is dropped.
    When dropping a full-line block leaves two blank lines touching, one of
    them goes too.
    """
    out = list(lines)
    shell = any(Path(b.path).suffix == ".sh" for b in blocks)
    spans = sorted(
        (c for b in blocks for c in b.comments),
        key=lambda c: (c.start_line, c.start_col),
    )
    for c in reversed(spans):
        first, last = c.start_line - 1, c.end_line - 1
        before = out[first][: c.start_col]
        after = out[last][c.end_col :]
        if shell:
            out[first : last + 1] = [before + after]
            continue
        if before.strip() and after.strip():
            joined = before.rstrip() + " " + after.lstrip()
        elif before.strip():
            joined = before.rstrip()
        elif after.strip():
            joined = before + after.lstrip()
        else:
            joined = ""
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
        elif first == 0 and out and not out[0].strip():
            del out[0]
    return out


def load_baseline(root: Path) -> dict[str, int]:
    path = root / BASELINE
    return json.loads(path.read_text()) if path.exists() else {}


def write_baseline(root: Path, sites: dict[str, list[str]]) -> None:
    payload = {k: len(v) for k, v in sorted(sites.items())}
    (root / BASELINE).write_text(json.dumps(payload, indent=0) + "\n")


def check(root: Path) -> int:
    baseline = load_baseline(root)
    sites = tree_lines(scan(root))
    violations = [f"not in baseline: {s}" for s in unbaselined(sites, baseline)]
    gone = sum(max(0, n - len(sites.get(k, []))) for k, n in baseline.items())
    if gone:
        violations.append(
            f"{gone} baseline comment line(s) no longer in the tree; "
            "lower the baseline to lock the deletion in"
        )
    return report(
        "Comment ratchet failed:",
        violations,
        "New and reworded comments are banned. Put the content in a docstring, "
        "a tracked doc, or an issue, and delete the comment. After deleting "
        "comments, run scripts/check_no_comments.py --update-baseline and "
        "commit the result.",
    )


def update_baseline(root: Path) -> int:
    sites = tree_lines(scan(root))
    if (root / BASELINE).exists():
        added = unbaselined(sites, load_baseline(root))
        if added:
            return report(
                "Refusing to raise the comment baseline:",
                added,
                "Delete the new comments instead.",
            )
    write_baseline(root, sites)
    return 0


def _marker(block: Block, row: int) -> str:
    return ">" if block.start_line <= row <= block.end_line else " "


def extract(root: Path, out: Path) -> int:
    with out.open("w") as fh:
        for rel, scanned in scan(root).items():
            lines = scanned.lines
            for b in scanned.blocks:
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
    edits = {}
    found = set()
    for rel, scanned in scan(root).items():
        chosen = [b for b in scanned.blocks if b.block_id(scanned.lines) in wanted]
        if chosen:
            found.update(b.block_id(scanned.lines) for b in chosen)
            edits[rel] = delete_blocks(scanned.lines, chosen)
    missing = sorted(wanted - found)
    if missing:
        return report(
            "Ids not found in the tree (stale extract, or already deleted):",
            missing,
            "Nothing was deleted. Re-run --extract against the current tree.",
        )
    for rel, lines in edits.items():
        (root / rel).write_text("\n".join(lines), encoding="utf-8")
    return 0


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
    try:
        if args.update_baseline:
            return update_baseline(root)
        if args.extract:
            return extract(root, args.extract)
        if args.delete:
            return delete(root, args.delete)
        return check(root)
    except UnsupportedHeredoc as error:
        return report(
            "Cannot safely scan shell comments:",
            [str(error)],
            "No source files were changed. Simplify the heredoc before retrying.",
        )


if __name__ == "__main__":
    sys.exit(main())
