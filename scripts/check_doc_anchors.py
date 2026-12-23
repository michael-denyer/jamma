#!/usr/bin/env python3
"""Verify that the docs and formal models point at what they name.

Markdown ``path#Lnnn`` anchors
------------------------------

``docs/CODEMAP.md`` navigates the tree with most of the 94 links of the form
``[memory.py:327](../src/jamma/core/memory.py#L327)``. Nothing kept those line
numbers honest, so they rotted: at 7.2.0 fifty-three of them were wrong, some by
hundreds of lines (``MemoryBreakdown`` was listed at 154 and sat at 271). A
reader following one lands in the middle of an unrelated function and has no
signal that the map is stale. Neither lychee nor markdownlint catches this,
because the *file* resolves; only the line is wrong.

Three checks, in increasing strength:

1. The target file exists.
2. The line number is within the file.
3. The line is the definition it claims to be. When the surrounding table row
   names a symbol in backticks, that exact symbol must be defined on that line.
   When it names no symbol (the Quick Navigation tables link a bare filename),
   the line must at least define *something*, since every anchor in these docs
   points at a ``def``, ``class``, or module-level constant.

Python targets resolve through ``ast``, so the check is exact rather than a
grep. C targets fall back to a definition-shaped regex. Targets that are neither
get checks 1 and 2 only, because "definition" means nothing in a ``.toml``.

What a passing run does *not* prove
-----------------------------------

Check 3 has to work out which symbol an anchor means, and for CODEMAP's tables
that is a guess. Those rows label the link ``file.py:123`` and put the symbol in
a separate column, so ``_wanted_symbol`` takes the first plausible backticked
name in the row. A row naming two symbols can therefore be checked against the
wrong one, which passes when that other symbol happens to sit on the anchored
line and fails misleadingly when it does not.

So a green run means "no anchor is provably wrong", not "every anchor is
provably right". Closing the gap means labelling each link with its own symbol,
``[compute_kinship](../src/jamma/pipeline_kinship.py#L33)``, at which point the
label alone is authoritative and the row never has to be consulted. That is a
change to roughly 120 links across the docs and has not been made.

Citations in the formal models
------------------------------

The models in ``tla/`` and ``lean/Model/``, their mutation and matrix files, and
``docs/formal-*.md`` cite code in prose, where nothing can check a line number.
They cite it by name instead, as
``src/jamma/utils/atomic_publish.py::OutputBatch.stage``: the repo-relative path,
``::``, and the qualified name. The name must be defined in that file.

A line number fails, whether it follows a filename, stands alone after a colon or
is written as "line 52" or ``#L52``, unless an ``@`` suffix pins it to the commit
it was read at, as in ``loco_workers.py:131-132@6ac76bd``. A commit named
elsewhere in the file pins nothing. The hash is not looked up, because a CI clone
may not hold it. A markdown link to ``#L52`` is left to the anchor check. The
patterns cannot tell an ordinary range such as ``10-20`` from a citation.

A ``::`` after a filename fails when no name can be read from it, or when the
file is of a kind whose names are not checked.

``UNCONVERTED`` caps the line citations a file may still hold. It fails once that
file has none left, so that the entry is removed.

Usage:
  python3 scripts/check_doc_anchors.py
"""

from __future__ import annotations

import ast
import keyword
import re
import sys
from functools import cache
from pathlib import Path

from _lint_common import (
    read_batch,
    read_lines,
    repo_root,
    report,
    report_unreadable,
    tracked_files,
)

SKIP_FILES: frozenset[str] = frozenset({"LICENSE.md"})

PY_SUFFIXES: frozenset[str] = frozenset({".py", ".pyi"})
C_SUFFIXES: frozenset[str] = frozenset({".c", ".h"})

FORMAL_PATHSPECS = (
    "tla/*.tla",
    "tla/*.matrix",
    "tla/*.mutations",
    "lean/Model/*.lean",
    "lean/Model/*.mutations",
    "docs/formal-*.md",
)
UNCONVERTED: dict[str, int] = {"tla/LocoWorkers.tla": 5}

LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+?)#L(\d+)\)")
BACKTICKED = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)(?:\(\))?`")
FILENAME_LIKE = re.compile(r"/|\.(?:py|pyi|c|h|md|toml|yml|yaml|sh|json|txt)$")
C_DEFINITION = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_ *]*\b(?P<fn>[A-Za-z_][A-Za-z0-9_]*)\s*\("
    r"|\s*#\s*define\s+(?P<macro>[A-Za-z_][A-Za-z0-9_]*)\b"
    r"|\s*(?:typedef\s+)?struct\s+(?P<struct>[A-Za-z_][A-Za-z0-9_]*))"
)
LINE_CITATION = re.compile(
    r"(?:[\w./-]+\.(?:py|pyi|c|h|cpp|sh|lean|tla|md|toml|ya?ml):\d+(?:-\d+)?"
    r"|#L\d+(?:-L?\d+)?"
    r"|::[\w.]+:\d+(?:-\d+)?"
    r"|(?<![\w.:/\[\\-]):\d+(?:-\d+)?"
    r"|\b(?i:lines?)\s+\d+(?:-\d+)?"
    r"|\bat\s+\d{3,}(?:-\d+)?"
    r"|(?<![\w.:#+-])\d{2,}-\d{2,}(?![\w-]|\.\d)"
    r"|(?<!\S)\(\d{3,}\))"
    r"(?!\w)(?P<pin>@[0-9a-f]{7,40}\b)?"
)
SYMBOL_CITATION = re.compile(
    r"(?<![\w./-])(?P<path>[\w./-]+\.(?:py|pyi|c|h|cpp))"
    r"::(?P<name>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)"
)
UNCHECKABLE_CITATION = re.compile(
    r"(?<![\w./-])[\w./-]+\."
    r"(?:(?:py|pyi|c|h|cpp)(?:`::|::(?![A-Za-z_]))|(?:sh|lean|tla)`?::)"
)


def _python_definitions(source: str, path: Path) -> dict[int, set[str]]:
    """Map each definition line to the names defined there."""
    out: dict[int, set[str]] = {}
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            out.setdefault(node.lineno, set()).add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out.setdefault(node.lineno, set()).add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out.setdefault(node.lineno, set()).add(node.target.id)
    return out


def _c_definition_at(line: str) -> str | None:
    match = C_DEFINITION.match(line)
    if match is None:
        return None
    return match.group("fn") or match.group("macro") or match.group("struct")


def _python_qualnames(source: str) -> set[str]:
    """Return the dotted names defined in Python source.

    Classes and functions at any depth, and assignments in a module or class body.
    """
    names: set[str] = set()

    def walk(node: ast.AST, prefix: str, in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                names.add(prefix + child.name)
                is_function = not isinstance(child, ast.ClassDef)
                walk(child, f"{prefix}{child.name}.", is_function)
                continue
            if isinstance(child, ast.Assign | ast.AnnAssign) and not in_function:
                targets = (
                    child.targets if isinstance(child, ast.Assign) else [child.target]
                )
                names.update(prefix + t.id for t in targets if isinstance(t, ast.Name))
            walk(child, prefix, in_function)

    walk(ast.parse(source), "", False)
    return names


@cache
def _cited_names(target: Path) -> set[str]:
    """Return the names a ``path::name`` citation of ``target`` may use."""
    lines = read_lines(target, errors="replace")
    if target.suffix in PY_SUFFIXES:
        return _python_qualnames("\n".join(lines))
    return {name for line in lines if (name := _c_definition_at(line))}


def _check_citations(rel: str, text: str, root: Path) -> tuple[list[str], int]:
    """Check one formal file's citations.

    Args:
        rel: Repo-relative path of the file.
        text: Its whole content, so that a citation may wrap onto the next line.
        root: Repository the cited paths are relative to.

    Returns:
        A description of each problem, and the number of ``path::name`` citations.
    """

    def where(match: re.Match[str]) -> str:
        line = text.count("\n", 0, match.start()) + 1
        return f"{rel}:{line}"

    if rel.endswith(".md"):
        text = LINK.sub(r"[\1]", text)
    problems = [
        f"{where(m)}: {m[0]!r} is not a citation that can be checked"
        for m in UNCHECKABLE_CITATION.finditer(text)
    ]
    numbered = [m for m in LINE_CITATION.finditer(text) if not m["pin"]]
    if len(numbered) > UNCONVERTED.get(rel, 0):
        problems += [
            f"{where(m)}: line citation {' '.join(m[0].split())!r}" for m in numbered
        ]
    elif rel in UNCONVERTED and not numbered:
        problems.append(f"{rel}: has no line citation left; drop it from UNCONVERTED")

    named = list(SYMBOL_CITATION.finditer(text))
    for match in named:
        target = root / match["path"]
        if not target.is_file():
            problems.append(f"{where(match)}: {match['path']} does not exist")
        elif match["name"] not in _cited_names(target):
            problems.append(
                f"{where(match)}: `{match['name']}` is not defined in {match['path']}"
            )
    return problems, len(named)


def _symbol_candidates(text: str) -> list[str]:
    """Backticked names in ``text`` that could plausibly be a code symbol.

    Filenames and language keywords are dropped. A row like "uses
    ``raise RuntimeError``, not bare ``assert``" names no symbol at all, and
    saying so is better than guessing ``assert``.
    """
    out = []
    for raw in BACKTICKED.findall(text):
        if FILENAME_LIKE.search(raw) or keyword.iskeyword(raw):
            continue
        out.append(raw)
    return out


def _wanted_symbol(label: str, row: str) -> str | None:
    """The symbol an anchor claims to point at, if the prose names one.

    The link label wins when it names one, because that is the tightest binding
    between the link and a name. CODEMAP's tables instead label links
    ``file.py:123`` and put the symbol in the row's Component column, so fall
    back to the row.

    Taking the first candidate from the row is a guess, not a derivation. A row
    that names two symbols may be checked against the wrong one. See "What a
    passing run does not prove" in the module docstring.
    """
    for source in (label, row):
        candidates = _symbol_candidates(source)
        if candidates:
            return candidates[0].split(".")[-1]
    return None


def _markdown_files() -> list[Path]:
    """Every committed markdown file this repo is responsible for."""
    return [p for p in tracked_files("*.md") if p.name not in SKIP_FILES]


def _check_anchor(
    doc: Path, doc_line: int, label: str, rel: str, want: int, row: str, root: Path
) -> str | None:
    """Return a problem description, or None when the anchor is sound."""
    where = f"{doc.relative_to(root)}:{doc_line}"
    target = (doc.parent / rel).resolve()
    if not target.exists():
        return f"{where}: {rel} does not exist"

    lines = read_lines(target, errors="replace")
    if want > len(lines):
        return (
            f"{where}: {rel}#L{want} is past the end of the file ({len(lines)} lines)"
        )

    if target.suffix in PY_SUFFIXES:
        by_line = _python_definitions("\n".join(lines), target)
    elif target.suffix in C_SUFFIXES:
        by_line = {}
        for n, text in enumerate(lines, start=1):
            name = _c_definition_at(text)
            if name is not None:
                by_line.setdefault(n, set()).add(name)
    else:
        return None

    names_here = by_line.get(want, set())
    first_line_of: dict[str, int] = {}
    for line_no in sorted(by_line):
        for name in by_line[line_no]:
            first_line_of.setdefault(name, line_no)

    symbol = _wanted_symbol(label, row)
    if symbol is not None:
        if symbol in names_here:
            return None
        real = first_line_of.get(symbol)
        if real is None:
            return f"{where}: `{symbol}` is not defined anywhere in {rel}"
        return f"{where}: `{symbol}` is at {rel}#L{real}, not #L{want}"

    if not names_here:
        return (
            f"{where}: {rel}#L{want} is not a definition "
            f"({lines[want - 1].strip()[:50]!r})"
        )
    return None


def main() -> int:
    root = repo_root()
    lines_by_path, unreadable = read_batch(_markdown_files(), root=root)
    problems: list[str] = []
    anchors = 0

    for doc, rows in lines_by_path.items():
        for doc_line, row in enumerate(rows, start=1):
            for label, rel, anchor in LINK.findall(row):
                anchors += 1
                problem = _check_anchor(
                    doc, doc_line, label, rel, int(anchor), row, root
                )
                if problem is not None:
                    problems.append(problem)

    formal, unread_formal = read_batch(tracked_files(*FORMAL_PATHSPECS), root=root)
    bad_citations: list[str] = []
    symbols = 0
    for path, rows in formal.items():
        found, count = _check_citations(
            path.relative_to(root).as_posix(), "\n".join(rows), root
        )
        bad_citations += found
        symbols += count

    # stdout, not stderr: this lint has always reported there, and its
    # tests read result.stdout.
    status = max(
        report_unreadable(sorted({*unreadable, *unread_formal})),
        report(
            f"Stale documentation anchors ({len(problems)} of {anchors} checked):\n",
            problems,
            "Each anchor should point at the line where its symbol is defined.\n"
            "Fix the line number, or the symbol name, or drop the anchor.",
            stream=sys.stdout,
        ),
        report(
            f"Bad code citations in the formal models ({len(bad_citations)}):\n",
            bad_citations,
            "Cite code as path::qualified.name, not by line number.\n"
            "To cite a line of an old revision, append @<commit>.\n"
            "Reword a number that is not a line, for example '10 to 20'.",
            stream=sys.stdout,
        ),
    )
    if status == 0:
        print(f"check_doc_anchors: {anchors} anchors and {symbols} symbol citations OK")
    return status


if __name__ == "__main__":
    sys.exit(main())
