#!/usr/bin/env python3
"""Keep compiler flags in jamma._build_support.build_models.

Check the four build entry points and runtime loader without executing them.
Python parses adjacent literals as one string. Fold literal additions and
match interpolated options against the known flag set when the option stem
is explicit, as in ``f"-O{level}"``. Names and function calls remain opaque.

A comment containing ``allow-compile-flag-literal`` can exempt an expression
on that line or on the line immediately below a standalone comment.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from fnmatch import fnmatchcase
from glob import escape
from pathlib import Path

from _lint_common import (
    allowed,
    display_path,
    read_batch,
    repo_root,
    report,
    report_unreadable,
)

FLAGS: set[str] = {
    "-O0",
    "-O1",
    "-O2",
    "-O3",
    "-ftree-vectorize",
    "-fno-fast-math",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-fno-finite-math-only",
    "-funroll-loops",
    "-fopenmp",
    "-march=native",
    "-mtune=native",
    "-std=c99",
    "-std=c11",
    "-std=c17",
    "-std=c++17",
    "-shared",
    "-pthread",
    "-fsanitize=address",
    "-fsanitize=undefined",
    "-fsanitize=address,undefined",
    "-fno-omit-frame-pointer",
    "-shared-libasan",
}

TARGETS: list[str] = [
    "hatch_build.py",
    "src/jamma/jlinalg/_compile_jlinalg.py",
    "src/jamma/lmm/_compile_accel.py",
    "src/jamma/_native.py",
    "src/jamma/io/_compile_matrix_text.py",
]

ALLOW_MARKER = "allow-compile-flag-literal"


def _string_pattern(node: ast.expr) -> str | None:
    """Treat only interpolated fields as wildcards. Escape all literal text."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return escape(node.value)
    if isinstance(node, ast.JoinedStr):
        return "".join(
            escape(part.value)
            if isinstance(part, ast.Constant) and isinstance(part.value, str)
            else "*"
            for part in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _string_pattern(node.left)
        right = _string_pattern(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _flag_expressions(node: ast.AST) -> Iterator[ast.expr]:
    """Match each complete string once, including multi-line compositions."""
    if isinstance(node, ast.expr):
        pattern = _string_pattern(node)
        if pattern is not None:
            if (
                pattern.startswith("-")
                and not pattern.startswith("-*")
                and any(fnmatchcase(flag, pattern) for flag in FLAGS)
            ):
                yield node
            return
    for child in ast.iter_child_nodes(node):
        yield from _flag_expressions(child)


def main() -> int:
    root = repo_root()
    violations: list[str] = []

    present: list[Path] = []
    for target in TARGETS:
        path = root / target
        if path.exists():
            present.append(path)
        else:
            # Missing file is a separate problem — the cleanup plan may have
            # deleted something the lint expected. Surface it as a violation.
            violations.append(
                f"{target}: target file missing — "
                f"check_compile_flag_literals.py needs updating"
            )

    lines_by_path, unreadable = read_batch(present, root=root)
    for path, lines in lines_by_path.items():
        target = display_path(path, root)
        try:
            tree = ast.parse("\n".join(lines), filename=target)
        except SyntaxError as error:
            violations.append(f"{target}:{error.lineno}: {error.msg}")
            continue
        for expression in _flag_expressions(tree):
            i = expression.lineno - 1
            above_is_comment = i > 0 and lines[i - 1].lstrip().startswith("#")
            if allowed(lines, i, ALLOW_MARKER, window=1 if above_is_comment else 0):
                continue
            violations.append(
                f"{target}:{expression.lineno}: compile flag {ast.unparse(expression)} "
                "belongs in src/jamma/_build_support/build_models.py"
            )

    skipped = report_unreadable(unreadable)
    found = report(
        "Compile-flag drift detected:",
        violations,
        f"{len(violations)} violation(s). See docstring in "
        f"scripts/check_compile_flag_literals.py for rationale.",
    )
    return max(skipped, found)


if __name__ == "__main__":
    sys.exit(main())
