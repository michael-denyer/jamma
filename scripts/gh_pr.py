#!/usr/bin/env python3
"""Check a GitHub PR draft locally before creating or editing it."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from html import unescape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Never
from urllib.parse import unquote

_ROOT = Path(__file__).resolve().parents[1]
_PRIVATE_DATABRICKS = re.compile(
    r"\.(?:azuredatabricks\.net|(?:cloud|gcp)\.databricks\.com)\b"
    r"|\.databricks\.com/[^\s<>\"\x27)]*[?&]o=\d+\b"
    r"|\b(?:dbfs|abfss?|wasbs?|s3a?|gs):/"
    r"|/(?:Volumes|Workspace|dbfs|local_disk0)/"
    r"|\bdapi[a-z0-9]{32}\b",
    re.IGNORECASE | re.ASCII,
)


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        """Reject invalid arguments without printing their values."""
        self.exit(2, "Invalid PR command. Run python3 scripts/gh_pr.py --help.\n")


def _parse_args() -> argparse.Namespace:
    parser = _ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", allow_abbrev=False)
    create.add_argument("-t", "--title", required=True)
    create.add_argument("-F", "--body-file", required=True, help="Markdown file or -")
    create.add_argument("-B", "--base")
    create.add_argument("-H", "--head")
    create.add_argument("-d", "--draft", action="store_true")

    edit = commands.add_parser("edit", allow_abbrev=False)
    edit.add_argument("number", type=int)
    edit.add_argument("-t", "--title")
    edit.add_argument("-F", "--body-file", help="Markdown file or -")

    check = commands.add_parser("check", allow_abbrev=False)
    check.add_argument("draft", type=Path)
    return parser.parse_args()


def _check_draft(path: Path) -> int:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        print("PR blocked: could not read the draft as UTF-8.", file=sys.stderr)
        return 1
    if _PRIVATE_DATABRICKS.search(unquote(unescape(text))):
        print("PR blocked: private Databricks details detected.", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    """Run the offline hook or submit the checked draft via GitHub CLI."""
    args = _parse_args()
    if args.command == "check":
        return _check_draft(args.draft)

    gh = ["gh", "pr", args.command]
    if args.command == "create":
        if args.base is not None:
            gh.append(f"--base={args.base}")
        if args.head is not None:
            gh.append(f"--head={args.head}")
        if args.draft:
            gh.append("--draft")
    else:
        if args.number < 1 or (args.title is None and args.body_file is None):
            print("Provide a PR number and a title or body edit.", file=sys.stderr)
            return 2
        gh.append(str(args.number))

    if args.title is not None:
        if not args.title.strip():
            print("Provide a nonempty PR title.", file=sys.stderr)
            return 2
        gh.append(f"--title={args.title}")

    try:
        body = None
        if args.body_file is not None:
            if args.body_file == "-":
                body = sys.stdin.buffer.read()
            else:
                body = Path(args.body_file).read_bytes()
            gh.extend(["--body-file", "-"])

        with TemporaryDirectory(prefix="jamma-pr-") as directory:
            draft = Path(directory) / "draft.txt"
            draft.write_bytes("\n".join(gh).encode("utf-8") + b"\n" + (body or b""))
            hook_env = os.environ.copy()
            hook_env.pop("SKIP", None)
            result = subprocess.run(
                [
                    "prek",
                    "run",
                    "check-pr-metadata",
                    "--config",
                    "scripts/pr-prek.yaml",
                    "--hook-stage",
                    "manual",
                    "--files",
                    str(draft),
                ],
                cwd=_ROOT,
                env=hook_env,
                check=False,
            )
        if result.returncode:
            return result.returncode

        return subprocess.run(
            gh,
            input=body,
            cwd=_ROOT,
            env={**os.environ, "GH_PROMPT_DISABLED": "1"},
            check=False,
        ).returncode
    except (OSError, UnicodeError):
        print(
            "PR blocked: could not read the draft or run prek or gh.", file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
