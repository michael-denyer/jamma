"""Exercise the local PR guard with synthetic drafts and a fake GitHub CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.tier0

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gh_pr.py"
_WORKSPACE = "https://adb-0.0.azuredatabricks.net/?o=0#job/0/run/0"
_BENCHMARK = (
    "Synthetic workload: 100,000 samples.\nWall time: 58.47 s. Peak RSS: 91 GB.\n"
    "[Runtime docs](https://docs.databricks.com/)\n"
)


@pytest.fixture
def pr_tools(tmp_path):
    """Use a fake prek runner that calls the real check, and record gh calls."""
    prek = tmp_path / "prek"
    prek.write_text(
        "#!/usr/bin/env python3\n"
        "import os, subprocess, sys\n"
        "assert 'SKIP' not in os.environ\n"
        "assert sys.argv[1:-1] == [\n"
        "    'run', 'check-pr-metadata', '--config', 'scripts/pr-prek.yaml',\n"
        "    '--hook-stage', 'manual', '--files',\n"
        "]\n"
        "sys.exit(subprocess.call([\n"
        "    sys.executable, 'scripts/gh_pr.py', 'check', sys.argv[-1],\n"
        "]))\n",
        encoding="utf-8",
    )
    prek.chmod(0o700)
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "assert os.environ['GH_PROMPT_DISABLED'] == '1'\n"
        "body = sys.stdin.read() if '--body-file' in sys.argv else None\n"
        "Path(os.environ['TEST_GH_RECORD']).write_text(\n"
        "    json.dumps([sys.argv[1:], body]), encoding='utf-8'\n"
        ")\n",
        encoding="utf-8",
    )
    gh.chmod(0o700)
    record = tmp_path / "gh-record.json"
    env = {
        **os.environ,
        "PATH": os.pathsep.join((str(tmp_path), os.environ["PATH"])),
        "TEST_GH_RECORD": str(record),
    }
    return env, record


def _run(*args, env=None, input_text=None):
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        capture_output=True,
        check=False,
        env=env,
        input=input_text,
        text=True,
    )


@pytest.mark.parametrize(
    "detail",
    [
        _WORKSPACE,
        "https://example-workspace.cloud.databricks.com/#job/0",
        "https://0.0.gcp.databricks.com/#job/0",
        "https://example-workspace.databricks.com/?view=jobs&amp;o=0",
        "https://adb-0%2e0%2eazuredatabricks%2enet/",
        "dbfs:/synthetic-workspace/output.txt",
        "/Volumes/synthetic-catalog/synthetic-schema/benchmarks/results.json",
        "dapi" + "0" * 32,
    ],
)
def test_check_rejects_synthetic_private_details_without_echoing_them(tmp_path, detail):
    draft = tmp_path / "draft.md"
    draft.write_text(f"Run information follows.\n<!-- {detail} -->", encoding="utf-8")

    result = _run("check", str(draft))

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == "PR blocked: private Databricks details detected.\n"


@pytest.mark.parametrize("operation", ["create", "edit"])
@pytest.mark.parametrize("location", ["title", "body"])
def test_wrapper_blocks_gh_if_title_or_body_contains_workspace(
    pr_tools, operation, location
):
    env, record = pr_tools
    args = [operation] if operation == "create" else [operation, "123"]
    title = _WORKSPACE if location == "title" else "Benchmark results"
    body = _WORKSPACE if location == "body" else _BENCHMARK

    result = _run(*args, "--title", title, "--body-file", "-", env=env, input_text=body)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == "PR blocked: private Databricks details detected.\n"
    assert not record.exists()


def test_create_sends_the_checked_title_and_file(pr_tools, tmp_path):
    env, record = pr_tools
    draft = tmp_path / "body.md"
    draft.write_text(_BENCHMARK, encoding="utf-8")

    result = _run(
        "create", "-t", "Benchmark results", "-F", str(draft), "--draft", env=env
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(record.read_text(encoding="utf-8")) == [
        ["pr", "create", "--draft", "--title=Benchmark results", "--body-file", "-"],
        _BENCHMARK,
    ]


def test_edit_sends_a_checked_body_from_stdin(pr_tools):
    env, record = pr_tools

    result = _run("edit", "123", "-F", "-", env=env, input_text=_BENCHMARK)

    assert result.returncode == 0, result.stderr
    assert json.loads(record.read_text(encoding="utf-8")) == [
        ["pr", "edit", "123", "--body-file", "-"],
        _BENCHMARK,
    ]


def test_title_only_edit_leaves_the_body_out(pr_tools):
    env, record = pr_tools

    result = _run("edit", "123", "-t", "Benchmark results", env=env)

    assert result.returncode == 0, result.stderr
    assert json.loads(record.read_text(encoding="utf-8")) == [
        ["pr", "edit", "123", "--title=Benchmark results"],
        None,
    ]


def test_wrapper_fails_closed_on_an_unreadable_draft(pr_tools, tmp_path):
    env, record = pr_tools
    draft = tmp_path / "draft.md"
    draft.write_bytes(b"\xff" + _WORKSPACE.encode("utf-8"))

    result = _run("edit", "123", "-F", str(draft), env=env)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == "PR blocked: could not read the draft as UTF-8.\n"
    assert not record.exists()


def test_wrapper_does_not_honor_a_skip_for_the_pr_check(pr_tools):
    env, record = pr_tools

    result = _run(
        "edit",
        "123",
        "-F",
        "-",
        env={**env, "SKIP": "check-pr-metadata"},
        input_text=_WORKSPACE,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == "PR blocked: private Databricks details detected.\n"
    assert not record.exists()


def test_wrapper_does_not_echo_invalid_arguments(pr_tools):
    env, record = pr_tools

    result = _run("edit", "123", "--body", _WORKSPACE, env=env)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "Invalid PR command. Run python3 scripts/gh_pr.py --help.\n"
    assert not record.exists()
