"""Tests for the composite-action CI setup ladder.

Asserts every workflow job routes through ``.github/actions/setup-jamma``
instead of copying the checkout-uv-python-sync-compile ladder inline. The
documented exceptions are ``fingerprint.yml`` and ``kinship-digest.yml``.
Each must build both sides (head and base) in one job and so cannot
delegate to a single composite-action call; their ``uv sync`` invocations
still carry ``--locked``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.tier0

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOWS_DIR = _REPO_ROOT / ".github" / "workflows"

_ALLOWED_BARE_UV_SYNC = frozenset({"fingerprint.yml", "kinship-digest.yml"})


def _iter_run_lines(step: dict) -> list[str]:
    run = step.get("run")
    if not run:
        return []
    return run.splitlines()


def _load_workflow(path: Path) -> dict:
    with path.open() as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def workflow_paths() -> list[Path]:
    paths = sorted(_WORKFLOWS_DIR.glob("*.yml"))
    assert paths, f"no workflow files found under {_WORKFLOWS_DIR}"
    return paths


def test_no_job_step_runs_uv_sync_outside_the_composite_action(workflow_paths):
    violations = []
    for path in workflow_paths:
        if path.name in _ALLOWED_BARE_UV_SYNC:
            continue
        workflow = _load_workflow(path)
        for job_name, job in workflow.get("jobs", {}).items():
            for step in job.get("steps", []):
                for line in _iter_run_lines(step):
                    if "uv sync" in line:
                        violations.append(f"{path.name}:{job_name}: {line.strip()}")
    assert not violations, (
        "uv sync must run only inside .github/actions/setup-jamma, or in "
        f"a documented per-side rebuild ({', '.join(sorted(_ALLOWED_BARE_UV_SYNC))}):\n"
        + "\n".join(violations)
    )


@pytest.mark.parametrize("name", sorted(_ALLOWED_BARE_UV_SYNC))
def test_allowed_bare_uv_sync_is_locked(name):
    path = _WORKFLOWS_DIR / name
    workflow = _load_workflow(path)
    sync_lines = [
        line
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        for line in _iter_run_lines(step)
        if "uv sync" in line
    ]
    assert sync_lines, f"{name} no longer runs uv sync — update the exception list"
    for line in sync_lines:
        assert "--locked" in line, f"{name}: uv sync not locked: {line.strip()}"


def test_digest_workflow_offers_every_digest_script():
    """PyYAML parses the bare workflow key ``on`` as ``True``."""
    triggers = _load_workflow(_WORKFLOWS_DIR / "kinship-digest.yml")[True]
    options = triggers["workflow_dispatch"]["inputs"]["digest"]["options"]
    scripts = (_REPO_ROOT / "scripts").glob("*_digest.py")
    assert sorted(options) == sorted(
        path.stem.removesuffix("_digest") for path in scripts
    )


def test_setup_jamma_action_exists():
    action = _REPO_ROOT / ".github" / "actions" / "setup-jamma" / "action.yml"
    assert action.exists()
    spec = _load_workflow(action)
    assert spec["runs"]["using"] == "composite"
    steps = spec["runs"]["steps"]
    step_runs = {step.get("run", "") for step in steps}
    assert any("uv sync --locked" in run for run in step_runs)

    mkl_step = next(s for s in steps if s.get("name") == "Install MKL ILP64 numpy")
    mkl_run = mkl_step["run"]
    assert "docker/requirements-container.txt" in mkl_run
    assert "docker/requirements-numpy-mkl.txt" in mkl_run
    assert "--require-hashes" in mkl_run

    compile_steps = [s for s in steps if "Compile" in s.get("name", "")]
    assert compile_steps
    for step in compile_steps:
        assert "uv run --no-sync " in step["run"]


def test_ci_mkl_leg_preserves_and_verifies_mkl_backend():
    ci = _load_workflow(_WORKFLOWS_DIR / "ci.yml")
    test_job = ci["jobs"]["test"]
    mkl_legs = [
        entry
        for entry in test_job["strategy"]["matrix"]["include"]
        if entry.get("ilp64_numpy")
    ]
    assert len(mkl_legs) == 1
    assert mkl_legs[0]["expected_blas_backend"] == "MKL-ILP64"

    steps = test_job["steps"]
    for step in steps:
        run = step.get("run", "")
        if "uv run " in run:
            assert "uv run --no-sync " in run, (
                f"test job step {step.get('name')!r} must use `uv run --no-sync` "
                "so uv does not overwrite the MKL ILP64 numpy overlay"
            )
    blas_step = next(s for s in steps if s.get("name") == "Verify numpy BLAS config")
    assert "assert 'mkl'" in blas_step["run"]


def test_biotools_concurrency_does_not_collide_with_caller():
    biotools = _load_workflow(_WORKFLOWS_DIR / "biotools.yml")
    group = biotools["concurrency"]["group"]
    assert "github.workflow" not in group
    assert "biotools-update" in group


def test_dependabot_pre_commit_uses_supported_cooldown_keys():
    dependabot = _load_workflow(_REPO_ROOT / ".github" / "dependabot.yml")
    pre_commit_entries = [
        u for u in dependabot["updates"] if u.get("package-ecosystem") == "pre-commit"
    ]
    assert len(pre_commit_entries) == 1
    cooldown = pre_commit_entries[0]["cooldown"]
    assert cooldown == {"default-days": 7}


def test_triage_issue_action_exists():
    action = _REPO_ROOT / ".github" / "actions" / "triage-issue" / "action.yml"
    assert action.exists()
    spec = _load_workflow(action)
    assert spec["runs"]["using"] == "composite"
    for key in ("title", "label", "body"):
        assert key in spec["inputs"]
