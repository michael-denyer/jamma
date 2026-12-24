"""``--mem-budget`` bounds the whole process, not only what the estimate lists.

The estimate counts the arrays a run allocates. It leaves out the interpreter,
the libraries, and what allocators and thread stacks add, so a budget held to
the bare estimate admits runs that go over it.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import psutil
import pytest
from hypothesis import given
from hypothesis import strategies as st

from jamma.core import memory
from jamma.genotype.dataset import GenotypeDataset, GenotypeEncoding
from jamma.io import read_fam_phenotypes
from jamma.kinship.loco import LocoRetainedSet, plan_loco_passes
from jamma.lmm import association_plan, loco_eigen
from jamma.lmm.association_plan import KinshipShape, plan_association
from jamma.lmm.chunk_sizing import chunk_budget_bytes
from jamma.lmm.eigen_plan import EigenDriver
from jamma.lmm.loco import run_lmm_loco
from jamma.lmm.loco_eigen import (
    fit_loco_chunk,
    loco_retained_set_for,
    plan_loco_solves,
)
from jamma.lmm.schema import LmmConfig
from tests.fakes.jlinalg import FakeJlinalg, use_fake_jlinalg
from tests.fakes.memory import FakeMemoryInfo, FakeProcess, use_fake_psutil
from tests.fixture_paths import LOCO, SYNTHETIC
from tests.math_validation.reference import write_plink
from tests.support import require_fixture, requires_c, skip_under_sanitizer

pytestmark = pytest.mark.tier0

_CHILD = """
import resource, sys
from pathlib import Path
import jamma.cli
try:
    jamma.cli.main()
finally:
    if sys.platform == "linux":
        status = Path("/proc/self/status").read_text()
        peak = int(status.split("VmHWM:")[1].split()[0]) * 1024
    else:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("PEAK_BYTES", peak)
"""


KEEP_NO_FREED_MEMORY = {
    "MallocLargeCache": "0",
    "MALLOC_MMAP_THRESHOLD_": "131072",
    "MKL_DISABLE_FAST_MM": "1",
}


@dataclass
class CliRun:
    admitted: bool
    peak_gb: float
    output: str


def _cli(outdir: Path, budget_gb: float, *args: str | Path) -> CliRun:
    """Run the CLI in a fresh process and read the most memory it held.

    The macOS allocator, glibc and MKL each keep memory that a run has freed.
    The settings turn that off, so that the peak is what the run asked for.
    """
    command = [*args, "-outdir", outdir, "--mem-budget", budget_gb]
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, *map(str, command)],
        capture_output=True,
        text=True,
        env={**os.environ, **KEEP_NO_FREED_MEMORY, "JAMMA_NO_TELEMETRY": "1"},
        timeout=100,
    )
    output = done.stdout + done.stderr
    peak_bytes = int(output.split("PEAK_BYTES")[1].split()[0])
    return CliRun(done.returncode == 0, peak_bytes / 1e9, output)


@pytest.mark.parametrize(
    "command",
    [
        ("-bfile", LOCO.bfile, "-lmm", "4", "-loco"),
        ("-bfile", SYNTHETIC.bfile, "-lmm", "4", "-k", SYNTHETIC.kinship),
        ("-bfile", SYNTHETIC.bfile, "-gk", "1", "-eigen"),
    ],
    ids=["loco", "standard", "gk-eigen"],
)
def test_a_run_goes_over_no_budget_that_admits_it(tmp_path, command):
    """50 MB covers these estimates, and not the process that runs them."""
    require_fixture(LOCO.bed, SYNTHETIC.bed, SYNTHETIC.kinship)
    run = _cli(tmp_path, 0.05, *command)
    if run.admitted:
        assert run.peak_gb <= 0.05
    else:
        assert "exceeds budget (0.05GB)" in run.output


@pytest.fixture(scope="module")
def cohort(tmp_path_factory) -> Path:
    """2,000 samples: a kinship is 32 MB, so the matrices set the peak."""
    directory = tmp_path_factory.mktemp("cohort")
    rng = np.random.default_rng(20261223)
    write_plink(
        directory,
        genotypes=rng.binomial(2, 0.4, size=(2000, 12)).astype(float),
        phenotype=rng.normal(size=2000),
        snp_ids=[f"rs{j}" for j in range(12)],
        chromosomes=[str(1 + j // 6) for j in range(12)],
    )
    bfile = directory / "tiny"
    kinship = _cli(directory, 100.0, "-bfile", bfile, "-gk", "1", "-o", "tiny")
    assert kinship.admitted, kinship.output
    return bfile


@skip_under_sanitizer
@pytest.mark.parametrize(
    "command",
    [("-lmm", "4", "-loco"), ("-lmm", "4", "-k", "{}.cXX.npy"), ("-gk", "1", "-eigen")],
    ids=["loco", "standard", "gk-eigen"],
)
def test_the_budget_an_error_names_is_enough(tmp_path, cohort, command):
    """A run with two steps can name a budget for each, before either starts."""
    command = [arg.format(cohort) for arg in command]
    budget_gb = 0.05
    for _ in range(3):
        run = _cli(tmp_path, budget_gb, "-bfile", cohort, *command)
        if run.admitted:
            break
        named = re.search(r"--mem-budget (\S+) or more", run.output)
        assert named, run.output
        assert not any(tmp_path.glob("*XX*")), "refused after writing a kinship"
        budget_gb = float(named[1])
    assert run.admitted, run.output
    assert run.peak_gb <= budget_gb


@pytest.fixture(params=[0.0, 0.07], ids=["library call", "whole run"])
def process(monkeypatch, request):
    """A pinned machine, inside a run whose process already holds this much."""
    use_fake_psutil(monkeypatch, available=2000e9, rss=request.param * 1e9)
    with memory.budget_includes_process():
        yield


DRIVERS = {
    "in_place": FakeJlinalg(blas_has_dsyevr=1),
    "no_dsyevr": FakeJlinalg(),
    "numpy": FakeJlinalg(blas_has_dsyevd=0),
}


def _loco_plan(
    n_samples: int, budget_gb: float, *, n_snps: int | None = None, n_cvt: int = 1
) -> tuple[EigenDriver, int, float]:
    """The driver, chromosomes per pass and peak a LOCO run settles on."""
    n_snps = n_samples if n_snps is None else n_snps
    execution = replace(
        plan_association(
            n_samples,
            n_snps,
            config=LmmConfig(mem_budget=budget_gb),
            backend="loco",
            n_cvt=n_cvt,
            max_chunk_size=10_000,
            largest_partition=n_snps // 10,
            genotype_encoding=GenotypeEncoding.HARD_CALLS,
        ),
        kinship=KinshipShape.resolve(n_samples, n_samples, loaded=False, saved=False),
    )
    free_gb = memory.available_ram_gb()
    execution = fit_loco_chunk(execution, free_gb)
    eigen, workers = plan_loco_solves(
        execution, free_gb, requested=2, n_chr=22, cores=8
    )
    passes = plan_loco_passes(
        loco_retained_set_for(execution),
        workers.consumer_gb,
        22,
        free_gb,
        budget_gb=budget_gb,
        max_batch_chrs=None,
    )
    return eigen.driver, passes.batch_size, passes.required_gb


@pytest.mark.parametrize("jlinalg", DRIVERS.values(), ids=DRIVERS)
@pytest.mark.parametrize(
    ("n_samples", "n_snps", "n_cvt"),
    [
        (300, 300, 1),
        (1000, 200_000, 1),
        pytest.param(1000, 200_000, 20, marks=requires_c),
        pytest.param(4000, 500_000, 10, marks=requires_c),
        (100_000, 100_000, 1),
    ],
)
def test_loco_plans_fit_every_budget_from_the_one_they_name(
    monkeypatch, process, jlinalg, n_samples, n_snps, n_cvt
):
    """No planner may settle on a plan the final check then refuses.

    With many covariates one chunk outweighs the matrices, so a chunk sized
    without the kinship stream beside it overruns budget after budget.
    """
    use_fake_jlinalg(monkeypatch, jlinalg)
    plan = partial(_loco_plan, n_samples, n_snps=n_snps, n_cvt=n_cvt)
    enough_gb = memory.budget_needed_gb(plan(1e-6)[2]) * (1 + 1e-9)
    batches = set()
    for budget_gb in enough_gb * np.geomspace(1.0, 12.0, 60):
        _, batch, required_gb = plan(budget_gb)
        assert memory.admits(required_gb, available_gb=1e9, budget_gb=budget_gb)
        batches.add(batch)
    assert len(batches) > 1


@requires_c
def test_a_loco_run_on_a_narrowed_chunk_gives_the_unbudgeted_results(monkeypatch):
    """Forty covariates, so that one chunk outweighs the kinship stream."""
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    use_fake_psutil(monkeypatch, available=64e9)
    monkeypatch.setattr(association_plan, "get_c_extension_thread_count", lambda *_: 2)
    rng = np.random.default_rng(20261224)
    covariates = np.column_stack([np.ones(100), rng.normal(size=(100, 39))])
    widths = []

    def recording(execution, *args, **kwargs):
        fitted = fit_loco_chunk(execution, *args, **kwargs)
        widths.extend(p.conservative_chunks.chunk_size for p in (execution, fitted))
        return fitted

    monkeypatch.setattr(loco_eigen, "fit_loco_chunk", recording)

    def run(budget_gb: float | None) -> np.ndarray:
        result = run_lmm_loco(
            GenotypeDataset.open_plink(LOCO.bfile),
            read_fam_phenotypes(LOCO.fam),
            covariates,
            config=LmmConfig(mem_budget=budget_gb, show_progress=False),
        )
        return np.array([(r.beta, r.se, r.p_wald) for r in result.associations])

    unbudgeted = run(None)
    widths.clear()
    narrowest_gb = _loco_plan(100, 1e-6, n_snps=500, n_cvt=40)[2]
    budgeted = run(memory.budget_needed_gb(narrowest_gb) * 1.005)

    planned, fitted = widths
    assert 1 <= fitted < planned
    assert len(budgeted) == 500
    np.testing.assert_allclose(budgeted, unbudgeted, rtol=1e-8, atol=1e-14)


def test_loco_takes_the_smaller_solver_when_only_it_fits(monkeypatch, process):
    """The margin is due on the solve and the matrices beside it, not the solve."""
    use_fake_jlinalg(monkeypatch, FakeJlinalg())
    in_place, _, in_place_gb = _loco_plan(40_000, 1e-6)
    assert in_place is EigenDriver.DSYEVD_INPLACE
    use_fake_jlinalg(monkeypatch, FakeJlinalg(blas_has_dsyevr=1))
    just_short = memory.budget_needed_gb(in_place_gb) * (1 - 1e-6)
    driver, _, required_gb = _loco_plan(40_000, just_short)
    assert driver is EigenDriver.DSYEVR
    assert memory.admits(required_gb, available_gb=1e9, budget_gb=just_short)


def test_a_loco_batch_fills_the_budget_and_no_more(process):
    """Small matrices: the margin and the process cost several of them."""
    retained = LocoRetainedSet(matrix_gb=0.008, chunk_buffer_gb=0.02)
    budget_gb = 0.25
    plan = plan_loco_passes(
        retained, 0.03, 22, 1000.0, budget_gb=budget_gb, max_batch_chrs=None
    )
    one_more_gb = plan.required_gb + retained.matrix_gb
    assert 1 < plan.batch_size < 22
    assert memory.admits(plan.required_gb, available_gb=1e9, budget_gb=budget_gb)
    assert not memory.admits(one_more_gb, available_gb=1e9, budget_gb=budget_gb)


def test_a_chunk_is_sized_to_what_the_budget_leaves(process):
    largest_gb = chunk_budget_bytes(4.0, available_bytes=0) / 1e9
    assert memory.budget_needed_gb(largest_gb) == pytest.approx(4.0)


@given(
    required_gb=st.floats(0.0, 2000.0),
    process_gb=st.sampled_from([0.0, 0.0693, 1.1]),
)
def test_the_named_budget_admits_the_refused_peak(required_gb, process_gb):
    """The next process can start larger, by up to 0.01 GB in 40 CLI runs."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        use_fake_psutil(monkeypatch, available=1e15, rss=process_gb * 1e9)
        with memory.budget_includes_process():
            with pytest.raises(MemoryError, match="exceeds budget") as refused:
                memory.require(required_gb, 1e6, "a step", budget_gb=-1.0)
            named = re.search(r"--mem-budget (\S+) or more", str(refused.value))
            assert named
            enough_gb = float(named[1])
        use_fake_psutil(monkeypatch, available=1e15, rss=process_gb * 1.1e9)
        with memory.budget_includes_process():
            memory.require(required_gb, 1e6, "a step", budget_gb=enough_gb)
            assert enough_gb <= memory.budget_needed_gb(required_gb) + 0.011


def test_the_process_is_read_once_on_entry(monkeypatch):
    """Later gates run with the kinship resident, and their estimates list it."""
    use_fake_psutil(monkeypatch, available=1e12, rss=0.1e9)
    assert memory.budget_needed_gb(1.0) == pytest.approx(1.1)
    with memory.budget_includes_process():
        use_fake_psutil(monkeypatch, available=1e12, rss=50e9)
        assert memory.budget_needed_gb(1.0) == pytest.approx(1.2)
    assert memory.budget_needed_gb(1.0) == pytest.approx(1.1)


def test_the_blas_is_charged_for_what_it_loads_on_first_use(monkeypatch):
    """MKL loads its kernels and threads on its first call, after the run starts.

    One reading is for the start, and two are for the solve that makes the BLAS
    load. A run with no budget, or a second check, would run out of readings.
    """
    use_fake_psutil(monkeypatch, available=1e12)
    monkeypatch.setattr(memory, "_blas_gb", None)
    readings = (FakeMemoryInfo(rss=gb * 1e9, vms=0.0) for gb in (0.1, 0.1, 0.115))
    monkeypatch.setattr(psutil, "Process", lambda: FakeProcess(next(readings)))
    with memory.budget_includes_process():
        assert memory.admits(1.0, available_gb=1e9)
        assert memory.budget_needed_gb(1.0) == pytest.approx(1.215)
        assert memory.budget_headroom_gb(1.215) == pytest.approx(1.0)
    assert memory.budget_needed_gb(1.0) == pytest.approx(1.1)


def test_a_later_run_is_not_charged_for_what_the_first_one_freed(monkeypatch):
    """The allocator keeps freed arrays, and the next run reuses them."""
    use_fake_psutil(monkeypatch, available=1e12)
    needed = []
    for held_gb in (0.1, 0.9, 0.05):
        info = FakeMemoryInfo(rss=held_gb * 1e9, vms=0.0)
        monkeypatch.setattr(psutil, "Process", partial(FakeProcess, info))
        with memory.budget_includes_process():
            needed.append(memory.budget_needed_gb(1.0))
    assert needed == pytest.approx([1.2, 1.2, 1.15])


def test_a_loco_batch_ignores_a_nan_budget(process):
    retained = LocoRetainedSet(matrix_gb=1.0, chunk_buffer_gb=0.1)
    unlimited, nan = (
        plan_loco_passes(retained, 1.0, 22, 20.0, budget_gb=budget, max_batch_chrs=None)
        for budget in (None, float("nan"))
    )
    assert nan == unlimited
    assert 1 < nan.batch_size < 22
