"""The LOCO memory quote covers what a run holds, and does not count it twice.

A quote below the real peak admits a run that dies in the middle. One far above
it refuses the run, or gives up DSYEVD for DSYEVR, on a machine with room.

``MeteredJlinalg`` allocates each driver's matrices through NumPy, so
``tracemalloc`` sees them beside the kinship stream's. At ``N`` samples a solve
in the stream's buffer outweighs accumulating the next kinship, so the solve
sets the peak. Vendor LAPACK's own allocations are outside the trace.
"""

from __future__ import annotations

import tracemalloc
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

import jamma.kinship.loco as kinship_loco
from jamma.core import memory
from jamma.core.memory import array_gb
from jamma.genotype.dataset import GenotypeDataset, GenotypeEncoding
from jamma.jlinalg._eigh import EighStatus
from jamma.kinship.loco import plan_loco_passes
from jamma.lmm import association_plan, loco_eigen
from jamma.lmm.association_plan import KinshipShape, plan_association
from jamma.lmm.eigen_plan import EigenDriver
from jamma.lmm.loco import run_lmm_loco
from jamma.lmm.loco_config import LocoConfig
from jamma.lmm.loco_eigen import loco_retained_set_for, plan_loco_eigen_driver
from jamma.lmm.loco_workers import plan_loco_workers
from jamma.lmm.schema import LmmConfig
from tests.fakes.jlinalg import FakeJlinalg, use_fake_jlinalg
from tests.fakes.memory import use_fake_psutil
from tests.math_validation.reference import write_plink
from tests.support import requires_c

pytestmark = pytest.mark.tier0

N = 1200
SNPS_PER_CHROMOSOME = 8
CHROMOSOMES = 4
MATRIX = N * N * 8
SLACK = 1_000_000


class MeteredJlinalg(FakeJlinalg):
    """Hold the matrices each driver holds, where ``tracemalloc`` sees them.

    The eigenvectors are the identity, because these tests read memory and not
    results. ``np.linalg.eigh`` holds four matrices beside its input: the
    vectors, its own copy of the input, and two of DSYEVD workspace.
    """

    def eigh(
        self, K: np.ndarray, inplace: bool = False, driver: str = "auto"
    ) -> tuple[np.ndarray, np.ndarray, EighStatus]:
        n = len(K)
        values = np.linspace(0.1, 2.0, n)
        if driver == "dsyevr":
            return values, np.eye(n), EighStatus(driver_used="dsyevr")
        if not inplace:
            workspace = np.empty((3, n, n))
            vectors = np.eye(n)
            del workspace
            return values, vectors, EighStatus(driver_used="none")
        workspace = np.empty((2, n, n))
        K[:] = 0.0
        np.fill_diagonal(K, 1.0)
        del workspace
        return values, K, EighStatus(driver_used="dsyevd")

    def eigh_factored(
        self, K: np.ndarray, *, band_width: int = 256
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        del band_width
        n = len(K)
        second = np.eye(n)
        workspace = np.empty((n, n))
        K[:] = second
        del workspace
        return np.linspace(0.1, 2.0, n), K, second


def _write_dataset(
    directory: Path, *, rare_chromosome: int | None = None
) -> tuple[Path, np.ndarray]:
    rng = np.random.default_rng(20261223)
    n_snps = CHROMOSOMES * SNPS_PER_CHROMOSOME
    phenotype = rng.normal(size=N)
    genotypes = rng.binomial(2, 0.4, size=(N, n_snps)).astype(float)
    if rare_chromosome is not None:
        start = (rare_chromosome - 1) * SNPS_PER_CHROMOSOME
        genotypes[3:, start : start + SNPS_PER_CHROMOSOME] = 0.0
    write_plink(
        directory,
        genotypes=genotypes,
        phenotype=phenotype,
        snp_ids=[f"rs{j}" for j in range(n_snps)],
        chromosomes=[str(1 + j // SNPS_PER_CHROMOSOME) for j in range(n_snps)],
    )
    return directory / "tiny", phenotype


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> tuple[Path, np.ndarray]:
    return _write_dataset(tmp_path_factory.mktemp("quote"))


@dataclass
class Metered:
    quote_bytes: float
    peak_bytes: int
    batch_size: int


def _metered_run(monkeypatch, dataset, *, loco, mem_budget=None) -> Metered:
    """Run LOCO and return its pass plan's quote beside its traced peak."""
    bfile, phenotype = dataset
    use_fake_psutil(monkeypatch, available=64e9)
    plans = []

    def recording(*args, **kwargs):
        plans.append(plan_loco_passes(*args, **kwargs))
        return plans[-1]

    # allow-patch: record the plan the run acts on; the planner itself still runs
    monkeypatch.setattr(kinship_loco, "plan_loco_passes", recording)
    source = GenotypeDataset.open_plink(bfile)
    config = LmmConfig(show_progress=False, mem_budget=mem_budget)
    tracemalloc.start()
    try:
        run_lmm_loco(source, phenotype, config=config, loco=loco)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return Metered(plans[-1].required_gb * 1e9, peak, plans[-1].batch_size)


def _both_batch_sizes(monkeypatch, dataset, loco) -> list[Metered]:
    """One run over every chromosome at once, and one a chromosome at a time."""
    together = _metered_run(monkeypatch, dataset, loco=loco)
    alone_bytes = together.quote_bytes - (together.batch_size - 1) * MATRIX
    budget_gb = memory.budget_needed_gb((alone_bytes + MATRIX / 2) / 1e9)
    alone = _metered_run(monkeypatch, dataset, loco=loco, mem_budget=budget_gb)
    assert alone.batch_size == 1 < together.batch_size
    return [together, alone]


DRIVERS = {
    "factored": MeteredJlinalg(blas_has_dsyevr=1, blas_has_eigh_factored=1),
    "in_place": MeteredJlinalg(blas_has_dsyevr=1),
    "dsyevr": MeteredJlinalg(blas_has_dsyevd=0, blas_has_dsyevr=1),
    "numpy": MeteredJlinalg(blas_has_dsyevd=0, blas_has_dsyevr=0),
}


@pytest.fixture
def driver(monkeypatch, request) -> None:
    monkeypatch.setattr(loco_eigen, "FACTORED_MIN_SAMPLES", 4)
    use_fake_jlinalg(monkeypatch, DRIVERS[request.param])


@pytest.mark.parametrize("driver", DRIVERS, indirect=True)
@pytest.mark.parametrize("workers", [1, 2])
def test_quote_covers_the_run(monkeypatch, dataset, driver, workers):
    monkeypatch.setenv("JAMMA_LOCO_WORKERS", str(workers))
    for run in _both_batch_sizes(monkeypatch, dataset, LocoConfig()):
        assert run.peak_bytes <= run.quote_bytes + SLACK


@pytest.mark.parametrize("driver", DRIVERS, indirect=True)
def test_quote_covers_a_run_that_solves_a_cut_copy(
    monkeypatch, dataset, driver, tmp_path
):
    bfile, phenotype = dataset
    phenotype = phenotype.copy()
    phenotype[: N // 20] = np.nan
    loco = LocoConfig(kinship_output_dir=tmp_path)
    for run in _both_batch_sizes(monkeypatch, (bfile, phenotype), loco):
        assert run.peak_bytes <= run.quote_bytes + SLACK


@pytest.mark.parametrize("driver", DRIVERS, indirect=True)
def test_quote_covers_a_cached_pair_read_beside_the_next_kinship(
    monkeypatch, dataset, driver, tmp_path
):
    """Chromosome 1 hits, so its eigenvectors never sit in the stream's buffer."""
    first = LocoConfig(
        eigen_dir=tmp_path,
        cache_eigen=True,
        snps_indices=np.arange(SNPS_PER_CHROMOSOME),
    )
    _metered_run(monkeypatch, dataset, loco=first)
    run = _metered_run(monkeypatch, dataset, loco=LocoConfig(eigen_dir=tmp_path))
    assert run.batch_size == CHROMOSOMES - 1
    assert run.peak_bytes <= run.quote_bytes + SLACK


@pytest.mark.parametrize("driver", DRIVERS, indirect=True)
def test_quote_covers_a_first_chromosome_with_no_kinship_snps(
    monkeypatch, dataset, driver
):
    """It has no S_chr to spend, so its solve runs beside every S_chr of the pass."""
    ksnps = np.arange(SNPS_PER_CHROMOSOME, CHROMOSOMES * SNPS_PER_CHROMOSOME)
    loco = LocoConfig(ksnps_indices=ksnps)
    for run in _both_batch_sizes(monkeypatch, dataset, loco):
        assert run.peak_bytes <= run.quote_bytes + SLACK


@pytest.mark.parametrize("driver", DRIVERS, indirect=True)
def test_quote_covers_a_later_pass_whose_first_chromosome_filters_away(
    monkeypatch, tmp_path, driver
):
    """At one chromosome per pass, chromosome 2 opens the second and has no S_chr."""
    rare = _write_dataset(tmp_path, rare_chromosome=2)
    for run in _both_batch_sizes(monkeypatch, rare, LocoConfig()):
        assert run.peak_bytes <= run.quote_bytes + SLACK


def test_a_budget_just_under_the_quote_refuses_a_lone_solve(monkeypatch, dataset):
    """No DSYEVR here, so a smaller driver cannot rescue the run."""
    use_fake_jlinalg(monkeypatch, MeteredJlinalg())
    _, alone = _both_batch_sizes(monkeypatch, dataset, LocoConfig())
    budget_gb = memory.budget_needed_gb((alone.quote_bytes - SLACK) / 1e9)
    with pytest.raises(MemoryError, match="LOCO working set"):
        _metered_run(monkeypatch, dataset, loco=LocoConfig(), mem_budget=budget_gb)


@requires_c
@pytest.mark.parametrize("driver", ["factored", "in_place"], indirect=True)
def test_a_lone_solve_in_the_stream_buffer_is_quoted_within_one_matrix(
    monkeypatch, dataset, driver
):
    """The solver's input is the stream's buffer, and its S_chr is already spent."""
    for run in _both_batch_sizes(monkeypatch, dataset, LocoConfig()):
        assert run.quote_bytes - run.peak_bytes < MATRIX


@requires_c
@pytest.mark.parametrize(
    ("free_gb", "per_pass"), [(484.8, 2), (496.5, 2), (512.7, 3), (517.5, 3)]
)
def test_a_528_gb_node_keeps_the_factored_solver_at_100k(
    monkeypatch, free_gb, per_pass
):
    """The free RAM four Standard_E64ds_v6 steps logged, 23 September 2026.

    A solve holds S_full and three matrices, 320 GB. Counting the spent S_chr,
    the stream's buffer and the chunk buffers beside it asks for 516 GB, and
    below that the run fell back to DSYEVR, over three times slower.
    """
    n = m = 100_000
    monkeypatch.setattr(memory, "available_ram_gb", lambda: free_gb)
    monkeypatch.setattr(association_plan, "is_blas_controllable", lambda: True)
    monkeypatch.setattr(association_plan, "get_c_extension_thread_count", lambda *_: 32)
    use_fake_jlinalg(monkeypatch, DRIVERS["factored"])
    execution = replace(
        plan_association(
            n,
            m,
            backend="loco",
            n_cvt=6,
            max_chunk_size=LocoConfig().col_chunk_size,
            largest_partition=8_500,
            genotype_encoding=GenotypeEncoding.HARD_CALLS,
        ),
        kinship=KinshipShape.resolve(n, n, loaded=False, saved=False),
    )
    retained = loco_retained_set_for(execution)
    eigen = plan_loco_eigen_driver(execution, free_gb, allow_factored=True)
    workers = plan_loco_workers(
        1,
        n_chr=22,
        cores=32,
        retained=retained,
        eigen_plan=eigen,
        available_gb=free_gb,
        budget_gb=None,
        association_gb=execution.price(eigen=eigen).association_gb,
    )
    passes = plan_loco_passes(
        retained,
        workers.consumer_gb,
        22,
        free_gb,
        budget_gb=None,
        max_batch_chrs=None,
    )

    assert eigen.driver is EigenDriver.DSYRDB_FACTORED
    assert memory.admits(passes.required_gb, available_gb=free_gb)
    assert passes.batch_size == per_pass
    solve_gb = (3 + per_pass) * array_gb(n, n)
    assert solve_gb < passes.required_gb < solve_gb + array_gb(n, n) / 2
