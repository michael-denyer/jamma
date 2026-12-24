"""What a direct NumPy runner call holds, against the budget it was given.

A direct call holds its caller's kinship to the end, and the batch runner's
genotypes too. ``MeteredJlinalg`` allocates the solver's workspace through
NumPy, so ``tracemalloc`` sees the whole run beside those inputs.
"""

from __future__ import annotations

import tracemalloc
from dataclasses import replace

import numpy as np
import pytest

from jamma.core import memory
from jamma.genotype.dataset import GenotypeDataset
from jamma.genotype.variants import SnpMeta
from jamma.lmm import (
    LmmConfig,
    run_lmm_association_numpy,
    run_lmm_association_numpy_streaming,
)
from tests.fakes.jlinalg import FakeJlinalg, MeteredJlinalg, use_fake_jlinalg
from tests.fakes.memory import use_fake_psutil

pytestmark = pytest.mark.tier0

N, DROPPED, SNPS = 1000, 50, 150
MATRIX = N * N * 8
CUT = (N - DROPPED) ** 2 * 8
SLACK = 500_000
CONFIG = LmmConfig(show_progress=False)
INFO = SnpMeta.from_dicts(
    [{"chr": "1", "rs": f"rs{j}", "pos": j, "a1": "A", "a0": "G"} for j in range(SNPS)]
)


def _batch(genotypes, phenotypes, kinship, config):
    return run_lmm_association_numpy(
        genotypes, phenotypes, kinship, INFO, config=config, max_chunk_size=10
    )


def _streaming(genotypes, phenotypes, kinship, config):
    return run_lmm_association_numpy_streaming(
        GenotypeDataset.from_matrix(genotypes, INFO),
        phenotypes,
        kinship,
        config=config,
        chunk_size=10,
    )


RUNNERS = pytest.mark.parametrize("run", [_batch, _streaming])
LAYOUTS = pytest.mark.parametrize("layout", ["C", "F", "sliced"])


def _inputs(dropped: int = DROPPED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261223)
    genotypes = rng.binomial(2, 0.4, size=(N, SNPS)).astype(np.float64)
    centred = genotypes - genotypes.mean(axis=0)
    phenotypes = rng.standard_normal(N)
    phenotypes[N // 2 : N // 2 + dropped] = np.nan
    return genotypes, phenotypes, centred @ centred.T / SNPS + np.eye(N)


def _laid_out(kinship: np.ndarray, layout: str) -> np.ndarray:
    if layout == "C":
        return kinship
    if layout == "F":
        return np.asfortranarray(kinship)
    given = np.zeros((N + 8, N + 8))[4:-4, 4:-4]
    given[:] = kinship
    return given


def _budget(bytes_allowed: float) -> LmmConfig:
    """A budget that admits an estimate of at most this many bytes."""
    budget_gb = memory.budget_needed_gb(bytes_allowed / 1e9)
    return replace(CONFIG, mem_budget=budget_gb)


@RUNNERS
@LAYOUTS
def test_a_run_that_drops_samples_stays_within_its_budget(monkeypatch, run, layout):
    """Only a slice, which has no room for the cut, is copied."""
    use_fake_jlinalg(monkeypatch, MeteredJlinalg())
    genotypes, phenotypes, kinship = _inputs()
    kinship = _laid_out(kinship, layout)
    held = (N + 8) ** 2 * 8 + CUT if layout == "sliced" else MATRIX
    held += genotypes.nbytes if run is _batch else 0
    budget = held + 2 * CUT + SLACK

    tracemalloc.start()
    try:
        run(genotypes, phenotypes, kinship, _budget(budget))
        copied = CUT if layout == "sliced" else 0
        peak = held - copied + tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak <= budget


@pytest.mark.parametrize("dropped", [0, DROPPED])
@pytest.mark.parametrize("sliced", [False, True])
def test_the_solver_budget_counts_the_genotypes(monkeypatch, dropped, sliced):
    use_fake_jlinalg(monkeypatch, MeteredJlinalg())
    genotypes, phenotypes, kinship = _inputs(dropped)
    if sliced:
        genotypes = np.hstack([genotypes, genotypes])[:, :SNPS]
    solve = MATRIX + 2 * (N - dropped) ** 2 * 8
    enough = solve + genotypes.nbytes * (2 if sliced else 1) + SLACK

    with pytest.raises(MemoryError, match=r"eigendecomposition.*exceeds budget"):
        _batch(genotypes, phenotypes, kinship.copy(), _budget(solve + SLACK))
    assert _batch(genotypes, phenotypes, kinship, _budget(enough)).n_tested == SNPS


def test_the_solver_budget_counts_the_array_a_slice_is_copied_from(monkeypatch):
    use_fake_jlinalg(monkeypatch, MeteredJlinalg())
    genotypes, phenotypes, kinship = _inputs()
    copy_alone = _budget(genotypes.nbytes + 3 * CUT + SLACK)

    with pytest.raises(MemoryError, match=r"eigendecomposition.*exceeds budget"):
        _batch(genotypes, phenotypes, _laid_out(kinship, "sliced"), copy_alone)


def test_a_budget_too_small_for_dsyevd_beside_the_genotypes_picks_dsyevr(monkeypatch):
    use_fake_jlinalg(monkeypatch, MeteredJlinalg(blas_has_dsyevr=1))
    genotypes, phenotypes, kinship = _inputs(0)
    budget = 3 * MATRIX + SLACK

    tracemalloc.start()
    try:
        _batch(genotypes, phenotypes, kinship, _budget(budget))
        peak = MATRIX + genotypes.nbytes + tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak <= budget


def test_free_ram_need_not_cover_genotypes_already_in_memory(monkeypatch):
    use_fake_jlinalg(monkeypatch, MeteredJlinalg())
    genotypes, phenotypes, kinship = _inputs(0)
    use_fake_psutil(monkeypatch, available=1.1 * 2 * MATRIX + SLACK)

    assert _batch(genotypes, phenotypes, kinship, CONFIG).n_tested == SNPS


@RUNNERS
@pytest.mark.parametrize("dropped", [0, DROPPED])
@pytest.mark.parametrize(
    ("config", "refused"),
    [
        (_budget(MATRIX / 2), "LMM"),
        (_budget(2.5 * MATRIX), "eigendecomposition"),
        (replace(CONFIG, maf_threshold=0.5), None),
    ],
    ids=["preflight", "solver", "no SNP left"],
)
def test_a_run_that_never_solves_leaves_the_kinship_alone(
    monkeypatch, run, dropped, config, refused
):
    """A retry with the same matrix would otherwise read a scrambled one."""
    use_fake_jlinalg(monkeypatch, MeteredJlinalg())
    genotypes, phenotypes, kinship = _inputs(dropped)
    before = kinship.copy()

    if refused is None:
        assert run(genotypes, phenotypes, kinship, config).n_tested == 0
    else:
        with pytest.raises(MemoryError, match=refused):
            run(genotypes, phenotypes, kinship, config)

    np.testing.assert_array_equal(kinship, before)
    assert kinship.flags.writeable


@RUNNERS
@LAYOUTS
def test_every_kinship_layout_gives_the_same_statistics(run, layout):
    genotypes, phenotypes, kinship = _inputs()
    keep = ~np.isnan(phenotypes)
    alone = run(
        genotypes[keep], phenotypes[keep], kinship[np.ix_(keep, keep)], CONFIG
    ).associations

    rows = run(genotypes, phenotypes, _laid_out(kinship, layout), CONFIG).associations

    assert [row.p_wald for row in rows] == pytest.approx(
        [row.p_wald for row in alone], rel=1e-9
    )


@RUNNERS
@pytest.mark.parametrize("dropped", [0, DROPPED])
@pytest.mark.parametrize("layout", ["C", "F"])
def test_a_second_run_refuses_the_kinship_the_first_one_overwrote(run, dropped, layout):
    """It would test every SNP against the scrambled matrix and report the result."""
    genotypes, phenotypes, kinship = _inputs(dropped)
    kinship = _laid_out(kinship, layout)
    run(genotypes, phenotypes, kinship, CONFIG)

    with pytest.raises(ValueError, match="load or compute the kinship again"):
        run(genotypes, phenotypes, kinship, CONFIG)


@RUNNERS
@pytest.mark.parametrize("dropped", [0, DROPPED])
@pytest.mark.parametrize("held", [np.asarray, np.ndarray.view], ids=["owner", "view"])
@pytest.mark.parametrize("passed", [np.ndarray.view, np.transpose])
def test_a_second_run_refuses_a_new_view_of_an_overwritten_kinship(
    run, dropped, held, passed
):
    """The caller's array can itself be a view, as one from ``np.load`` is."""
    genotypes, phenotypes, kinship = _inputs(dropped)
    kinship = held(kinship)
    run(genotypes, phenotypes, passed(kinship), CONFIG)

    with pytest.raises(ValueError, match="kinship must be writeable"):
        run(genotypes, phenotypes, passed(kinship), CONFIG)


@RUNNERS
def test_the_other_kinships_of_a_stack_can_still_be_used(run):
    genotypes, phenotypes, kinship = _inputs()
    stack = np.stack([kinship, kinship])

    run(genotypes, phenotypes, stack[0], CONFIG)

    np.testing.assert_array_equal(stack[1], kinship)
    assert run(genotypes, phenotypes, stack[1], CONFIG).n_tested == SNPS


@RUNNERS
def test_a_kinship_whose_solve_failed_is_refused_too(monkeypatch, run):
    genotypes, phenotypes, kinship = _inputs()
    failing = FakeJlinalg(eigh_error=RuntimeError("no convergence"))
    use_fake_jlinalg(monkeypatch, failing)
    with pytest.raises(RuntimeError, match="no convergence"):
        run(genotypes, phenotypes, kinship, CONFIG)

    with pytest.raises(ValueError, match="kinship must be writeable"):
        run(genotypes, phenotypes, kinship, CONFIG)


@RUNNERS
def test_a_kinship_that_was_copied_out_of_a_slice_can_be_used_again(run):
    genotypes, phenotypes, kinship = _inputs()
    given = _laid_out(kinship, "sliced")

    run(genotypes, phenotypes, given, CONFIG)

    np.testing.assert_array_equal(given, kinship)
    assert run(genotypes, phenotypes, given, CONFIG).n_tested == SNPS
