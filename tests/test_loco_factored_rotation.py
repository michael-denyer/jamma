"""LOCO association through kinship eigenvectors held as two factors.

``U = Q @ S`` is never formed on this route: the covariates, the phenotype
and each genotype chunk are rotated by the factors in turn. The factors come
from vendor DSYRDB and DSTEDC where the host has them, and from the NumPy
split in ``tests/fakes/jlinalg.py`` everywhere else, so the rotation and the
route choice are tested on every platform.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jamma import jlinalg
from jamma.genotype.dataset import GenotypeDataset
from jamma.io import read_fam_phenotypes
from jamma.jlinalg import HAS_C_EXTENSION, blas_has_eigh_factored
from jamma.lmm import loco_eigen
from jamma.lmm.association_plan import KinshipShape, plan_association
from jamma.lmm.eigen import eigendecompose_kinship
from jamma.lmm.eigen_plan import EigenDriver, EigenDriverPlan
from jamma.lmm.eigenvectors import (
    FactoredEigenvectors,
    rotate,
    rotate_genotypes,
    rotation_scratch,
)
from jamma.lmm.loco import LocoConfig, LocoRun, run_lmm_loco, run_loco
from jamma.lmm.prepare_common import AnalysedPhenotype
from jamma.lmm.schema import LmmConfig
from jamma.validation.compare import compare_assoc_results, load_gemma_assoc
from jamma.validation.tolerances import ToleranceConfig
from tests.fakes.jlinalg import FakeJlinalg, use_fake_jlinalg
from tests.fixture_paths import LOCO
from tests.math_validation import dense_oracle
from tests.math_validation.reference import write_plink
from tests.support import require_fixture

pytestmark = pytest.mark.tier0

_HAS_FACTORED = HAS_C_EXTENSION and bool(blas_has_eigh_factored)
_FORCED_FACTORED = EigenDriverPlan(EigenDriver.DSYRDB_FACTORED, 0.0, "forced by test")
_FORCED_MATRIX = EigenDriverPlan(EigenDriver.DSYEVD_INPLACE, 0.0, "forced by test")
_CONFIG = LmmConfig(check_memory=False, show_progress=False)


def _eigenvectors(n: int, seed: int) -> tuple[np.ndarray, FactoredEigenvectors]:
    """An eigenvector matrix and one way of splitting it into two factors."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    u = np.ascontiguousarray(np.linalg.eigh(a @ a.T)[1])
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    factors = FactoredEigenvectors(
        np.ascontiguousarray(q.T), np.ascontiguousarray((q.T @ u).T)
    )
    return u, factors


class TestRotation:
    @pytest.mark.parametrize("shape", [(37,), (37, 1), (37, 5)])
    def test_factors_rotate_like_their_product(self, shape):
        u, factors = _eigenvectors(37, seed=1)
        x = np.random.default_rng(2).normal(size=shape)
        np.testing.assert_allclose(rotate(factors, x), u.T @ x, atol=1e-12)

    @pytest.mark.parametrize("order", ["C", "F"])
    @pytest.mark.parametrize("n_snps", [1, 6, 11])
    def test_factors_rotate_genotypes_like_their_product(self, n_snps, order):
        u, factors = _eigenvectors(29, seed=3)
        genotypes = np.asarray(
            np.random.default_rng(4).normal(size=(29, n_snps)), order=order
        )
        out = np.empty((n_snps, 29))
        scratch = rotation_scratch(factors, 11)
        rotated = rotate_genotypes(factors, genotypes, out=out, scratch=scratch)
        assert rotated is out
        np.testing.assert_allclose(out, genotypes.T @ u, atol=1e-12)

    def test_matrix_rotation_is_the_expression_it_replaced(self):
        u, _ = _eigenvectors(23, seed=5)
        rng = np.random.default_rng(6)
        x = rng.normal(size=(23, 3))
        genotypes = rng.normal(size=(23, 7))
        assert np.array_equal(rotate(u, x), u.T @ x)
        out = np.empty((7, 23))
        rotate_genotypes(u, genotypes, out=out, scratch=rotation_scratch(u, 7))
        assert np.array_equal(out, jlinalg.dgemm(genotypes, u, transa="T"))

    def test_only_factors_need_a_half_rotated_buffer(self):
        u, factors = _eigenvectors(8, seed=7)
        assert rotation_scratch(u, 5) is None
        scratch = rotation_scratch(factors, 5)
        assert scratch is not None
        assert scratch.shape == (5, 8)

    def test_factors_must_share_one_square_shape(self):
        with pytest.raises(ValueError, match="square"):
            FactoredEigenvectors(np.zeros((3, 4)), np.zeros((3, 4)))
        with pytest.raises(ValueError, match="does not match"):
            FactoredEigenvectors(np.eye(3), np.eye(4))


def _write_dataset(directory: Path, *, n: int, snps_per_chromosome: int, seed: int):
    """Three chromosomes of polygenic signal; returns (genotypes, y, chromosomes)."""
    rng = np.random.default_rng(seed)
    n_snps = 3 * snps_per_chromosome
    genotypes = rng.binomial(
        2, rng.uniform(0.2, 0.5, size=n_snps), size=(n, n_snps)
    ).astype(float)
    standardised = (genotypes - genotypes.mean(axis=0)) / genotypes.std(axis=0)
    effects = rng.normal(scale=np.sqrt(0.6 / n_snps), size=n_snps)
    phenotype = standardised @ effects + rng.normal(scale=np.sqrt(0.4), size=n)
    chromosomes = [str(1 + j // snps_per_chromosome) for j in range(n_snps)]
    directory.mkdir()
    write_plink(
        directory,
        genotypes=genotypes,
        phenotype=phenotype,
        snp_ids=[f"rs{j}" for j in range(n_snps)],
        chromosomes=chromosomes,
    )
    return genotypes, phenotype, np.array(chromosomes)


@pytest.fixture
def few_snps(tmp_path):
    """96 samples, 24 SNPs per chromosome: every LOCO kinship is rank-deficient."""
    directory = tmp_path / "few-snps"
    return directory, *_write_dataset(
        directory, n=96, snps_per_chromosome=24, seed=20261211
    )


def _run(
    directory: Path,
    phenotype,
    *,
    mode=1,
    loco: LocoConfig | None = None,
    mem_budget: float | None = None,
):
    return run_lmm_loco(
        GenotypeDataset.open_plink(directory / "tiny"),
        phenotype,
        config=replace(_CONFIG, lmm_mode=mode, mem_budget=mem_budget),
        loco=loco or LocoConfig(),
    )


_EIGENPAIR_WRITERS = (
    ("write_eigen", "cache_eigen"),
    [
        pytest.param(True, None, id="write_eigen"),
        pytest.param(False, True, id="cache_eigen"),
    ],
)


@pytest.fixture
def lowered_floor(monkeypatch):
    """Let the 96-sample fixtures reach the route the sample floor reserves."""
    monkeypatch.setattr(loco_eigen, "FACTORED_MIN_SAMPLES", 4)


def _must_not_run(route: str) -> AssertionError:
    return AssertionError(f"the {route} route ran")


def _factors_only() -> FakeJlinalg:
    return FakeJlinalg(blas_has_eigh_factored=1, eigh_error=_must_not_run("matrix"))


def _matrix_only(*, has_factored: int) -> FakeJlinalg:
    return FakeJlinalg(
        blas_has_eigh_factored=has_factored,
        eigh_factored_error=_must_not_run("factored"),
    )


@pytest.mark.usefixtures("lowered_floor")
class TestRouteChoice:
    @pytest.mark.parametrize("mode", [1, 2, 3, 4])
    def test_default_run_rotates_with_factors_and_agrees_with_the_matrix(
        self, monkeypatch, few_snps, mode
    ):
        directory, _, phenotype, _ = few_snps
        use_fake_jlinalg(monkeypatch, _factors_only())
        factored = _run(directory, phenotype, mode=mode)
        use_fake_jlinalg(monkeypatch, _matrix_only(has_factored=0))
        matrix = _run(directory, phenotype, mode=mode)

        assert factored.n_tested == 72
        comparison = compare_assoc_results(
            factored.associations, matrix.associations, ToleranceConfig()
        )
        assert comparison.passed, comparison

    def test_chromosomes_with_many_snps_keep_the_matrix(self, monkeypatch, tmp_path):
        directory = tmp_path / "many-snps"
        _, phenotype, _ = _write_dataset(
            directory, n=40, snps_per_chromosome=30, seed=8
        )
        use_fake_jlinalg(monkeypatch, _matrix_only(has_factored=1))
        assert _run(directory, phenotype).n_tested == 90

    @pytest.mark.parametrize(*_EIGENPAIR_WRITERS)
    def test_writing_eigenpairs_keeps_the_matrix(
        self, monkeypatch, few_snps, tmp_path, write_eigen, cache_eigen
    ):
        directory, _, phenotype, _ = few_snps
        eigen_dir = tmp_path / "eigen"
        use_fake_jlinalg(monkeypatch, _matrix_only(has_factored=1))
        written = _run(
            directory,
            phenotype,
            loco=LocoConfig(
                eigen_dir=eigen_dir, write_eigen=write_eigen, cache_eigen=cache_eigen
            ),
        )
        use_fake_jlinalg(
            monkeypatch,
            FakeJlinalg(
                blas_has_eigh_factored=1,
                eigh_error=_must_not_run("matrix"),
                eigh_factored_error=_must_not_run("factored"),
            ),
        )
        reread = _run(directory, phenotype, loco=LocoConfig(eigen_dir=eigen_dir))
        comparison = compare_assoc_results(
            reread.associations, written.associations, ToleranceConfig()
        )
        assert comparison.passed, comparison

    @pytest.mark.parametrize(("panel", "factored"), [(20, True), (21, False)])
    def test_width_counts_the_tested_snps_on_each_solved_chromosome(
        self, monkeypatch, tmp_path, panel, factored
    ):
        directory = tmp_path / "wide"
        _, phenotype, _ = _write_dataset(
            directory, n=40, snps_per_chromosome=30, seed=8
        )
        use_fake_jlinalg(
            monkeypatch, _factors_only() if factored else _matrix_only(has_factored=1)
        )
        loco = LocoConfig(snps_indices=np.arange(panel))
        assert 0 < _run(directory, phenotype, loco=loco).n_tested <= panel

    @pytest.mark.parametrize(("floor", "factored"), [(90, True), (91, False)])
    def test_sample_floor_counts_the_analysed_samples(
        self, monkeypatch, few_snps, floor, factored
    ):
        directory, _, phenotype, _ = few_snps
        phenotype = phenotype.copy()
        phenotype[:6] = np.nan
        monkeypatch.setattr(loco_eigen, "FACTORED_MIN_SAMPLES", floor)
        use_fake_jlinalg(
            monkeypatch, _factors_only() if factored else _matrix_only(has_factored=1)
        )
        assert _run(directory, phenotype).n_tested == 72

    @pytest.mark.parametrize("factored", [True, False])
    def test_budget_must_hold_the_second_factor_and_its_scratch(
        self, monkeypatch, few_snps, factored
    ):
        directory, _, phenotype, _ = few_snps
        executions = []
        plan = loco_eigen.plan_loco_eigen_driver

        def recording(execution, available_gb, **options):
            executions.append(execution)
            return plan(execution, available_gb, **options)

        monkeypatch.setattr(loco_eigen, "plan_loco_eigen_driver", recording)
        use_fake_jlinalg(monkeypatch, _factors_only())
        _run(directory, phenotype)
        execution = executions[0]
        retained_gb = loco_eigen.loco_retained_set_for(execution).while_consuming_gb

        def peak_gb(driver: EigenDriver) -> float:
            quote = execution.price(eigen=EigenDriverPlan(driver, 0.0, "probe"))
            return retained_gb + quote.association_gb

        factors_gb = peak_gb(EigenDriver.DSYRDB_FACTORED)
        matrix_gb = peak_gb(EigenDriver.DSYEVD_INPLACE)
        assert matrix_gb < factors_gb
        budget = factors_gb if factored else (matrix_gb + factors_gb) / 2
        use_fake_jlinalg(
            monkeypatch, _factors_only() if factored else _matrix_only(has_factored=1)
        )
        assert _run(directory, phenotype, mem_budget=budget).n_tested == 72
        assert executions[-1].conservative_chunks == execution.conservative_chunks

    def test_read_only_cache_hits_stay_matrices_and_misses_use_factors(
        self, monkeypatch, few_snps, tmp_path
    ):
        directory, _, phenotype, chromosomes = few_snps
        eigen_dir = tmp_path / "eigen"
        use_fake_jlinalg(monkeypatch, _matrix_only(has_factored=1))
        cached = LocoConfig(
            eigen_dir=eigen_dir,
            cache_eigen=True,
            snps_indices=np.flatnonzero(chromosomes == "1"),
        )
        _run(directory, phenotype, loco=cached)
        saved = {path: path.read_bytes() for path in eigen_dir.iterdir()}

        fake = use_fake_jlinalg(monkeypatch, _factors_only())
        solved: list[int] = []
        factor = fake.eigh_factored

        def counted(K, **options):
            solved.append(len(K))
            return factor(K, **options)

        monkeypatch.setattr(fake, "eigh_factored", counted)
        mixed = _run(directory, phenotype, loco=LocoConfig(eigen_dir=eigen_dir))
        use_fake_jlinalg(monkeypatch, _matrix_only(has_factored=0))
        matrix = _run(directory, phenotype)

        assert {path: path.read_bytes() for path in eigen_dir.iterdir()} == saved
        assert len(solved) == 2
        assert mixed.n_tested == 72
        comparison = compare_assoc_results(
            mixed.associations, matrix.associations, ToleranceConfig()
        )
        assert comparison.passed, comparison

    def test_standard_decomposition_returns_the_matrix(self, monkeypatch):
        use_fake_jlinalg(monkeypatch, _matrix_only(has_factored=1))
        rng = np.random.default_rng(9)
        a = rng.normal(size=(12, 12))
        kinship = a @ a.T
        values, vectors = eigendecompose_kinship(
            kinship.copy(), check_memory=False, show_progress=False
        )
        assert isinstance(vectors, np.ndarray)
        np.testing.assert_allclose(kinship @ vectors, vectors * values, atol=1e-10)

    def test_standard_decomposition_refuses_a_factored_plan(self):
        with pytest.raises(ValueError, match="factored eigen plan"):
            eigendecompose_kinship(np.eye(6), eigen_plan=_FORCED_FACTORED)


def test_small_runs_keep_the_matrix_below_the_sample_floor(monkeypatch, few_snps):
    directory, _, phenotype, _ = few_snps
    assert loco_eigen.FACTORED_MIN_SAMPLES > 96
    use_fake_jlinalg(monkeypatch, _matrix_only(has_factored=1))
    assert _run(directory, phenotype).n_tested == 72


def _loco_run(
    bfile: Path, phenotype, *, eigen_plan: EigenDriverPlan, loco: LocoConfig
) -> LocoRun:
    """What ``run_lmm_loco`` resolves, with the eigen driver chosen by the test."""
    dataset = GenotypeDataset.open_plink(bfile)
    samples = AnalysedPhenotype.from_inputs(phenotype, None)
    execution = replace(
        plan_association(
            samples.n_samples,
            dataset.n_variants,
            config=_CONFIG,
            backend="loco",
            n_cvt=samples.n_cvt,
            n_input_samples=dataset.n_samples,
            max_chunk_size=loco.col_chunk_size,
            genotype_encoding=dataset.encoding,
        ),
        kinship=KinshipShape.resolve(
            samples.n_samples, dataset.n_samples, loaded=False, saved=False
        ),
    )
    return LocoRun(dataset, samples, _CONFIG, loco, execution, eigen_plan)


@pytest.mark.parametrize(*_EIGENPAIR_WRITERS)
def test_forced_factored_plan_cannot_write_eigenpairs(
    few_snps, tmp_path, write_eigen, cache_eigen
):
    directory, _, phenotype, _ = few_snps
    run = _loco_run(
        directory / "tiny",
        phenotype,
        eigen_plan=_FORCED_FACTORED,
        loco=LocoConfig(
            eigen_dir=tmp_path / "eigen",
            write_eigen=write_eigen,
            cache_eigen=cache_eigen,
        ),
    )
    with pytest.raises(ValueError, match="cannot be written"):
        run_loco(run, None)


def _loco_kinship(genotypes: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """The centred kinship of the kept SNPs, then centred over the samples."""
    centred = genotypes[:, kept] - genotypes[:, kept].mean(axis=0)
    kinship = centred @ centred.T / kept.sum()
    kinship -= kinship.mean(axis=0)[np.newaxis, :]
    kinship -= kinship.mean(axis=1)[:, np.newaxis]
    return kinship


@pytest.mark.usefixtures("lowered_floor")
@pytest.mark.parametrize("solver", ["numpy factors", "this host"])
def test_default_run_matches_a_dense_solve_per_snp(monkeypatch, few_snps, solver):
    """No eigenvectors on the reference side: one dense GLS fit per SNP.

    On a host with vendor DSYRDB the second case is the default production
    route, and it must solve every chromosome there; elsewhere it is the
    matrix route, checked against the same fits.
    """
    directory, genotypes, phenotype, chromosomes = few_snps
    vendor_solves: list[int] = []
    if solver == "numpy factors":
        use_fake_jlinalg(monkeypatch, _factors_only())
    else:
        vendor = jlinalg.eigh_factored

        def counted(K, **options):
            vendor_solves.append(len(K))
            return vendor(K, **options)

        # allow-patch: count calls into the real vendor solve the run delegates to
        monkeypatch.setattr(jlinalg, "eigh_factored", counted)
    by_rs = {r.rs: r for r in _run(directory, phenotype).associations}
    if solver == "this host":
        assert len(vendor_solves) == (3 if _HAS_FACTORED else 0)
    tol = ToleranceConfig()
    intercept = np.ones((len(phenotype), 1))

    for chromosome in ("1", "2", "3"):
        kinship = _loco_kinship(genotypes, chromosomes != chromosome)
        for j in np.flatnonzero(chromosomes == chromosome)[::4]:
            expected = dense_oracle.optimize(
                kinship, intercept, genotypes[:, j], phenotype, objective="reml"
            )
            actual = by_rs[f"rs{j}"]
            assert abs(actual.beta - expected["beta"]) <= (
                tol.atol
                + tol.beta_rtol * abs(expected["beta"])
                + tol.beta_se_floor * expected["se"]
            )
            np.testing.assert_allclose(actual.se, expected["se"], rtol=tol.se_rtol)
            np.testing.assert_allclose(
                actual.p_wald, expected["p_wald"], rtol=tol.pvalue_rtol
            )
            np.testing.assert_allclose(
                actual.l_remle, expected["l_remle"], rtol=tol.lambda_rtol
            )


@pytest.mark.skipif(
    not _HAS_FACTORED,
    reason="vendor DSYRDB and DSTEDC required; MKL-ILP64 exports them",
)
class TestVendorFactors:
    @pytest.mark.usefixtures("lowered_floor")
    def test_default_plan_on_this_host_is_factored(self, few_snps):
        from jamma.lmm.loco_eigen import factored_rotation_pays, plan_loco_eigen_driver

        directory, _, phenotype, chromosomes = few_snps
        run = _loco_run(
            directory / "tiny",
            phenotype,
            eigen_plan=_FORCED_MATRIX,
            loco=LocoConfig(),
        )
        partitions = {c: np.flatnonzero(chromosomes == c) for c in ("1", "2", "3")}
        assert factored_rotation_pays(partitions, run.execution.n_samples)
        plan = plan_loco_eigen_driver(run.execution, 64.0, allow_factored=True)
        assert plan.driver is EigenDriver.DSYRDB_FACTORED

    @pytest.mark.tier1
    def test_gemma_loco_reference_through_vendor_factors(self):
        require_fixture(
            LOCO.bfile.with_suffix(".bed"),
            LOCO.bfile.with_suffix(".fam"),
            *(LOCO.ref(f"chr{c}") for c in ("1", "2", "3")),
        )
        phenotype = read_fam_phenotypes(LOCO.bfile.with_suffix(".fam"))

        def run(eigen_plan):
            return run_loco(
                _loco_run(
                    LOCO.bfile, phenotype, eigen_plan=eigen_plan, loco=LocoConfig()
                ),
                None,
            ).associations

        factored = run(_FORCED_FACTORED)
        matrix = run(_FORCED_MATRIX)
        between_routes = compare_assoc_results(factored, matrix, ToleranceConfig())
        assert between_routes.passed, between_routes

        gemma_tolerance = ToleranceConfig(lambda_rtol=5e-5)
        for chromosome in ("1", "2", "3"):
            reference = load_gemma_assoc(LOCO.ref(f"chr{chromosome}"))
            ours = [r for r in factored if r.chr == chromosome]
            against_gemma = compare_assoc_results(ours, reference, gemma_tolerance)
            assert against_gemma.passed, against_gemma
