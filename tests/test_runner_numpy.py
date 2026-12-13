"""Validation tests for the NumPy LMM runner against GEMMA reference output.

Validates that run_lmm_association_numpy produces GEMMA-equivalent p-values for all
four LMM modes (Wald, LRT, Score, All). Tests compare directly against GEMMA reference
files (see GEMMA_EQUIVALENCE.md for tolerance rationale).
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pytest

from jamma.genotype.dataset import GenotypeDataset
from jamma.io import read_fam_phenotypes
from jamma.kinship.io import read_kinship_matrix
from jamma.lmm.assoc_output import AssocResult
from jamma.lmm.runner_numpy import run_lmm_association_numpy
from jamma.lmm.schema import LmmConfig
from jamma.validation import (
    ToleranceConfig,
    compare_assoc_results,
    load_gemma_assoc,
)
from tests.builders import make_runner_synthetic_data, read_plink_genotypes
from tests.fixture_paths import (
    MOUSE,
    NUMPY_GEMMA_TOLERANCES,
    SYNTHETIC,
)
from tests.support import require_fixture, requires_c


@pytest.fixture
def mouse_hs1940_data():
    """Load mouse_hs1940 PLINK data, kinship, phenotypes, and snp_info."""
    genotypes = read_plink_genotypes(MOUSE.bfile)
    kinship = read_kinship_matrix(MOUSE.kinship)
    phenotypes = read_fam_phenotypes(MOUSE.fam)
    snp_info = GenotypeDataset.open_plink(MOUSE.bfile).variants
    return genotypes, kinship, phenotypes, snp_info


@pytest.fixture
def mouse_hs1940_data_with_covariates(mouse_hs1940_data):
    """Load mouse_hs1940 data plus its covariates as the file supplies them.

    The covariates.txt file has no constant column, so the runner appends the
    intercept the same way GEMMA's CheckCvt does with -c.
    """
    genotypes, kinship, phenotypes, snp_info = mouse_hs1940_data
    covariates = np.loadtxt(MOUSE.covariates)
    return genotypes, kinship, phenotypes, snp_info, covariates


@pytest.mark.tier0
def test_numpy_runner_returns_list_of_assoc_result(synthetic_data):
    """Type check: NumPy runner returns LmmRunResult with AssocResult items."""
    from jamma.lmm.schema import LmmConfig, LmmRunResult

    genotypes, kinship, phenotypes, snp_info = synthetic_data
    run_result = run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes,
        kinship=kinship,
        snp_info=snp_info,
        config=LmmConfig(lmm_mode=1, show_progress=False),
    )
    results = run_result.associations
    assert isinstance(run_result, LmmRunResult), (
        f"Expected LmmRunResult, got {type(run_result)}"
    )
    assert len(results) > 0, "Expected at least one result"
    assert isinstance(results[0], AssocResult), (
        f"Expected AssocResult, got {type(results[0])}"
    )
    assert run_result.pve is not None, "PVE should be populated"
    assert 0 <= run_result.pve <= 1, f"PVE should be in [0, 1], got {run_result.pve}"
    assert run_result.pve_se is not None, (
        "PVE SE should be populated for synthetic data"
    )
    assert run_result.pve_se > 0, f"PVE SE should be positive, got {run_result.pve_se}"


@pytest.mark.tier0
def test_public_runner_supplied_eigenpairs_take_precedence(synthetic_data):
    """Supplying kinship alongside eigenpairs produces the eigenpair result."""
    from jamma.lmm.eigen import eigendecompose_kinship

    genotypes, kinship, phenotypes, snp_info = synthetic_data
    eigenvalues, eigenvectors = eigendecompose_kinship(
        kinship.copy(), check_memory=False
    )
    config = LmmConfig(lmm_mode=1, check_memory=False, show_progress=False)
    common: dict[str, Any] = {
        "genotypes": genotypes,
        "phenotypes": phenotypes,
        "snp_info": snp_info,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "config": config,
    }

    supplied = run_lmm_association_numpy(kinship=None, **common)
    both = run_lmm_association_numpy(kinship=np.full_like(kinship, np.nan), **common)

    assert both.associations == supplied.associations
    assert both.n_tested == supplied.n_tested
    assert both.pve == supplied.pve
    assert both.pve_se == supplied.pve_se


@pytest.mark.tier0
def test_numpy_runner_empty_after_filter(synthetic_data):
    """Edge case: returns LmmRunResult with empty associations."""
    genotypes, kinship, phenotypes, snp_info = synthetic_data
    constant_genotypes = np.full_like(genotypes, 2.0)
    run_result = run_lmm_association_numpy(
        genotypes=constant_genotypes,
        phenotypes=phenotypes,
        kinship=kinship,
        snp_info=snp_info,
        config=LmmConfig(lmm_mode=1, show_progress=False),
    )
    results = run_result.associations
    assert len(results) == 0, f"Expected empty results, got {len(results)} results"
    assert run_result.pve is None, "PVE should be None when no SNPs pass filter"


_SYNTHETIC_MODE_REFS = [
    pytest.param(1, SYNTHETIC.ref("wald"), id="wald"),
    pytest.param(2, SYNTHETIC.ref("lrt"), id="lrt"),
    pytest.param(3, SYNTHETIC.ref("score"), id="score"),
    pytest.param(4, SYNTHETIC.ref("all"), id="all"),
]


@pytest.mark.tier1
@pytest.mark.parametrize("lmm_mode,reference_path", _SYNTHETIC_MODE_REFS)
def test_numpy_runner_synthetic(synthetic_data, lmm_mode, reference_path):
    """NumPy runner matches GEMMA reference on gemma_synthetic for each mode."""
    genotypes, kinship, phenotypes, snp_info = synthetic_data
    run_result = run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes,
        kinship=kinship,
        snp_info=snp_info,
        config=LmmConfig(lmm_mode=lmm_mode, show_progress=False),
    )
    results = run_result.associations
    reference = load_gemma_assoc(reference_path)
    tolerances = ToleranceConfig(lambda_rtol=5e-5)
    comparison = compare_assoc_results(results, reference, tolerances)
    assert comparison.passed, (
        f"NumPy mode {lmm_mode} (synthetic) vs GEMMA failed:\n{comparison}"
    )


_MOUSE_HS1940_MODE_REFS = [
    pytest.param(2, MOUSE.ref("lrt"), id="lrt"),
    pytest.param(3, MOUSE.ref("score"), id="score"),
    pytest.param(4, MOUSE.ref("all"), id="all"),
]


@pytest.mark.slow
@pytest.mark.tier2
@pytest.mark.parametrize("lmm_mode,reference_path", _MOUSE_HS1940_MODE_REFS)
def test_numpy_runner_mouse_hs1940(mouse_hs1940_data, lmm_mode, reference_path):
    """NumPy runner matches GEMMA on mouse_hs1940 for each mode."""
    genotypes, kinship, phenotypes, snp_info = mouse_hs1940_data
    run_result = run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes,
        kinship=kinship,
        snp_info=snp_info,
        config=LmmConfig(lmm_mode=lmm_mode, show_progress=False),
    )
    results = run_result.associations
    reference = load_gemma_assoc(reference_path)
    comparison = compare_assoc_results(results, reference, NUMPY_GEMMA_TOLERANCES)
    assert comparison.passed, (
        f"NumPy mode {lmm_mode} (mouse_hs1940) vs GEMMA failed:\n{comparison}"
    )


_SYNTHETIC_COVAR_MODE_REFS = [
    pytest.param(1, SYNTHETIC.ref("covar_wald"), id="wald"),
    pytest.param(2, SYNTHETIC.ref("covar_lrt"), id="lrt"),
    pytest.param(3, SYNTHETIC.ref("covar_score"), id="score"),
    pytest.param(4, SYNTHETIC.ref("covar_all"), id="all"),
]


@pytest.mark.tier1
@pytest.mark.parametrize("lmm_mode,reference_path", _SYNTHETIC_COVAR_MODE_REFS)
def test_numpy_runner_covar_synthetic(
    synthetic_data_with_covariates, lmm_mode, reference_path
):
    """NumPy runner with covariates matches GEMMA reference on synthetic data."""
    genotypes, kinship, phenotypes, snp_info, covariates = (
        synthetic_data_with_covariates
    )
    run_result = run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes,
        kinship=kinship,
        snp_info=snp_info,
        covariates=covariates,
        config=LmmConfig(lmm_mode=lmm_mode, show_progress=False),
    )
    results = run_result.associations
    reference = load_gemma_assoc(reference_path)
    tolerances = ToleranceConfig(lambda_rtol=5e-5)
    comparison = compare_assoc_results(results, reference, tolerances)
    assert comparison.passed, (
        f"NumPy mode {lmm_mode}+covar (synthetic) vs GEMMA failed:\n{comparison}"
    )


@pytest.mark.tier1
def test_numpy_runner_nan_covariate_row_equals_explicit_drop(
    synthetic_data_with_covariates,
):
    """A sample with missing covariates is dropped, and the intercept is still seen.

    GEMMA's CheckCvt tests for a constant column over the analysed samples
    only, so a NaN row must neither crash the run nor hide the intercept
    column that the remaining rows carry.
    """
    genotypes, kinship, phenotypes, snp_info, covariates = (
        synthetic_data_with_covariates
    )
    cov = covariates.copy()
    cov[5, :] = np.nan
    config = LmmConfig(lmm_mode=1, show_progress=False)

    masked = run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes,
        kinship=kinship.copy(),
        snp_info=snp_info,
        covariates=cov,
        config=config,
    ).associations

    keep = np.ones(len(phenotypes), dtype=bool)
    keep[5] = False
    explicit = run_lmm_association_numpy(
        genotypes=genotypes[keep],
        phenotypes=phenotypes[keep],
        kinship=kinship[np.ix_(keep, keep)].copy(),
        snp_info=snp_info,
        covariates=covariates[keep],
        config=config,
    ).associations

    assert len(masked) == len(explicit) > 0
    for a, b in zip(masked, explicit, strict=True):
        for field, value in asdict(a).items():
            other = asdict(b)[field]
            if isinstance(value, float):
                assert value == pytest.approx(other, rel=1e-12, nan_ok=True), field
            else:
                assert value == other, field


_MOUSE_HS1940_COVAR_MODE_REFS = [
    pytest.param(1, MOUSE.ref("covar_wald"), id="wald"),
    pytest.param(2, MOUSE.ref("covar_lrt"), id="lrt"),
    pytest.param(3, MOUSE.ref("covar_score"), id="score"),
    pytest.param(4, MOUSE.ref("covar_all"), id="all"),
]


@pytest.mark.slow
@pytest.mark.tier2
@pytest.mark.parametrize("lmm_mode,reference_path", _MOUSE_HS1940_COVAR_MODE_REFS)
def test_numpy_runner_covar_mouse_hs1940(
    mouse_hs1940_data_with_covariates, lmm_mode, reference_path
):
    """NumPy runner with covariates matches GEMMA on mouse_hs1940."""
    genotypes, kinship, phenotypes, snp_info, covariates = (
        mouse_hs1940_data_with_covariates
    )
    run_result = run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes,
        kinship=kinship,
        snp_info=snp_info,
        covariates=covariates,
        config=LmmConfig(lmm_mode=lmm_mode, show_progress=False),
    )
    results = run_result.associations
    reference = load_gemma_assoc(reference_path)
    comparison = compare_assoc_results(results, reference, NUMPY_GEMMA_TOLERANCES)
    assert comparison.passed, (
        f"NumPy mode {lmm_mode}+covar (mouse_hs1940) vs GEMMA failed:\n{comparison}"
    )


@pytest.mark.tier1
def test_numpy_multi_chunk_pvalue_equivalence(monkeypatch):
    """p-values are identical regardless of chunk_size (single vs. multi-chunk).

    Forces multi-chunk mode by monkeypatching compute_chunk_size_numpy to
    return 50, then compares p_wald against a single-chunk run.  Pre-computed
    eigendecomp is passed to both calls to avoid repeated O(n^3) work and to
    ensure the only difference is the chunking path.
    """
    require_fixture(
        MOUSE.bed,
        MOUSE.fam,
        MOUSE.kinship,
    )

    genotypes = read_plink_genotypes(MOUSE.bfile)
    kinship = read_kinship_matrix(MOUSE.kinship)
    phenotypes = read_fam_phenotypes(MOUSE.fam)
    snp_info = GenotypeDataset.open_plink(MOUSE.bfile).variants

    valid_mask = ~np.isnan(phenotypes)
    kinship_filtered = kinship[np.ix_(valid_mask, valid_mask)]
    eigenvalues, eigenvectors = np.linalg.eigh(kinship_filtered)

    common_kwargs: dict[str, Any] = {
        "genotypes": genotypes,
        "phenotypes": phenotypes,
        "kinship": None,
        "snp_info": snp_info,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "config": LmmConfig(lmm_mode=1, check_memory=False, show_progress=False),
        "output_path": None,
    }

    result_single = run_lmm_association_numpy(**common_kwargs)

    monkeypatch.setattr(
        "jamma.lmm.chunk_sizing.compute_chunk_size_numpy",
        lambda *args, **kwargs: 50,
    )
    result_multi = run_lmm_association_numpy(**common_kwargs)

    p_single = np.array([r.p_wald for r in result_single.associations])
    p_multi = np.array([r.p_wald for r in result_multi.associations])

    np.testing.assert_allclose(
        p_single,
        p_multi,
        rtol=1e-10,
        err_msg="p_wald values differ between single-chunk and multi-chunk runs",
    )


@pytest.mark.tier1
def test_imputation_skipped_on_clean_data():
    """Imputation guard skips np.where when no NaN values present (RUN-06).

    Verifies that the imputation code path handles clean data correctly
    (the guard clause doesn't break the data flow).
    """
    rng = np.random.default_rng(42)
    n_samples, n_snps = 100, 50

    genotypes = rng.choice([0.0, 1.0, 2.0], size=(n_samples, n_snps))
    assert not np.any(np.isnan(genotypes)), "Test expects no missing values"

    phenotypes = rng.standard_normal(n_samples)
    kinship = np.eye(n_samples, dtype=np.float64)
    snp_info = [
        {"chr": "1", "rs": f"rs{i}", "pos": i * 1000, "a1": "A", "a0": "T"}
        for i in range(n_snps)
    ]

    run_result = run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes,
        kinship=kinship,
        snp_info=snp_info,
        config=LmmConfig(
            maf_threshold=0.0,
            miss_threshold=1.0,
            check_memory=False,
            show_progress=False,
            lmm_mode=1,
        ),
    )
    results = run_result.associations

    assert len(results) > 0
    for r in results[:5]:
        assert np.isfinite(r.beta), f"beta is not finite: {r.beta}"


@pytest.mark.tier1
def test_imputation_applies_on_missing_data():
    """Imputation guard correctly imputes when NaN values are present (RUN-06)."""
    rng = np.random.default_rng(42)
    n_samples, n_snps = 100, 50

    genotypes = rng.choice([0.0, 1.0, 2.0], size=(n_samples, n_snps))
    genotypes[0, 0] = np.nan
    genotypes[5, 3] = np.nan
    genotypes[10, 10] = np.nan

    phenotypes = rng.standard_normal(n_samples)
    kinship = np.eye(n_samples, dtype=np.float64)
    snp_info = [
        {"chr": "1", "rs": f"rs{i}", "pos": i * 1000, "a1": "A", "a0": "T"}
        for i in range(n_snps)
    ]

    run_result = run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes,
        kinship=kinship,
        snp_info=snp_info,
        config=LmmConfig(
            maf_threshold=0.0,
            miss_threshold=1.0,
            check_memory=False,
            show_progress=False,
            lmm_mode=1,
        ),
    )
    results = run_result.associations

    assert len(results) > 0
    for r in results[:5]:
        assert np.isfinite(r.beta), f"beta is not finite: {r.beta}"


@pytest.mark.tier0
@pytest.mark.parametrize("use_c", [pytest.param(True, marks=requires_c), False])
@pytest.mark.parametrize("layout", ["column-major", "strided"])
def test_readonly_wald_matches_row_major_after_filtering(layout, use_c, request):
    """Split the row-major reference at the filtered SNP to avoid a sparse gather."""
    if not use_c:
        request.getfixturevalue("no_c_kernels")
    G, y, K, info = make_runner_synthetic_data(n_samples=80, n_snps=24)
    filtered_index = 17
    G[:, filtered_index] = 0
    G[[2, 3, 5], [0, 12, 23]] = np.nan
    values, vectors = np.linalg.eigh(K)

    def run(genotypes, width):
        return run_lmm_association_numpy(
            genotypes=genotypes,
            phenotypes=y,
            kinship=None,
            snp_info=info,
            eigenvalues=values,
            eigenvectors=vectors,
            max_chunk_size=width,
            config=LmmConfig(show_progress=False),
        )

    expected = run(G.copy(order="C"), filtered_index)
    if layout == "strided":
        backing = np.full((160, 48), -1, dtype=np.float32)
        source = backing[1::2, ::2]
        source[:] = G
    else:
        source = backing = np.asfortranarray(G, dtype=np.float32)
    original = backing.copy()
    source.flags.writeable = False
    actual = run(source, 11)
    assert [row.rs for row in actual.associations] == [
        snp["rs"] for i, snp in enumerate(info) if i != filtered_index
    ]
    assert compare_assoc_results(actual.associations, expected.associations).passed
    assert actual.pve == expected.pve
    assert actual.pve_se == expected.pve_se
    np.testing.assert_array_equal(backing, original)


@pytest.mark.tier1
def test_inplace_imputation_does_not_corrupt_source():
    """In-place mean imputation must leave the source genotypes untouched."""
    rng = np.random.default_rng(99)
    n_samples, n_snps = 80, 30

    genotypes = rng.choice([0.0, 1.0, 2.0], size=(n_samples, n_snps))
    genotypes[0, 0] = np.nan
    genotypes[3, 5] = np.nan
    genotypes[7, 29] = np.nan

    original = genotypes.copy()

    phenotypes = rng.standard_normal(n_samples)
    kinship = np.eye(n_samples, dtype=np.float64)
    snp_info = [
        {"chr": "1", "rs": f"rs{i}", "pos": i * 1000, "a1": "A", "a0": "T"}
        for i in range(n_snps)
    ]

    run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes,
        kinship=kinship,
        snp_info=snp_info,
        config=LmmConfig(
            maf_threshold=0.0,
            miss_threshold=1.0,
            check_memory=False,
            show_progress=False,
            lmm_mode=1,
        ),
    )

    np.testing.assert_array_equal(
        genotypes,
        original,
        err_msg="In-place imputation corrupted the source genotypes array",
    )


@pytest.mark.tier1
def test_inplace_imputation_preserves_dtype():
    """In-place imputation must preserve the chunk's dtype.

    nanmean returns the same dtype as the input, so both chunk and means
    are float32 (or float64).  The in-place pattern must not change dtype.
    """
    for dtype in [np.float32, np.float64]:
        chunk = np.array(
            [[0.0, np.nan], [1.0, 2.0], [2.0, 1.0]],
            dtype=dtype,
        )
        chunk_means = np.nanmean(chunk, axis=0)
        assert chunk_means.dtype == dtype

        missing = np.isnan(chunk)
        chunk[missing] = np.take(chunk_means, np.where(missing)[1])

        assert chunk.dtype == dtype, (
            f"Expected {dtype} after imputation, got {chunk.dtype}"
        )
        np.testing.assert_allclose(chunk[0, 1], 1.5, rtol=1e-6)


@pytest.mark.tier1
def test_inplace_imputation_replaces_nan_with_column_mean():
    """Verify the np.take imputation pattern fills NaN positions with column means.

    Directly tests the pattern used by all LMM runners:
        chunk[missing] = np.take(chunk_means, np.where(missing)[1])
    """
    chunk = np.array(
        [
            [0.0, np.nan, 2.0],
            [1.0, 1.0, np.nan],
            [2.0, 2.0, 1.0],
            [np.nan, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    chunk_means = np.nanmean(chunk, axis=0)

    missing = np.isnan(chunk)
    assert missing.any()
    chunk[missing] = np.take(chunk_means, np.where(missing)[1])

    assert not np.any(np.isnan(chunk)), "NaNs remain after imputation"

    expected = np.array(
        [
            [0.0, 1.0, 2.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(chunk, expected)


@pytest.mark.tier0
def test_numpy_runner_centres_supplied_kinship(synthetic_data):
    """A supplied kinship is centred, so adding a constant matrix is a no-op.

    GEMMA centres the analysed kinship (CenterMatrix) before eigendecomposing.
    Centring annihilates the all-ones direction, so K and K + c*J yield the
    same model. Before the fix the runner eigendecomposed the raw kinship, so
    the constant shifted every MLE, LRT and Score result.
    """
    from jamma.lmm.schema import LmmConfig

    genotypes, kinship, phenotypes, snp_info = synthetic_data
    config = LmmConfig(lmm_mode=4, show_progress=False)

    base = run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes,
        kinship=kinship.copy(),
        snp_info=snp_info,
        config=config,
    ).associations
    shifted = run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes,
        kinship=kinship + 1.0,
        snp_info=snp_info,
        config=config,
    ).associations

    assert len(base) == len(shifted)
    for a, b in zip(base, shifted, strict=True):
        for field in ("beta", "se", "p_wald", "p_lrt", "p_score", "l_mle", "l_remle"):
            va, vb = getattr(a, field), getattr(b, field)
            if va is None or (isinstance(va, float) and np.isnan(va)):
                continue
            np.testing.assert_allclose(vb, va, rtol=1e-9, atol=1e-12, err_msg=field)


def _run_mode4(synthetic_data, scale: float):
    genotypes, kinship, phenotypes, snp_info = synthetic_data
    return run_lmm_association_numpy(
        genotypes=genotypes,
        phenotypes=phenotypes * scale,
        kinship=kinship.copy(),
        snp_info=snp_info,
        config=LmmConfig(lmm_mode=4, show_progress=False),
    ).associations


@pytest.mark.tier0
@pytest.mark.parametrize(
    "use_c",
    [pytest.param(True, marks=requires_c, id="c"), pytest.param(False, id="numpy")],
)
def test_results_are_scale_equivariant(synthetic_data, use_c, request):
    """Rescaling the phenotype rescales beta and se and leaves everything else.

    The LMM is scale-equivariant and GEMMA reproduces that to 2e-16. An
    absolute floor of 1e-8 on P_yy broke it once the residual sum of squares
    fell below the floor: lambda landed on the kink and every p-value moved.
    """
    if not use_c:
        request.getfixturevalue("no_c_kernels")

    scale = 1e-6
    base, small = _run_mode4(synthetic_data, 1.0), _run_mode4(synthetic_data, scale)

    for a, b in zip(base, small, strict=True):
        if a.beta is None or np.isnan(a.beta):
            continue
        np.testing.assert_allclose(b.beta, a.beta * scale, rtol=1e-6, err_msg="beta")
        np.testing.assert_allclose(b.se, a.se * scale, rtol=1e-6, err_msg="se")
        for field in ("p_wald", "p_lrt", "p_score", "l_mle", "l_remle"):
            np.testing.assert_allclose(
                getattr(b, field), getattr(a, field), rtol=1e-6, err_msg=field
            )
