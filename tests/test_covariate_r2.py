"""SNPs that the covariates explain are left out, as GEMMA's ``-r2`` does.

``tests/fixtures/gemma_r2`` holds GEMMA 0.98.5 runs whose covariates are an
intercept and one SNP, over 300 SNPs around that SNP. At the default level only
exact copies of the covariate go. At 0.5 the runs also pin what GEMMA measures:
a share of the SNP's uncentred sum of squares over the analysed samples.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner

from jamma.cli import main
from jamma.genotype.dataset import GenotypeDataset
from jamma.gwas import gwas
from jamma.kinship.io import read_kinship_matrix
from jamma.lmm.schema import LmmConfig
from jamma.validation import compare_assoc_results
from jamma.validation.compare import load_gemma_assoc
from tests.fixture_paths import (
    BGEN_PARITY,
    MOUSE,
    R2_ASSOC,
    R2_COVARIATES,
    R2_SNPS,
)
from tests.reference.bgen import decode_file
from tests.support import require_fixture, requires_c


def _mouse(tmp_path: Path, name: str, **options: Any) -> Path:
    """Run the fixture's SNP window and return the association file."""
    require_fixture(MOUSE.bed, MOUSE.kinship, R2_COVARIATES, R2_SNPS)
    gwas(
        MOUSE.bfile,
        snps_file=R2_SNPS,
        output_dir=tmp_path,
        output_prefix=name,
        show_progress=False,
        check_memory=False,
        no_telemetry=True,
        **options,
    )
    return tmp_path / f"{name}.assoc.txt"


def _tested(path: Path) -> list[str]:
    return [row.rs for row in load_gemma_assoc(path)]


@pytest.mark.tier1
@pytest.mark.parametrize("backend", ["numpy", "numpy-streaming"])
@pytest.mark.parametrize(("options", "run"), [({}, "default"), ({"r2": 0.5}, "050")])
def test_association_matches_gemma(
    tmp_path: Path, backend: str, options: dict[str, float], run: str
):
    require_fixture(R2_ASSOC[run])
    path = _mouse(
        tmp_path,
        "run",
        backend=backend,
        kinship_file=MOUSE.kinship,
        covariate_file=R2_COVARIATES,
        **options,
    )

    expected = load_gemma_assoc(R2_ASSOC[run])
    assert _tested(path) == [row.rs for row in expected]
    comparison = compare_assoc_results(load_gemma_assoc(path), expected)
    assert comparison.passed, str(comparison)


@pytest.mark.tier1
@pytest.mark.parametrize(("options", "run"), [({}, "default"), ({"r2": 0.5}, "050")])
def test_loco_tests_the_snps_gemma_tests(
    tmp_path: Path, options: dict[str, float], run: str
):
    """The first run writes eigenpairs, and the second reads them back.

    The cache is keyed by output prefix, so both runs share one. A run that
    recomputes writes files under new names.
    """
    require_fixture(R2_ASSOC[run])
    eigen_files = []
    for name in ("computed", "cached"):
        path = _mouse(
            tmp_path / name,
            "run",
            loco=True,
            cache_eigen=True,
            eigen_dir=tmp_path / "eigen",
            covariate_file=R2_COVARIATES,
            **options,
        )
        assert _tested(path) == _tested(R2_ASSOC[run]), name
        eigen_files.append(sorted((tmp_path / "eigen").iterdir()))
    assert eigen_files[0] == eigen_files[1]


@pytest.mark.tier1
def test_the_filter_leaves_the_kinship_snps_alone(tmp_path: Path):
    """A computed kinship reuses its SNP statistics; only association narrows."""
    require_fixture(R2_ASSOC["050"])
    paths = {
        r2: _mouse(
            tmp_path,
            f"r{r2}",
            covariate_file=R2_COVARIATES,
            save_kinship=True,
            r2=r2,
        )
        for r2 in (0.5, 1.0)
    }

    assert _tested(paths[0.5]) == _tested(R2_ASSOC["050"])
    np.testing.assert_array_equal(
        read_kinship_matrix(tmp_path / "r0.5.cXX.npy"),
        read_kinship_matrix(tmp_path / "r1.0.cXX.npy"),
    )


@pytest.mark.tier1
@requires_c
@pytest.mark.parametrize("loco", [False, True])
def test_bgen_dosages_are_filtered_over_the_analysed_samples(
    tmp_path: Path, loco: bool
):
    """Expected SNPs come from a least-squares fit of the decoded dosages."""
    require_fixture(*BGEN_PARITY.paths)
    dosages = decode_file(BGEN_PARITY.bgen).dosages
    first = np.genfromtxt(BGEN_PARITY.phenotypes, usecols=[0])
    complete = np.flatnonzero(~np.isnan(dosages).any(axis=0))
    covariates = np.column_stack([np.ones(len(dosages)), dosages[:, complete[0]]])
    covariate_file = tmp_path / "covariates.txt"
    np.savetxt(covariate_file, covariates)

    def run(name: str, r2: float) -> list[str]:
        gwas(
            bgen=BGEN_PARITY.bgen,
            phenotype_file=BGEN_PARITY.phenotypes,
            kinship_file=None if loco else BGEN_PARITY.kinship,
            loco=loco,
            covariate_file=covariate_file,
            r2=r2,
            output_dir=tmp_path,
            output_prefix=name,
            show_progress=False,
            check_memory=False,
            no_telemetry=True,
        )
        return _tested(tmp_path / f"{name}.assoc.txt")

    rows = np.flatnonzero(~np.isnan(first) & (first != -9))
    X = dosages[rows]
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    W = covariates[rows]
    fitted = W @ np.linalg.lstsq(W, X, rcond=None)[0]
    total = np.sum(X**2, axis=0)
    r2 = np.sum(fitted**2, axis=0) / np.where(total > 0, total, np.inf)
    rs = GenotypeDataset.open_bgen(
        BGEN_PARITY.bgen, BGEN_PARITY.sample, BGEN_PARITY.bgi
    ).variants.rs
    explained = {name for name, value in zip(rs, r2, strict=True) if value > 0.6}

    everything = run("all", 1.0)
    kept = run("kept", 0.6)
    assert 0 < len(kept) < len(everything)
    assert kept == [name for name in everything if name not in explained]


@pytest.mark.tier1
def test_r2_of_one_turns_the_filter_off(tmp_path: Path):
    path = _mouse(
        tmp_path,
        "off",
        kinship_file=MOUSE.kinship,
        covariate_file=R2_COVARIATES,
        r2=1.0,
    )
    assert "rs3674785" in _tested(path)


@pytest.mark.tier1
def test_an_intercept_alone_filters_nothing(tmp_path: Path):
    """An intercept explains part of every SNP, so GEMMA skips a lone column."""
    strict, off = (
        _mouse(tmp_path, f"r{r2}", kinship_file=MOUSE.kinship, r2=r2)
        for r2 in (0.0, 1.0)
    )
    assert strict.read_bytes() == off.read_bytes()


@pytest.mark.tier1
def test_dropping_every_snp_writes_a_header(tmp_path: Path):
    path = _mouse(
        tmp_path,
        "none",
        kinship_file=MOUSE.kinship,
        covariate_file=R2_COVARIATES,
        r2=0.0,
    )
    assert len(path.read_text().splitlines()) == 1


@pytest.mark.tier0
@pytest.mark.parametrize("r2", [-0.1, 1.1, float("nan")])
def test_r2_outside_zero_to_one_is_rejected(r2: float):
    with pytest.raises(ValueError, match=r"r2_threshold must be in \[0, 1\]"):
        LmmConfig(r2_threshold=r2)


@pytest.mark.tier0
def test_cli_rejects_an_r2_above_one(tmp_path: Path):
    args = ["-bfile", str(MOUSE.bfile), "-k", str(MOUSE.kinship), "-lmm", "1"]
    result = CliRunner().invoke(main, [*args, "-r2", "2", "-outdir", str(tmp_path)])
    assert result.exit_code == 2
    assert "r2_threshold must be in [0, 1]" in result.output
