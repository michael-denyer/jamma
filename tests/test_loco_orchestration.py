"""Companion to test_loco_numpy.py (which covers the NumPy LOCO computation
paths) and test_loco_eigen_cache.py (which covers cache I/O).
"""

import numpy as np
import pytest
from loguru import logger

from jamma.genotype.dataset import GenotypeDataset
from jamma.io import read_fam_phenotypes
from jamma.kinship.loco import (
    LocoKinshipStream,
    _yield_loco_matrices,
    compute_loco_kinship_streaming,
)
from jamma.kinship.stream import SnpStatsSink
from jamma.lmm.loco import LocoConfig, run_lmm_loco
from jamma.lmm.schema import LmmConfig
from jamma.utils import chr_sort_key
from tests.fixture_paths import LOCO
from tests.support import require_fixture

pytestmark = pytest.mark.tier0


class TestChromosomeSortKey:
    """Verify biological chromosome ordering."""

    def test_numeric_order(self):
        """Numeric chromosomes sort by integer value, not lexicographically."""
        chrs = ["1", "10", "11", "2", "20", "3", "9", "22"]
        result = sorted(chrs, key=chr_sort_key)
        assert result == ["1", "2", "3", "9", "10", "11", "20", "22"]

    def test_special_chromosomes_after_numeric(self):
        """X, Y, XY, MT sort after numeric chromosomes."""
        chrs = ["X", "1", "MT", "22", "Y"]
        result = sorted(chrs, key=chr_sort_key)
        assert result == ["1", "22", "X", "Y", "MT"]

    def test_case_insensitive_specials(self):
        """Special chromosome names are case-insensitive."""
        chrs = ["x", "y", "mt", "1"]
        result = sorted(chrs, key=chr_sort_key)
        assert result == ["1", "x", "y", "mt"]

    def test_unknown_chromosomes_sort_last(self):
        """Unknown chromosome names sort after all known ones, alphabetically."""
        chrs = ["1", "X", "scaffold_17", "Un"]
        result = sorted(chrs, key=chr_sort_key)
        assert result == ["1", "X", "Un", "scaffold_17"]

    def test_m_alias_for_mt(self):
        """'M' is an alias for 'MT' (both are mitochondrial)."""
        chrs = ["1", "M", "MT"]
        result = sorted(chrs, key=chr_sort_key)
        assert result == ["1", "M", "MT"]

    def test_full_human_karyotype(self):
        """All human chromosomes in correct biological order."""
        chrs = [str(i) for i in range(1, 23)] + ["X", "Y", "XY", "MT"]
        shuffled = chrs.copy()
        np.random.default_rng(0).shuffle(shuffled)
        assert sorted(shuffled, key=chr_sort_key) == chrs


def _loco_fixtures(n=10):
    """Shared LOCO test fixtures: S_full, S_chr, n_chr_filtered, K_loco_buf."""
    chr_names = ["1", "2", "3"]
    S_full = np.eye(n, dtype=np.float64) * 3.0
    S_chr = {
        name: np.eye(n, dtype=np.float64) * (i + 1) for i, name in enumerate(chr_names)
    }
    n_chr_filtered = dict.fromkeys(chr_names, 10)
    K_loco_buf = np.empty((n, n), dtype=np.float64)
    return S_full, S_chr, n_chr_filtered, K_loco_buf


class TestLocoKinshipStreamMaterialize:
    """Verify LocoKinshipStream.materialize() copies each K_loco, breaking aliasing."""

    def test_materialize_yields_independent_arrays(self):
        """materialize() must produce a distinct K_loco per chromosome."""
        S_full, S_chr, n_chr_filtered, K_loco_buf = _loco_fixtures()

        stream = LocoKinshipStream(
            _matrices=_yield_loco_matrices(
                S_full,
                S_chr,
                ["1", "2", "3"],
                n_chr_filtered,
                n_filtered=30,
                K_loco_buf=K_loco_buf,
            ),
            _stats=SnpStatsSink.for_snps(1),
        )
        results = stream.materialize()

        assert not np.allclose(results["1"], results["2"]), (
            "Chromosomes 1 and 2 should have different K_loco matrices"
        )
        assert not np.allclose(results["1"], results["3"]), (
            "Chromosomes 1 and 3 should have different K_loco matrices"
        )
        assert not np.allclose(results["2"], results["3"]), (
            "Chromosomes 2 and 3 should have different K_loco matrices"
        )


class TestYieldLocoMatricesBufferReuse:
    """Verify the shared-buffer yield is correct when each matrix is consumed first."""

    def test_sequential_consumption_produces_correct_values(self):
        """Each yielded matrix is correct when copied before advancing."""
        S_full, _, n_chr_filtered, K_loco_buf = _loco_fixtures()

        reference = {
            chr_name: K.copy()
            for chr_name, K in _yield_loco_matrices(
                S_full,
                _loco_fixtures()[1],
                ["1", "2", "3"],
                n_chr_filtered,
                n_filtered=30,
                K_loco_buf=K_loco_buf.copy(),
            )
        }

        sequential_results = {}
        for chr_name, K_loco in _yield_loco_matrices(
            S_full,
            _loco_fixtures()[1],
            ["1", "2", "3"],
            n_chr_filtered,
            n_filtered=30,
            K_loco_buf=K_loco_buf,
        ):
            sequential_results[chr_name] = K_loco.copy()

        for chr_name in reference:
            np.testing.assert_array_equal(
                sequential_results[chr_name],
                reference[chr_name],
                err_msg=f"chr {chr_name} mismatch under buffer reuse",
            )

    def test_dict_materialization_aliases_all_to_last(self):
        """dict() on the raw yields aliases every entry to the final buffer.

        This is the hazard LocoKinshipStream.materialize() exists to avoid; the
        raw generator is documented as consume-once for exactly this reason.
        """
        S_full, S_chr, n_chr_filtered, K_loco_buf = _loco_fixtures()

        results = dict(
            _yield_loco_matrices(
                S_full,
                S_chr,
                ["1", "2", "3"],
                n_chr_filtered,
                n_filtered=30,
                K_loco_buf=K_loco_buf,
            )
        )
        assert results["1"].base is results["3"].base or results["1"] is results["3"]
        assert np.array_equal(results["1"], results["3"])


def _loco_run(*, phenotypes=None, lmm_mode=1, **loco_fields):
    messages: list[str] = []
    sink = logger.add(messages.append, level="INFO", format="{message}")
    try:
        result = run_lmm_loco(
            GenotypeDataset.open_plink(LOCO.bfile),
            read_fam_phenotypes(LOCO.fam) if phenotypes is None else phenotypes,
            config=LmmConfig(
                lmm_mode=lmm_mode, check_memory=False, show_progress=False
            ),
            loco=LocoConfig(**loco_fields),
        )
    finally:
        logger.remove(sink)
    pve_lines = [m.strip() for m in messages if "PVE computed from" in m]
    return result, pve_lines


@pytest.mark.parametrize(
    ("indices", "expected"),
    [(np.array([]), []), (np.array([2], dtype=object), ["rs0002"])],
)
def test_loco_restriction_uses_the_same_indices_for_solves_and_tests(indices, expected):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    result, _ = _loco_run(snps_indices=indices)
    assert [row.rs for row in result.associations] == expected


def test_loco_does_not_round_a_fractional_snp_index():
    with pytest.raises(ValueError, match="integer"):
        LocoConfig(snps_indices=np.array([1.5]))


def test_out_of_range_snp_index_names_the_snps_option():
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    with pytest.raises(ValueError, match=r"-snps index 10000 out of range"):
        _loco_run(snps_indices=np.array([10_000]))


def test_restricted_loco_saves_every_kinship_matrix(tmp_path):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    result, _ = _loco_run(snps_indices=np.array([350]), kinship_output_dir=tmp_path)
    assert [row.rs for row in result.associations] == ["rs0350"]
    reference = compute_loco_kinship_streaming(
        GenotypeDataset.open_plink(LOCO.bfile), show_progress=False, consumer_gb=0.0
    )
    for chrom, matrix in reference:
        saved = np.load(tmp_path / f"result.loco.cXX.chr{chrom}.npy")
        np.testing.assert_array_equal(saved, matrix)


def test_saving_full_kinship_does_not_change_results_when_samples_drop(tmp_path):
    """A saved matrix covers every sample, so that run must cut it to the analysed."""
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    phenotypes[::10] = np.nan

    built_over_analysed, _ = _loco_run(phenotypes=phenotypes, lmm_mode=4)
    cut_from_full, _ = _loco_run(
        phenotypes=phenotypes, lmm_mode=4, kinship_output_dir=tmp_path
    )

    n_samples = len(phenotypes)
    for chrom in ("1", "2", "3"):
        saved = np.load(tmp_path / f"result.loco.cXX.chr{chrom}.npy")
        assert saved.shape == (n_samples, n_samples)
    expected, actual = built_over_analysed.associations, cut_from_full.associations
    assert [row.rs for row in actual] == [row.rs for row in expected]
    assert cut_from_full.pve == pytest.approx(built_over_analysed.pve, rel=1e-6)
    for field in ("beta", "se", "logl_H1", "p_wald", "p_score", "p_lrt"):
        np.testing.assert_allclose(
            [getattr(row, field) for row in actual],
            [getattr(row, field) for row in expected],
            rtol=1e-6,
            atol=1e-9,
            err_msg=field,
        )


def test_restricted_loco_writes_a_complete_eigen_cache(tmp_path):
    from jamma.lmm.eigen_cache import read_eigen_cache_manifest, resolve_eigen_cache

    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    result, _ = _loco_run(
        snps_indices=np.array([350]), write_eigen=True, eigen_dir=tmp_path
    )
    assert [row.rs for row in result.associations] == ["rs0350"]
    manifest = read_eigen_cache_manifest(tmp_path, "result")
    assert manifest is not None
    assert (
        resolve_eigen_cache(manifest, tmp_path, "result", ["1", "2", "3"]) is not None
    )


class TestChromosomeWithoutKinshipSnps:
    @pytest.mark.parametrize(
        "max_batch_chrs", [None, 1], ids=["single-pass", "multi-pass"]
    )
    @pytest.mark.parametrize("empty_chr", ["1", "2", "3"])
    def test_stream_keeps_chromosome_order_and_yields_full_kinship(
        self, empty_chr, max_batch_chrs
    ):
        require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
        ds = GenotypeDataset.open_plink(LOCO.bfile)
        ksnps = np.flatnonzero(ds.variants.chr != empty_chr)

        matrices = compute_loco_kinship_streaming(
            GenotypeDataset.open_plink(LOCO.bfile),
            ksnps_indices=ksnps,
            check_memory=False,
            show_progress=False,
            consumer_gb=0.0,
            _max_batch_chrs=max_batch_chrs,
        ).materialize()

        assert list(matrices) == ["1", "2", "3"]
        p = len(ksnps)
        p_c = {c: int(np.sum(ds.variants.chr[ksnps] == c)) for c in matrices}
        s_full_minus_s_c = {
            c: matrices[c] * (p - p_c[c]) for c in matrices if c != empty_chr
        }
        assert len(s_full_minus_s_c) == 2
        s_full = sum(s_full_minus_s_c.values())
        np.testing.assert_allclose(
            matrices[empty_chr], s_full / p, rtol=1e-12, atol=1e-14
        )

    def test_run_lmm_loco_tests_in_chromosome_order_with_pve_from_chr_1(self):
        require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
        ds = GenotypeDataset.open_plink(LOCO.bfile)
        ksnps = np.flatnonzero(ds.variants.chr != "1")

        result, pve_lines = _loco_run(ksnps_indices=ksnps)
        chr_1_only, _ = _loco_run(
            ksnps_indices=ksnps,
            snps_indices=np.flatnonzero(ds.variants.chr == "1"),
        )

        assert list(dict.fromkeys(r.chr for r in result.associations)) == [
            "1",
            "2",
            "3",
        ]
        assert pve_lines == []
        assert result.pve == pytest.approx(chr_1_only.pve, rel=1e-9)

    def test_pve_log_names_the_first_tested_chromosome(self):
        require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
        ds = GenotypeDataset.open_plink(LOCO.bfile)

        result, pve_lines = _loco_run(
            snps_indices=np.flatnonzero(ds.variants.chr != "1")
        )

        assert list(dict.fromkeys(r.chr for r in result.associations)) == ["2", "3"]
        assert pve_lines == [
            "PVE computed from chromosome 2 (earlier chromosomes had no SNPs to test)"
        ]
