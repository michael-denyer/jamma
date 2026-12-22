"""Filtered streaming kinship reads the genotype file once and returns its accumulator.

Reads are observed at ``bed_reader.open_bed``, the boundary every genotype
stream crosses. A statistics pass that reaches the reader through some other
module binding still shows up here as a second sweep over the SNP columns.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pytest

from jamma.genotype.dataset import GenotypeDataset
from jamma.genotype.snp_filter import compute_snp_filter_mask, compute_snp_stats
from jamma.io import plink
from jamma.kinship import (
    compute_kinship_streaming,
    compute_loco_kinship_streaming,
    stream,
)
from tests.builders import read_plink_genotypes
from tests.fixture_paths import LOCO
from tests.reference.kinship import (
    compute_centered_kinship,
    compute_standardized_kinship,
)
from tests.support import require_fixture

pytestmark = pytest.mark.tier0

MAF = 0.05
MISS = 0.1
FILTER_ROWS = np.arange(40)
ALL_ROWS = np.arange(80)
ONE_SWEEP_OF_61_SNPS_BY_7 = [
    (0, 7),
    (7, 14),
    (14, 21),
    (21, 28),
    (28, 35),
    (35, 42),
    (42, 49),
    (49, 56),
    (56, 61),
]


def _column_range(index) -> tuple[int, int]:
    columns = index[1]
    if isinstance(columns, slice):
        return (columns.start, columns.stop)
    return (int(columns[0]), int(columns[-1]) + 1)


class _RecordingBed:
    """Wrap an open bed-reader handle so each ``read`` logs its column range."""

    def __init__(self, bed, reads: list[tuple[int, int]]):
        self._bed = bed
        self._reads = reads

    def __enter__(self):
        self._bed.__enter__()
        return self

    def __exit__(self, *exc):
        return self._bed.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._bed, name)

    def read(self, index, **kwargs):
        self._reads.append(_column_range(index))
        return self._bed.read(index=index, **kwargs)


def _spy_genotype_reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Record the SNP-column range of every genotype read; reading stays real."""
    reads: list[tuple[int, int]] = []
    real_open_bed = plink.open_bed
    monkeypatch.setattr(
        plink,
        "open_bed",
        lambda *args, **kwargs: _RecordingBed(real_open_bed(*args, **kwargs), reads),
    )
    return reads


def _genotypes(bfile: Path) -> np.ndarray:
    return read_plink_genotypes(bfile).astype(np.float64)


def _kept_columns(genotypes: np.ndarray, rows: np.ndarray) -> np.ndarray:
    means, misses, variances = compute_snp_stats(genotypes[rows])
    keep, _afs, _mafs = compute_snp_filter_mask(
        means, misses, variances, len(rows), MAF, MISS
    )
    return keep


def _reference_kinship(
    mode: str, genotypes: np.ndarray, keep: np.ndarray
) -> np.ndarray:
    reference = (
        compute_centered_kinship if mode == "centered" else compute_standardized_kinship
    )
    return reference(
        genotypes[:, keep], maf_threshold=0.0, miss_threshold=1.0, check_memory=False
    )


@pytest.mark.parametrize("mode", ["centered", "standardized"])
def test_subset_filtered_kinship_reads_the_bed_once(
    asymmetric_plink, monkeypatch, mode
):
    genotypes = _genotypes(asymmetric_plink)
    keep = _kept_columns(genotypes, FILTER_ROWS)
    keep_all = _kept_columns(genotypes, ALL_ROWS)
    assert np.flatnonzero(keep_all & ~keep).tolist() == [0, 57]
    reads = _spy_genotype_reads(monkeypatch)

    K = compute_kinship_streaming(
        GenotypeDataset.open_plink(asymmetric_plink),
        maf_threshold=MAF,
        miss_threshold=MISS,
        check_memory=False,
        show_progress=False,
        mode=mode,
        filter_sample_indices=FILTER_ROWS,
        chunk_size=7,
    )

    assert reads == ONE_SWEEP_OF_61_SNPS_BY_7
    expected = _reference_kinship(mode, genotypes, keep)
    np.testing.assert_allclose(K, expected, rtol=1e-12, atol=1e-14)


def test_ksnps_restriction_is_applied_inside_the_single_read(
    asymmetric_plink, monkeypatch
):
    genotypes = _genotypes(asymmetric_plink)
    keep = _kept_columns(genotypes, ALL_ROWS)
    keep[1::2] = False
    reads = _spy_genotype_reads(monkeypatch)

    K = compute_kinship_streaming(
        GenotypeDataset.open_plink(asymmetric_plink),
        maf_threshold=MAF,
        miss_threshold=MISS,
        check_memory=False,
        show_progress=False,
        ksnps_indices=np.arange(0, 61, 2),
        chunk_size=7,
    )

    assert reads == ONE_SWEEP_OF_61_SNPS_BY_7
    expected = _reference_kinship("centered", genotypes, keep)
    np.testing.assert_allclose(K, expected, rtol=1e-12, atol=1e-14)


def test_one_loco_snp_needs_no_replay_even_with_one_chromosome_per_pass(monkeypatch):
    """Test one SNP on the last chromosome against the full LOCO scan.

    A budget below the read buffer with the memory check disabled forces
    one chromosome per pass regardless of the BLAS backend.
    """
    from jamma.io import read_fam_phenotypes
    from jamma.lmm.loco import LocoConfig, run_lmm_loco
    from jamma.lmm.schema import LmmConfig
    from jamma.validation.compare import compare_assoc_results

    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    config = LmmConfig(mem_budget=0.001, check_memory=False, show_progress=False)
    full = run_lmm_loco(dataset, phenotypes, config=config)
    reads = _spy_genotype_reads(monkeypatch)
    selected = run_lmm_loco(
        dataset,
        phenotypes,
        config=config,
        loco=LocoConfig(snps_indices=np.array([350])),
    )

    assert reads == [(0, 500), (350, 351)]
    expected = [row for row in full.associations if row.rs == "rs0350"]
    assert selected.n_tested == len(expected) == 1
    assert compare_assoc_results(selected.associations, expected).passed


def test_restricted_loco_replays_only_the_next_requested_chromosome(monkeypatch):
    """Chromosome 2 contributes to both denominators but needs no BED replay."""
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    compute = partial(
        compute_loco_kinship_streaming,
        dataset,
        ksnps_indices=np.arange(450),
        chunk_size=128,
        filter_sample_indices=np.arange(90),
        show_progress=False,
        consumer_gb=0.0,
    )
    reference = compute()
    full = reference.materialize()
    reads = _spy_genotype_reads(monkeypatch)
    selected = compute(output_chromosomes={"3", "1"}, _max_batch_chrs=1)
    matrices = selected.materialize()

    assert reads == [
        (0, 128),
        (128, 256),
        (256, 384),
        (384, 500),
        (350, 384),
        (384, 450),
    ]
    assert list(matrices) == ["1", "3"]
    for chrom, matrix in matrices.items():
        np.testing.assert_array_equal(matrix, full[chrom])
    for field in ("col_means", "miss_counts", "col_vars", "info", "global_indices"):
        np.testing.assert_array_equal(
            getattr(selected.snp_stats, field), getattr(reference.snp_stats, field)
        )


def test_out_of_range_ksnps_index_is_rejected(asymmetric_plink):
    with pytest.raises(ValueError, match=r"-ksnps index 61 out of range for 61 SNPs"):
        compute_kinship_streaming(
            GenotypeDataset.open_plink(asymmetric_plink),
            ksnps_indices=np.array([0, 61]),
            check_memory=False,
            show_progress=False,
        )


@pytest.mark.parametrize("filtered", [False, True])
def test_streaming_kinship_returns_its_accumulator(
    asymmetric_plink, monkeypatch, filtered
):
    accumulators: list[np.ndarray] = []
    real_accumulate = stream.accumulate_kinship

    def recording(K: np.ndarray, X: np.ndarray) -> None:
        accumulators.append(K)
        real_accumulate(K, X)

    monkeypatch.setattr(stream, "accumulate_kinship", recording)

    K = compute_kinship_streaming(
        GenotypeDataset.open_plink(asymmetric_plink),
        maf_threshold=MAF if filtered else 0.0,
        miss_threshold=MISS if filtered else 1.0,
        filter_sample_indices=FILTER_ROWS if filtered else None,
        check_memory=False,
        show_progress=False,
    )

    assert np.shares_memory(K, accumulators[0])


def test_no_surviving_snp_raises_with_the_filter_in_the_message(asymmetric_plink):
    with pytest.raises(ValueError, match=r"No SNPs passed filtering \(maf>=0.6"):
        compute_kinship_streaming(
            GenotypeDataset.open_plink(asymmetric_plink),
            maf_threshold=0.6,
            check_memory=False,
            show_progress=False,
        )
