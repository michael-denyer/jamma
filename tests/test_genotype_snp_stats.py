"""Tests for shared streamed SNP statistics and filtering."""

import numpy as np
import pytest

from jamma.genotype.snp_filter import compute_snp_stats
from jamma.genotype.snp_stats import (
    HweCounts,
    SnpFilterSpec,
    SnpStats,
    collect_snp_stats_from_chunks,
    filter_snp_stats,
)

pytestmark = pytest.mark.tier0


def test_collect_snp_stats_from_chunks_matches_shared_stats_kernel():
    genotypes = np.array(
        [
            [0.0, 1.0, 2.0, np.nan],
            [1.0, np.nan, 2.0, 0.0],
            [2.0, 1.0, np.nan, 1.0],
        ],
        dtype=np.float64,
    )
    chunks = [(genotypes[:, :2], 0, 2), (genotypes[:, 2:], 2, 4)]

    stats = collect_snp_stats_from_chunks(
        chunks,
        n_snps=4,
        n_samples=3,
        include_hwe=True,
        validate_genotypes=True,
    )
    expected_means, expected_miss, expected_vars = compute_snp_stats(genotypes)

    np.testing.assert_allclose(stats.col_means, expected_means)
    np.testing.assert_array_equal(stats.miss_counts, expected_miss)
    np.testing.assert_allclose(stats.col_vars, expected_vars)
    assert stats.n_samples == 3
    assert stats.n_unexpected == 0
    assert stats.hwe_counts is not None
    assert stats.hwe_counts.n_aa.shape == (4,)


def test_filter_snp_stats_uses_stats_sample_count_as_denominator():
    stats = SnpStats(
        col_means=np.array([1.0, 1.0]),
        miss_counts=np.array([1, 3]),
        col_vars=np.array([1.0, 1.0]),
        n_samples=4,
    )

    selection = filter_snp_stats(
        stats,
        SnpFilterSpec(maf_threshold=0.0, miss_threshold=0.5),
    )

    np.testing.assert_array_equal(selection.indices, [0])
    np.testing.assert_array_equal(selection.filtered_miss, [1])


def test_filter_snp_stats_restricts_subset_by_global_indices():
    stats = SnpStats(
        col_means=np.ones(4),
        miss_counts=np.zeros(4, dtype=np.intp),
        col_vars=np.ones(4),
        n_samples=10,
        global_indices=np.array([10, 12, 15, 18]),
    )

    selection = filter_snp_stats(
        stats,
        SnpFilterSpec(
            maf_threshold=0.0,
            miss_threshold=1.0,
            restrict_indices=np.array([12, 18]),
            restrict_label="test SNP list",
        ),
    )

    np.testing.assert_array_equal(selection.indices, [12, 18])
    np.testing.assert_array_equal(selection.filtered_means, stats.col_means[[1, 3]])


def test_filter_snp_stats_applies_hwe_counts():
    stats = SnpStats(
        col_means=np.array([1.0, 1.0]),
        miss_counts=np.array([0, 0]),
        col_vars=np.array([1.0, 1.0]),
        n_samples=100,
        hwe_counts=HweCounts(
            n_aa=np.array([25, 50]),
            n_ab=np.array([50, 0]),
            n_bb=np.array([25, 50]),
        ),
    )

    selection = filter_snp_stats(
        stats,
        SnpFilterSpec(
            maf_threshold=0.0,
            miss_threshold=1.0,
            hwe_threshold=0.001,
        ),
    )

    np.testing.assert_array_equal(selection.indices, [0])
    assert selection.n_hwe_removed == 1


def test_filter_snp_stats_hwe_threshold_requires_hwe_counts():
    stats = SnpStats(
        col_means=np.array([1.0, 1.0]),
        miss_counts=np.array([0, 0]),
        col_vars=np.array([1.0, 1.0]),
        n_samples=100,
    )

    with pytest.raises(ValueError, match="hwe_threshold requires HWE counts"):
        filter_snp_stats(
            stats,
            SnpFilterSpec(maf_threshold=0.0, miss_threshold=1.0, hwe_threshold=0.001),
        )


@pytest.mark.parametrize(
    "partition", [np.array([-1]), np.array([0, 0]), np.array([False, True])]
)
def test_chromosome_positions_cannot_alias_other_statistics(partition):
    stats = SnpStats(np.ones(2), np.zeros(2, dtype=np.intp), np.ones(2), 10)
    with pytest.raises(ValueError, match="partition"):
        filter_snp_stats(stats, SnpFilterSpec(0.0, 1.0, partition=partition))


def test_positional_info_threshold_is_preserved():
    stats = SnpStats(
        np.ones(2),
        np.zeros(2, dtype=np.intp),
        np.ones(2),
        10,
        info=np.array([0.3, 0.8]),
    )
    selected = filter_snp_stats(stats, SnpFilterSpec(0.0, 1.0, None, 0.0, "test", 0.5))
    np.testing.assert_array_equal(selected.indices, [1])
