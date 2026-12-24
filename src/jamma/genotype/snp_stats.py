"""Streamed SNP statistics and SNP-list restriction.

This module owns the arrays and denominator metadata produced by streamed
SNP-statistics passes, and the SNP-list restriction applied to them. Callers
own where genotype chunks come from. The per-chunk statistics and the QC
masks (MAF, missing rate, monomorphism, HWE) live in ``snp_filter``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from loguru import logger
from numpy.typing import DTypeLike

from jamma.genotype.snp_filter import (
    compute_hwe_pvalues,
    compute_snp_filter_mask,
    validate_snp_indices,
)
from jamma.io.plink import validate_genotype_values
from jamma.jlinalg import compute_snp_stats_chunk

HWE_BLOCK = 10_000
COVARIATE_BLOCK = 1_000


def _readonly_1d(
    name: str, values: np.ndarray, dtype: DTypeLike | None = None
) -> np.ndarray:
    arr = np.asarray(values) if dtype is None else np.asarray(values, dtype=dtype)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got ndim={arr.ndim}")
    arr.flags.writeable = False
    return arr


def _same_shape(name: str, expected: tuple[int, ...], arr: np.ndarray) -> None:
    if arr.shape != expected:
        raise ValueError(f"{name} shape mismatch: expected {expected}, got {arr.shape}")


@dataclass(frozen=True, slots=True)
class HweCounts:
    """Per-SNP genotype counts for HWE filtering."""

    n_aa: np.ndarray
    n_ab: np.ndarray
    n_bb: np.ndarray

    def __post_init__(self) -> None:
        n_aa = _readonly_1d("n_aa", self.n_aa, np.int64)
        n_ab = _readonly_1d("n_ab", self.n_ab, np.int64)
        n_bb = _readonly_1d("n_bb", self.n_bb, np.int64)
        _same_shape("n_ab", n_aa.shape, n_ab)
        _same_shape("n_bb", n_aa.shape, n_bb)
        object.__setattr__(self, "n_aa", n_aa)
        object.__setattr__(self, "n_ab", n_ab)
        object.__setattr__(self, "n_bb", n_bb)


@dataclass(frozen=True, slots=True)
class SnpStats:
    """Per-SNP statistics over one explicit sample population.

    ``n_samples`` is the denominator for missingness. ``info`` is the
    imputation INFO score per SNP; None means 1.0 for every SNP, the value
    of hard-call genotypes, whose dosage variance given the data is zero.
    """

    col_means: np.ndarray
    miss_counts: np.ndarray
    col_vars: np.ndarray
    n_samples: int
    n_unexpected: int = 0
    hwe_counts: HweCounts | None = None
    global_indices: np.ndarray | None = None
    info: np.ndarray | None = None

    def __post_init__(self) -> None:
        col_means = _readonly_1d("col_means", self.col_means, np.float64)
        miss_counts = _readonly_1d("miss_counts", self.miss_counts, np.intp)
        col_vars = _readonly_1d("col_vars", self.col_vars, np.float64)
        _same_shape("miss_counts", col_means.shape, miss_counts)
        _same_shape("col_vars", col_means.shape, col_vars)

        if self.n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {self.n_samples}")
        if self.hwe_counts is not None:
            _same_shape("hwe_counts", col_means.shape, self.hwe_counts.n_aa)

        if self.global_indices is None:
            global_indices = np.arange(col_means.shape[0], dtype=np.intp)
        else:
            global_indices = _readonly_1d(
                "global_indices", self.global_indices, np.intp
            )
            _same_shape("global_indices", col_means.shape, global_indices)

        global_indices.flags.writeable = False
        if self.info is None:
            info = np.ones(col_means.shape[0], dtype=np.float64)
            info.flags.writeable = False
        else:
            info = _readonly_1d("info", self.info, np.float64)
            _same_shape("info", col_means.shape, info)
        object.__setattr__(self, "col_means", col_means)
        object.__setattr__(self, "miss_counts", miss_counts)
        object.__setattr__(self, "col_vars", col_vars)
        object.__setattr__(self, "global_indices", global_indices)
        object.__setattr__(self, "info", info)

    @property
    def n_snps(self) -> int:
        return self.col_means.shape[0]


@dataclass(frozen=True, slots=True)
class SnpFilterSpec:
    """SNP filter parameters applied to a ``SnpStats`` population.

    ``info_threshold`` keeps SNPs with INFO >= the threshold, GCTA's
    inclusive ``--info``; 0.0 disables the filter. ``r2_threshold`` needs
    the genotypes, so ``bind_prepared_genotypes`` applies it, not
    ``filter_snp_stats``; 1.0 disables it.
    """

    maf_threshold: float
    miss_threshold: float
    restrict_indices: np.ndarray | None = None
    hwe_threshold: float = 0.0
    restrict_label: str = "SNP list"
    info_threshold: float = 0.0
    partition: np.ndarray | None = None
    r2_threshold: float = 1.0

    def __post_init__(self) -> None:
        if self.hwe_threshold < 0:
            raise ValueError("hwe_threshold must be >= 0")
        if self.info_threshold < 0:
            raise ValueError("info_threshold must be >= 0")
        if self.restrict_indices is not None:
            indices = validate_snp_indices(
                self.restrict_indices, None, "restrict_indices"
            )
            object.__setattr__(self, "restrict_indices", indices)


@dataclass(frozen=True, slots=True)
class SnpSelection:
    """Filtered SNP set and output statistics aligned to filtered SNP order."""

    indices: np.ndarray
    filtered_afs: np.ndarray
    filtered_miss: np.ndarray
    filtered_means: np.ndarray
    n_hwe_removed: int = 0

    def __post_init__(self) -> None:
        indices = _readonly_1d("indices", self.indices, np.intp)
        filtered_afs = _readonly_1d("filtered_afs", self.filtered_afs, np.float64)
        filtered_miss = _readonly_1d("filtered_miss", self.filtered_miss, int)
        filtered_means = _readonly_1d("filtered_means", self.filtered_means, np.float64)
        _same_shape("filtered_afs", indices.shape, filtered_afs)
        _same_shape("filtered_miss", indices.shape, filtered_miss)
        _same_shape("filtered_means", indices.shape, filtered_means)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "filtered_afs", filtered_afs)
        object.__setattr__(self, "filtered_miss", filtered_miss)
        object.__setattr__(self, "filtered_means", filtered_means)

    def where(self, keep: np.ndarray) -> SnpSelection:
        """The SNPs that the boolean ``keep`` marks, in the same order."""
        return SnpSelection(
            indices=self.indices[keep],
            filtered_afs=self.filtered_afs[keep],
            filtered_miss=self.filtered_miss[keep],
            filtered_means=self.filtered_means[keep],
            n_hwe_removed=self.n_hwe_removed,
        )


def _apply_global_index_restriction(
    snp_mask: np.ndarray,
    global_indices: np.ndarray,
    restrict_indices: np.ndarray,
    label: str,
) -> None:
    """Intersect the active mask with the requested global indices, by value.

    Range validation does not belong here: this population may be one
    chromosome of a larger file, so an index beyond ``global_indices`` is
    routine, not an error. Callers holding the full SNP count validate with
    :func:`jamma.genotype.snp_filter.validate_snp_indices` before reaching this.
    """
    if len(restrict_indices) == 0:
        snp_mask[:] = False
        logger.info(f"{label}: restricting to 0 requested SNPs (all filtered)")
        return

    active = np.where(snp_mask)[0]
    pos = np.searchsorted(restrict_indices, global_indices[active])
    pos = np.clip(pos, 0, len(restrict_indices) - 1)
    in_list = restrict_indices[pos] == global_indices[active]
    snp_mask[active[~in_list]] = False
    retained = int(np.sum(snp_mask))
    logger.info(
        f"{label}: restricting to {len(restrict_indices)} requested SNPs "
        f"({retained} retained after intersection)"
    )


def collect_snp_stats_from_chunks(
    chunks: Iterable[tuple[np.ndarray, int, int]],
    *,
    n_snps: int,
    n_samples: int,
    global_indices: np.ndarray | None = None,
    include_hwe: bool = False,
    validate_genotypes: bool = False,
    info: np.ndarray | None = None,
) -> SnpStats:
    """Collect SNP stats from chunks whose start/end are local SNP offsets.

    ``info`` is passed to ``SnpStats`` once every chunk is consumed, so a
    chunk generator may fill it as it yields.
    """
    col_means = np.zeros(n_snps, dtype=np.float64)
    miss_counts = np.zeros(n_snps, dtype=np.intp)
    col_vars = np.zeros(n_snps, dtype=np.float64)
    n_aa = np.zeros(n_snps, dtype=np.int64) if include_hwe else None
    n_ab = np.zeros(n_snps, dtype=np.int64) if include_hwe else None
    n_bb = np.zeros(n_snps, dtype=np.int64) if include_hwe else None
    n_unexpected = 0

    for chunk, start, end in chunks:
        if end <= start:
            continue
        expected_width = end - start
        if chunk.shape != (n_samples, expected_width):
            raise ValueError(
                "SNP stats chunk shape mismatch: expected "
                f"({n_samples}, {expected_width}), got {chunk.shape}"
            )

        if include_hwe:
            assert n_aa is not None
            assert n_ab is not None
            assert n_bb is not None
            compute_snp_stats_chunk(
                chunk,
                col_means[start:end],
                miss_counts[start:end],
                col_vars[start:end],
                n_aa[start:end],
                n_ab[start:end],
                n_bb[start:end],
            )
        else:
            compute_snp_stats_chunk(
                chunk,
                col_means[start:end],
                miss_counts[start:end],
                col_vars[start:end],
            )
        if validate_genotypes:
            n_unexpected += validate_genotype_values(chunk)
        del chunk

    hwe_counts = None
    if include_hwe:
        assert n_aa is not None
        assert n_ab is not None
        assert n_bb is not None
        hwe_counts = HweCounts(n_aa, n_ab, n_bb)

    return SnpStats(
        col_means=col_means,
        miss_counts=miss_counts,
        col_vars=col_vars,
        n_samples=n_samples,
        n_unexpected=n_unexpected,
        hwe_counts=hwe_counts,
        global_indices=global_indices,
        info=info,
    )


def filter_snp_stats(stats: SnpStats, spec: SnpFilterSpec) -> SnpSelection:
    """Apply MAF, missingness, monomorphism, SNP-list, INFO and HWE filters."""
    global_indices = stats.global_indices
    info = stats.info
    assert global_indices is not None
    assert info is not None
    partition = validate_snp_indices(spec.partition, stats.n_snps, "partition")
    population = slice(None) if partition is None else partition
    snp_mask, allele_freqs, mafs = compute_snp_filter_mask(
        stats.col_means[population],
        stats.miss_counts[population],
        stats.col_vars[population],
        stats.n_samples,
        spec.maf_threshold,
        spec.miss_threshold,
    )

    del mafs
    if spec.restrict_indices is not None:
        _apply_global_index_restriction(
            snp_mask,
            global_indices[population],
            spec.restrict_indices,
            spec.restrict_label,
        )

    if spec.info_threshold > 0:
        info_pass = info[population] >= spec.info_threshold
        n_info_removed = int(np.sum(~info_pass & snp_mask))
        snp_mask &= info_pass
        logger.info(
            f"INFO filter: {n_info_removed} SNPs removed (INFO < {spec.info_threshold})"
        )

    n_hwe_removed = 0
    if spec.hwe_threshold > 0:
        if stats.hwe_counts is None:
            raise ValueError("hwe_threshold requires HWE counts in SnpStats")
        for start in range(0, len(snp_mask), HWE_BLOCK):
            block = slice(start, start + HWE_BLOCK)
            cols = block if partition is None else partition[block]
            hwe_pass = (
                compute_hwe_pvalues(
                    stats.hwe_counts.n_aa[cols],
                    stats.hwe_counts.n_ab[cols],
                    stats.hwe_counts.n_bb[cols],
                )
                >= spec.hwe_threshold
            )
            n_hwe_removed += int(np.sum(~hwe_pass & snp_mask[block]))
            snp_mask[block] &= hwe_pass
        logger.info(
            f"HWE filter: {n_hwe_removed} SNPs removed (p < {spec.hwe_threshold})"
        )

    selected = np.flatnonzero(snp_mask) if partition is None else partition[snp_mask]
    filtered_afs = allele_freqs[snp_mask]
    del allele_freqs, snp_mask
    return SnpSelection(
        indices=global_indices[selected],
        filtered_afs=filtered_afs,
        filtered_miss=stats.miss_counts[selected],
        filtered_means=stats.col_means[selected],
        n_hwe_removed=n_hwe_removed,
    )
