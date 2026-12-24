"""Prepared genotype coordinates shared by every NumPy LMM run."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from jamma.genotype.snp_filter import covariate_r2
from jamma.genotype.snp_stats import (
    COVARIATE_BLOCK,
    SnpFilterSpec,
    SnpSelection,
    SnpStats,
    filter_snp_stats,
)
from jamma.genotype.variants import SnpMeta
from jamma.lmm.impute import impute_missing_inplace

if TYPE_CHECKING:
    from jamma.lmm.chunk_runner_numpy import RawLmmChunk


@dataclass(frozen=True, slots=True)
class SampleBasis:
    """Analyzed positions in one source's run-local row coordinates."""

    positions: np.ndarray
    source_row_count: int

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions, dtype=np.intp)
        if positions.ndim != 1:
            raise ValueError(f"positions must be 1-D, got ndim={positions.ndim}")
        if self.source_row_count < 0:
            raise ValueError(
                f"source_row_count must be >= 0, got {self.source_row_count}"
            )
        if len(positions) > 0:
            if positions[0] < 0 or positions[-1] >= self.source_row_count:
                raise ValueError("sample positions fall outside the source row range")
            if len(positions) > 1 and np.any(np.diff(positions) <= 0):
                raise ValueError("sample positions must be strictly increasing")
        positions.flags.writeable = False
        object.__setattr__(self, "positions", positions)

    @classmethod
    def from_mask(cls, valid_mask: np.ndarray) -> SampleBasis:
        """Build the analyzed positions from the runner's valid-sample mask."""
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.ndim != 1:
            raise ValueError(f"valid_mask must be 1-D, got ndim={mask.ndim}")
        return cls(np.flatnonzero(mask), mask.shape[0])

    def within(self, n_rows: int) -> SampleBasis:
        """Where the analysed samples sit in a matrix planned with ``n_rows`` rows.

        A matrix planned over the analysed samples alone holds nothing to cut.
        A full matrix in its place then fits no count and is refused, not cut.
        """
        if n_rows == self.source_row_count:
            return self
        return SampleBasis(np.arange(self.analyzed_sample_count), n_rows)

    @property
    def analyzed_sample_count(self) -> int:
        return self.positions.shape[0]

    @property
    def is_all_samples(self) -> bool:
        return self.analyzed_sample_count == self.source_row_count


@dataclass(frozen=True, slots=True)
class PreparedGenotypes:
    """One source, sample basis, selection, and aligned chunk stream."""

    snp_meta: SnpMeta
    selection: SnpSelection
    n_unexpected: int
    analyzed_sample_count: int
    sample_basis: SampleBasis
    chunk_factory: Callable[[int], Iterator[RawLmmChunk]] = field(
        compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.n_unexpected < 0:
            raise ValueError(f"n_unexpected must be >= 0, got {self.n_unexpected}")
        if self.analyzed_sample_count < 1:
            raise ValueError(
                f"analyzed_sample_count must be >= 1, got {self.analyzed_sample_count}"
            )
        if self.analyzed_sample_count != self.sample_basis.analyzed_sample_count:
            raise ValueError(
                "analyzed_sample_count must match sample_basis: "
                f"got {self.analyzed_sample_count} and "
                f"{self.sample_basis.analyzed_sample_count}"
            )
        indices = self.selection.indices
        if len(indices) > 0 and (
            np.any(indices < 0) or np.any(indices >= len(self.snp_meta))
        ):
            raise ValueError("selected SNP identities fall outside paired SnpMeta")

    @property
    def n_filtered(self) -> int:
        return self.selection.indices.shape[0]

    @property
    def imputation_means(self) -> np.ndarray:
        return self.selection.filtered_means

    def chunks(self, chunk_size: int) -> Iterator[RawLmmChunk]:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        return self.chunk_factory(chunk_size)


def _drop_explained_snps(
    selection: SnpSelection,
    chunks: Iterator[RawLmmChunk],
    covariates: np.ndarray,
    r2_threshold: float,
) -> SnpSelection:
    """Drop the SNPs that the covariates explain beyond ``r2_threshold``.

    ``chunks`` streams the dosages of ``selection``. Missing dosages become the
    SNP mean, as they do for the association test.
    """
    basis = np.linalg.qr(covariates)[0]
    keep = np.empty(len(selection.indices), dtype=bool)
    for chunk in chunks:
        cols = slice(chunk.filtered_start, chunk.filtered_end)
        impute_missing_inplace(chunk.genotypes, selection.filtered_means[cols])
        keep[cols] = covariate_r2(chunk.genotypes, basis) <= r2_threshold
        del chunk
    logger.info(
        f"Covariate r2 filter: {np.count_nonzero(~keep)} SNPs removed "
        f"(r2 > {r2_threshold})"
    )
    return selection.where(keep)


def bind_prepared_genotypes(
    *,
    snp_meta: SnpMeta,
    stats: SnpStats,
    filters: SnpFilterSpec,
    sample_basis: SampleBasis,
    chunk_source: Callable[[SnpSelection, int], Iterator[RawLmmChunk]],
    covariates: np.ndarray | None = None,
) -> PreparedGenotypes:
    """Filter one statistics population and bind its matching chunk stream.

    ``chunk_source`` is a generator function taking (selection, chunk_size);
    the filtered selection is bound here so ``PreparedGenotypes.chunks``
    only ever streams the SNPs this preparation selected. With a covariate
    beside the intercept, ``filters.r2_threshold`` costs one more read of the
    SNPs that pass the other filters.
    """
    selection = filter_snp_stats(stats, filters)
    if (
        covariates is not None
        and covariates.shape[1] > 1
        and filters.r2_threshold < 1
        and len(selection.indices) > 0
    ):
        selection = _drop_explained_snps(
            selection,
            chunk_source(selection, COVARIATE_BLOCK),
            covariates,
            filters.r2_threshold,
        )
    return PreparedGenotypes(
        snp_meta=snp_meta,
        selection=selection,
        n_unexpected=stats.n_unexpected,
        analyzed_sample_count=stats.n_samples,
        sample_basis=sample_basis,
        chunk_factory=partial(chunk_source, selection),
    )
