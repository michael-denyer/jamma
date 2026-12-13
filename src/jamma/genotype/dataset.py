"""Format-neutral genotype input: samples x variants, streamed in blocks.

``GenotypeDataset`` is the one type a genotype consumer needs. File formats
plug in as private ``_GenotypeReader`` strategies that know bytes and nothing
else, so column validation, progress, row selection, statistics and
partitions live here once. ``GenotypeEncoding`` says what one stored value
means; every capability a consumer might branch on derives from it.
"""

from __future__ import annotations

import enum
import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol, final

import numpy as np
from bed_reader import open_bed

from jamma import jlinalg
from jamma.core.memory import array_gb
from jamma.core.progress import progress_iterator
from jamma.core.threading import get_physical_core_count
from jamma.genotype.info import info_from_quantised, info_from_sums
from jamma.genotype.snp_filter import validate_snp_indices
from jamma.genotype.snp_stats import SnpStats, collect_snp_stats_from_chunks
from jamma.genotype.variants import SnpMeta
from jamma.io.bgen import ProbabilityBlock, bgen_read_workspace_bytes, open_bgen_reader
from jamma.io.plink import (
    PlinkReader,
    parse_bim_positions,
    read_bim_table,
    read_fam_table,
    validate_plink_dimensions,
)

DEFAULT_BLOCK = 10_000


class GenotypeEncoding(enum.Enum):
    """What one stored genotype value is.

    HARD_CALLS: counts of the counted allele in {0, 1, 2}, or NaN. PLINK
        ``.bed`` files and in-memory matrices. HWE genotype classes exist.
    PROBABILITIES: expected dosages of the counted allele derived from
        genotype probabilities. Fractional values fall in no HWE class.
    """

    HARD_CALLS = "hard_calls"
    PROBABILITIES = "probabilities"

    def block_overhead_gb(self, n_input: int, n_selected: int, width: int) -> float:
        """Peak GB beyond one float64 block while it is read and handed over.

        A PROBABILITIES read holds its decode buffers beside the dosages. A
        consumer that cuts the block to ``n_selected`` rows, or makes it
        C-contiguous, copies it after ``dosages`` has released those buffers,
        so the two never coexist.
        """
        workspace = (
            bgen_read_workspace_bytes(n_input, width) / 1e9
            if self is GenotypeEncoding.PROBABILITIES
            else 0.0
        )
        return max(workspace, array_gb(n_selected, width))

    @property
    def supports_hwe(self) -> bool:
        """True when HWE genotype-class counts are meaningful."""
        return self is GenotypeEncoding.HARD_CALLS

    @property
    def supports_info(self) -> bool:
        """True when INFO can differ from 1, so an INFO filter is meaningful."""
        return self is GenotypeEncoding.PROBABILITIES

    @property
    def supports_materialize(self) -> bool:
        """True when float32 holds every value exactly, so ``materialize`` may."""
        return self is GenotypeEncoding.HARD_CALLS

    @property
    def validates_hard_calls(self) -> bool:
        """True when statistics count values outside {0, 1, 2, NaN}."""
        return self is GenotypeEncoding.HARD_CALLS


@dataclass(frozen=True, slots=True)
class SampleTable:
    """Sample identities in dataset row order; row i of every block is sample i.

    Attributes:
        fid: Family ID per sample (str).
        iid: Individual ID per sample (str).
    """

    fid: np.ndarray
    iid: np.ndarray

    def __post_init__(self) -> None:
        if len(self.fid) != len(self.iid):
            raise ValueError(
                f"SampleTable fid has {len(self.fid)} rows, iid has {len(self.iid)}"
            )

    def __len__(self) -> int:
        return len(self.iid)

    def basis_digest(self, rows: np.ndarray) -> str:
        """Identify the ordered analysis rows, including repeated sample IDs."""
        digest = hashlib.sha256()
        for i in rows:
            record = (int(i), str(self.fid[i]), str(self.iid[i]))
            digest.update(json.dumps(record, separators=(",", ":")).encode("ascii"))
        return digest.hexdigest()


class GenotypeBlock:
    """A run of requested variants over all dataset rows, read once.

    Call ``stats`` and ``info`` any number of times, then ``dosages`` at
    most once.
    ``dosages`` may hand over the block's own buffer, so the block is spent
    afterwards and every further call raises.

    Attributes:
        columns: Global variant indices in this block, strictly increasing.
        start: Position of the first column in the requested column list
            (``blocks(columns=...)``), or in the dataset when unfiltered.
        end: Exclusive end, in the same coordinate as ``start``.
    """

    __slots__ = ("_encoding", "_probabilities", "_values", "columns", "end", "start")

    def __init__(
        self,
        columns: np.ndarray,
        start: int,
        end: int,
        values: np.ndarray,
        encoding: GenotypeEncoding,
        *,
        probabilities: ProbabilityBlock | None = None,
    ) -> None:
        self.columns = columns
        self.start = start
        self.end = end
        self._values: np.ndarray | None = values
        self._encoding = encoding
        self._probabilities = probabilities

    def _live_values(self) -> np.ndarray:
        if self._values is None:
            raise RuntimeError(
                "GenotypeBlock is spent: dosages() already handed over its values"
            )
        return self._values

    def stats(self, rows: np.ndarray | None = None, *, hwe: bool = False) -> SnpStats:
        """Per-variant statistics over ``rows`` (all rows when None).

        Args:
            rows: Sample row positions to include, or None for every row.
            hwe: Also count HWE genotype classes.

        Returns:
            Statistics with ``global_indices`` equal to ``columns`` and
            ``info`` from ``info(rows)``. ``n_unexpected`` counts values
            outside {0, 1, 2, NaN} when the encoding validates hard calls,
            else 0.

        Raises:
            ValueError: If ``hwe`` is requested for an encoding without HWE
                classes.
            RuntimeError: If the block is spent.
        """
        values = self._live_values()
        return _collect_stats(
            [(values if rows is None else values[rows, :], 0, values.shape[1])],
            n_snps=values.shape[1],
            n_samples=values.shape[0] if rows is None else len(rows),
            columns=self.columns,
            encoding=self._encoding,
            hwe=hwe,
            info=self.info(rows) if self._encoding.supports_info else None,
        )

    def info(self, rows: np.ndarray | None = None) -> np.ndarray:
        """Per-variant imputation INFO over ``rows`` (all rows when None).

        Hard calls give exactly 1.0. Probabilities give GCTA's ``--info``
        over the non-missing samples of ``rows``: from the decoder's sums
        when ``rows`` are the ``info_rows`` the block was read with, else
        recomputed from the quantised values (see ``info_from_quantised``).

        Raises:
            RuntimeError: If the block is spent.
        """
        values = self._live_values()
        probabilities = self._probabilities
        if probabilities is None:
            return np.ones(values.shape[1], dtype=np.float64)
        return _probability_info(probabilities, rows)

    def dosages(
        self, rows: np.ndarray | None = None, columns: np.ndarray | None = None
    ) -> np.ndarray:
        """Return float64 counted-allele dosages and spend the block.

        NaN marks missing. The caller owns the result and may mutate it in
        place. With neither ``rows`` nor ``columns`` the block's own buffer is
        returned without a copy, in the reader's memory order.

        Args:
            rows: Sample row positions to keep, or None for every row.
            columns: Positions within this block to keep, or None for all.

        Raises:
            RuntimeError: If the block is already spent.
        """
        values = self._live_values()
        self._values = None
        self._probabilities = None
        if rows is columns is None:
            return values
        if rows is None:
            return values[:, columns]
        if columns is None:
            return values[rows, :]
        return values[np.ix_(rows, columns)]


def _probability_info(
    probabilities: ProbabilityBlock, rows: np.ndarray | None
) -> np.ndarray:
    """INFO over ``rows``, from the decoder's sums when they cover ``rows``."""
    covered = probabilities.info_rows
    if rows is covered or (
        rows is not None and covered is not None and np.array_equal(rows, covered)
    ):
        sums = probabilities.info_sums
        return info_from_sums(
            sums[:, 0], sums[:, 1], sums[:, 2], sums[:, 3], probabilities.bit_depth
        )
    return info_from_quantised(
        probabilities.q11,
        probabilities.q12,
        probabilities.missing,
        probabilities.bit_depth,
        rows,
    )


def _collect_stats(
    chunks: Iterable[tuple[np.ndarray, int, int]],
    *,
    n_snps: int,
    n_samples: int,
    columns: np.ndarray,
    encoding: GenotypeEncoding,
    hwe: bool,
    info: np.ndarray | None,
) -> SnpStats:
    if hwe and not encoding.supports_hwe:
        raise ValueError(f"HWE counts are undefined for {encoding.value} genotypes")
    return collect_snp_stats_from_chunks(
        chunks,
        n_snps=n_snps,
        n_samples=n_samples,
        global_indices=columns,
        include_hwe=hwe,
        validate_genotypes=encoding.validates_hard_calls,
        info=info,
    )


class _GenotypeReader(Protocol):
    """Format strategy. Knows bytes; owns no policy.

    Readers never filter rows, compute statistics or show progress. They read
    the requested global columns in order, in blocks of at most
    ``block_size``, over every dataset row.
    """

    def read(
        self,
        columns: np.ndarray,
        block_size: int,
        *,
        stats_only: bool,
        info_rows: np.ndarray | None = None,
    ) -> Iterator[np.ndarray | ProbabilityBlock]:
        """Yield ``(n_samples, k)`` blocks for consecutive runs of ``columns``.

        A block read with ``stats_only=False`` is float64 and owned by the
        caller. ``stats_only=True`` lets a reader return a cheaper dtype or a
        view, since only statistics are computed from it. A PROBABILITIES
        reader yields ``ProbabilityBlock``s, whose float64 ``dosages`` are
        the values and whose INFO sums cover ``info_rows`` (every row when
        None); other readers ignore ``info_rows``.
        """
        ...

    def fingerprint(self) -> dict[str, str]:
        """Return format-specific cache-key components."""
        ...


def dosage_order() -> Literal["K", "C"]:
    """Keep the source layout only for the tested native rotation backends.

    OpenBLAS can round G.T @ U differently for a transpose view and a
    transpose flag, even with identical inputs. Preserve row-major dosages
    there and on the NumPy fallback. Choose the order before widening so
    the compatibility path also needs only one float64 block.
    """
    if jlinalg.blas_has_dgemm and jlinalg.blas_backend in (
        "Accelerate-ILP64",
        "MKL-ILP64",
    ):
        return "K"
    return "C"


class _MatrixReader:
    """Read in-memory hard calls into blocks that imputation can safely mutate.

    Copy a consecutive slice directly to float64. For sparse columns,
    advanced indexing already makes a private copy, which may need widening.
    """

    def __init__(self, genotypes: np.ndarray) -> None:
        self._genotypes = genotypes

    def read(
        self,
        columns: np.ndarray,
        block_size: int,
        *,
        stats_only: bool,
        info_rows: np.ndarray | None = None,
    ) -> Iterator[np.ndarray]:
        order = dosage_order()
        for start in range(0, len(columns), block_size):
            selected = columns[start : start + block_size]
            if stats_only:
                yield self._genotypes[:, selected]
                continue

            first, last = int(selected[0]), int(selected[-1])
            if last - first + 1 == len(selected):
                yield np.array(
                    self._genotypes[:, first : last + 1],
                    dtype=np.float64,
                    copy=True,
                    order=order,
                )
            else:
                yield np.asarray(
                    self._genotypes[:, selected], dtype=np.float64, order=order
                )

    def fingerprint(self) -> dict[str, str]:
        raise ValueError("an in-memory genotype matrix has no file fingerprint")


@final
class GenotypeDataset:
    """Samples x variants, streamable by column, whatever the file format.

    Immutable after construction. Opening reads metadata only. Each
    ``blocks`` or ``stats`` call opens its own read, so two iterations never
    share cursor state.
    """

    def __init__(
        self,
        reader: _GenotypeReader,
        encoding: GenotypeEncoding,
        samples: SampleTable,
        variants: SnpMeta,
    ) -> None:
        self._reader = reader
        self._encoding = encoding
        self._samples = samples
        self._variants = variants

    @staticmethod
    def open_plink(prefix: Path) -> GenotypeDataset:
        """Open ``prefix.bed``/``.bim``/``.fam``, reading metadata only.

        Args:
            prefix: Path prefix for PLINK files (without extension).

        Returns:
            A HARD_CALLS dataset whose counted allele ``a1`` is ``.bim`` allele 1.

        Raises:
            FileNotFoundError: If any of the .bed, .bim, or .fam files are missing.
            ValueError: If the .bed size does not match the .fam and .bim counts.
        """
        validate_plink_dimensions(prefix)
        fam_data = read_fam_table(Path(f"{prefix}.fam"), ids_only=True)
        bim_data = read_bim_table(Path(f"{prefix}.bim"))
        samples = SampleTable(fid=fam_data[:, 0], iid=fam_data[:, 1])
        variants = SnpMeta(
            chr=bim_data[:, 0],
            rs=bim_data[:, 1],
            pos=parse_bim_positions(bim_data[:, 3]),
            a1=bim_data[:, 4],
            a0=bim_data[:, 5],
        )
        bed_path = Path(f"{prefix}.bed")
        try:
            bed_cm = open_bed(bed_path, iid_count=len(samples), sid_count=len(variants))
        except TypeError:
            bed_cm = open_bed(bed_path)
        with bed_cm:
            pass
        return GenotypeDataset(
            PlinkReader(prefix, n_samples=len(samples), n_variants=len(variants)),
            GenotypeEncoding.HARD_CALLS,
            samples,
            variants,
        )

    @staticmethod
    def open_bgen(
        bgen: Path, sample: Path, bgi: Path, *, decode_threads: int | None = None
    ) -> GenotypeDataset:
        """Open a BGEN v1.2 file, reading metadata only.

        Variants come from the bgenix ``.bgi`` in file order, samples from the
        ``.sample`` (ID_1 is the FID, ID_2 the IID). Only layout 2, biallelic,
        unphased diploid data with a bit depth of 1 to 16 decodes.

        Args:
            bgen: The ``.bgen`` file.
            sample: Its ``.sample`` file.
            bgi: Its bgenix ``.bgi`` index.
            decode_threads: OpenMP threads for decoding, or None for every
                physical core.

        Returns:
            A PROBABILITIES dataset whose counted allele ``a1`` is the first
            BGEN allele: dosage = 2*P(11) + P(12).

        Raises:
            FileNotFoundError: If any of the three files is missing.
            BgenFormatError: On a layout other than 2, a multi-allelic
                variant, or header, ``.bgi`` and ``.sample`` counts or sample
                IDs that disagree.
            BgenDependencyError: If the file is zstd-compressed and no zstd
                module imports (install ``jamma[zstd]`` below Python 3.14),
                or the ``_lmm_accel`` C extension is unavailable.
        """
        threads = decode_threads or get_physical_core_count()
        reader, fid, iid, variants = open_bgen_reader(
            bgen, sample, bgi, n_threads=threads
        )
        return GenotypeDataset(
            reader,
            GenotypeEncoding.PROBABILITIES,
            SampleTable(fid=fid, iid=iid),
            variants,
        )

    @staticmethod
    def from_matrix(genotypes: np.ndarray, variants: SnpMeta) -> GenotypeDataset:
        """Wrap an in-memory ``(n_samples, n_variants)`` HARD_CALLS matrix.

        The matrix is not copied; blocks read from it are. Samples get
        positional IDs ``"0"``, ``"1"``, ... for both FID and IID.

        Raises:
            ValueError: If the matrix is not 2-D or its column count differs
                from ``len(variants)``.
        """
        if genotypes.ndim != 2:
            raise ValueError(f"genotypes must be 2-D, got ndim={genotypes.ndim}")
        if genotypes.shape[1] != len(variants):
            raise ValueError(
                f"genotype columns must match variants: "
                f"{genotypes.shape[1]} != {len(variants)}"
            )
        ids = np.arange(genotypes.shape[0]).astype(str)
        return GenotypeDataset(
            _MatrixReader(genotypes),
            GenotypeEncoding.HARD_CALLS,
            SampleTable(fid=ids, iid=ids),
            variants,
        )

    def materialize(self) -> GenotypeDataset:
        """Read every variant into memory once, as a float32 HARD_CALLS dataset.

        float32 holds 0, 1, 2 and NaN exactly and halves the float64
        footprint. Samples, variants and encoding carry over unchanged; the
        result has no file fingerprint.

        Raises:
            ValueError: If the encoding is not HARD_CALLS, whose dosages
                float32 would round.
        """
        if not self._encoding.supports_materialize:
            raise ValueError(
                f"only hard-call datasets can be materialized, "
                f"got {self._encoding.value}"
            )
        cols = np.arange(self.n_variants, dtype=np.intp)
        blocks = list(self._reader.read(cols, max(self.n_variants, 1), stats_only=True))
        genotypes = (
            np.asarray(blocks[0], dtype=np.float32)
            if blocks
            else np.empty((self.n_samples, 0), dtype=np.float32)
        )
        return GenotypeDataset(
            _MatrixReader(genotypes), self._encoding, self._samples, self._variants
        )

    @property
    def samples(self) -> SampleTable:
        return self._samples

    @property
    def variants(self) -> SnpMeta:
        """chr/rs/pos/a1/a0 in dataset column order; a1 is the counted allele."""
        return self._variants

    @property
    def encoding(self) -> GenotypeEncoding:
        return self._encoding

    @property
    def guarantees_hard_calls(self) -> bool:
        """Whether decoding guarantees exact 0, 1, 2 or missing values.

        Two-bit BED has this property. Caller-supplied hard-call matrices
        can still contain unexpected values and need validation.
        """
        return isinstance(self._reader, PlinkReader)

    @property
    def n_samples(self) -> int:
        return len(self._samples)

    @property
    def n_variants(self) -> int:
        return len(self._variants)

    @cached_property
    def partitions(self) -> Mapping[str, np.ndarray]:
        """Chromosome to ascending global column indices, first-appearance order."""
        chromosomes = self._variants.chr
        _, first = np.unique(chromosomes, return_index=True)
        parts = {}
        for i in np.sort(first):
            indices = np.flatnonzero(chromosomes == chromosomes[i])
            indices.flags.writeable = False
            parts[str(chromosomes[i])] = indices
        return MappingProxyType(parts)

    def largest_partition_size(self, columns: np.ndarray | None) -> int:
        """Bound filtering by the largest chromosome processed by association."""
        if columns is None:
            return max(map(len, self.partitions.values()), default=0)
        positions = self._resolve_columns(columns, max(self.n_variants, 1))
        requested = set(self.variants.chr[positions])
        return max((len(self.partitions[c]) for c in requested), default=0)

    def fingerprint(self) -> dict[str, str]:
        """Cache-key components that change when the genotype content can.

        PLINK returns ``bed_fingerprint`` (name:size:mtime_ns) and
        ``bim_sha256``, the eigen cache's existing components. BGEN returns
        ``bgen_fingerprint`` (name:size:mtime_ns), ``sample_sha256`` and
        ``variants_sha256``, a hash of the parsed variant table and block
        offsets rather than of the ``.bgi`` bytes.

        Raises:
            ValueError: For an in-memory dataset, which has no file identity.
        """
        return self._reader.fingerprint().copy()

    def _resolve_columns(
        self, columns: np.ndarray | None, block_size: int
    ) -> np.ndarray:
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if columns is None:
            return np.arange(self.n_variants, dtype=np.intp)
        cols = validate_snp_indices(columns, self.n_variants, "columns")
        assert cols is not None
        return cols

    def _blocks(
        self,
        cols: np.ndarray,
        block_size: int,
        *,
        stats_only: bool,
        info_rows: np.ndarray | None = None,
    ) -> Iterator[GenotypeBlock]:
        """Transfer each read to its consume-once block, without retaining arrays."""
        n_cols = len(cols)
        raw = self._reader.read(
            cols, block_size, stats_only=stats_only, info_rows=info_rows
        )
        start = 0
        for block in raw:
            if start >= n_cols:
                raise ValueError("reader yielded too many blocks")
            end = min(start + block_size, n_cols)
            expected_shape = (self.n_samples, end - start)
            if isinstance(block, ProbabilityBlock):
                if block.dosages.shape != expected_shape:
                    raise ValueError(
                        f"reader yielded block with shape {block.dosages.shape}, "
                        f"expected {expected_shape}"
                    )
                result = GenotypeBlock(
                    cols[start:end],
                    start,
                    end,
                    block.dosages,
                    self.encoding,
                    probabilities=block,
                )
            else:
                if block.shape != expected_shape:
                    raise ValueError(
                        f"reader yielded block with shape {block.shape}, "
                        f"expected {expected_shape}"
                    )
                result = GenotypeBlock(
                    cols[start:end], start, end, block, self.encoding
                )
            del block
            yield result
            start = end
        if start != n_cols:
            raise ValueError("reader yielded too few blocks")

    def replay_blocks(
        self, column_blocks: Iterable[np.ndarray], block_size: int
    ) -> Iterator[GenotypeBlock]:
        """Replay sparse BED groups in one pass, preserving update boundaries."""
        if not isinstance(self._reader, PlinkReader):
            raise ValueError("only BED supports column block replay")

        def validated() -> Iterator[np.ndarray]:
            previous = -1
            for raw in column_blocks:
                cols = self._resolve_columns(raw, block_size)
                if not len(cols):
                    continue
                if len(cols) > block_size or cols[0] <= previous:
                    raise ValueError(
                        "replay requires ascending blocks within block_size"
                    )
                previous = int(cols[-1])
                yield cols

        start = 0
        for cols, values in self._reader.read_blocks(validated(), block_size):
            end = start + len(cols)
            yield GenotypeBlock(cols, start, end, values, self.encoding)
            del values
            start = end

    def blocks(
        self,
        block_size: int,
        *,
        columns: np.ndarray | None = None,
        progress: str | None = None,
        eta_seconds: float | None = None,
        info_rows: np.ndarray | None = None,
    ) -> Iterator[GenotypeBlock]:
        """Stream requested variants in ascending blocks over all rows.

        Args:
            block_size: Max variants per block, in the requested column space.
            columns: Strictly increasing global indices, or None for every
                variant.
            progress: Progress-bar label, or None for no bar.
            eta_seconds: Progress-bar ETA before the first block.
            info_rows: The rows ``block.info`` will be asked for, or None for
                every row. A PROBABILITIES reader sums INFO over them while
                decoding; ``info`` over other rows rereads the quantised
                values.

        Raises:
            ValueError: If ``block_size`` < 1 or ``columns`` is not strictly
                increasing and in bounds.
        """
        cols = self._resolve_columns(columns, block_size)
        blocks = self._blocks(cols, block_size, stats_only=False, info_rows=info_rows)
        if progress is not None:
            blocks = progress_iterator(
                blocks,
                total=(len(cols) + block_size - 1) // block_size,
                desc=progress,
                initial_eta_seconds=eta_seconds,
            )
        yield from blocks

    def stats(
        self,
        rows: np.ndarray | None,
        *,
        columns: np.ndarray | None = None,
        hwe: bool = False,
        block_size: int = DEFAULT_BLOCK,
        progress: str | None = None,
    ) -> SnpStats:
        """Per-variant statistics over ``rows`` in one pass.

        Args:
            rows: Analysed sample row positions, or None for every row.
            columns: Strictly increasing global indices, or None for every
                variant.
            hwe: Also count HWE genotype classes.
            block_size: Variants per read.
            progress: Progress-bar label, or None for no bar.

        Returns:
            Statistics in requested column order, with INFO as
            ``GenotypeBlock.info`` gives it; ``n_unexpected`` is summed over
            blocks for the caller to report.

        Raises:
            ValueError: As ``blocks``, or if ``hwe`` is requested for an
                encoding without HWE classes.
        """
        cols = self._resolve_columns(columns, block_size)
        blocks = self._blocks(cols, block_size, stats_only=True, info_rows=rows)
        if progress is not None:
            blocks = progress_iterator(
                blocks, total=(len(cols) + block_size - 1) // block_size, desc=progress
            )
        info = np.ones(len(cols)) if self.encoding.supports_info else None

        def chunks() -> Iterator[tuple[np.ndarray, int, int]]:
            for block in blocks:
                if info is not None:
                    info[block.start : block.end] = block.info(rows)
                yield block.dosages(rows), block.start, block.end

        return _collect_stats(
            chunks(),
            n_snps=len(cols),
            n_samples=self.n_samples if rows is None else len(rows),
            columns=cols,
            encoding=self.encoding,
            hwe=hwe,
            info=info,
        )
