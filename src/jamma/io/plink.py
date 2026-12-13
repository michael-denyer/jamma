"""PLINK binary format I/O using bed-reader.

``PlinkReader`` is the ``.bed`` strategy behind
``GenotypeDataset.open_plink``; the rest checks PLINK files and reads ``.fam``
phenotypes.
"""

import hashlib
from collections.abc import Iterable, Iterator
from contextlib import suppress
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from bed_reader import open_bed
from loguru import logger

from jamma.io.phenotype import phenotype_values


def _count_lines_fast(path: Path, chunk_size: int = 1024 * 1024) -> int:
    """Count logical lines in a file using binary byte counting.

    Reads the file in binary mode and counts newline bytes in chunks.
    2-3x faster than text-mode iteration for large files because it
    avoids line decoding overhead. Handles files without a trailing
    newline by checking the last byte.

    Args:
        path: Path to the file to count lines in.
        chunk_size: Read buffer size in bytes (default 1 MB).

    Returns:
        Number of logical lines in the file.
    """
    count = 0
    last_byte = b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            count += chunk.count(b"\n")
            last_byte = chunk[-1:]
    if last_byte and last_byte != b"\n":
        count += 1
    return count


def validate_plink_dimensions(bfile: Path) -> None:
    """Validate that PLINK .bed file size matches .fam and .bim counts.

    Computes the expected .bed file size from .fam sample count and .bim
    SNP count, then compares with the actual file size. This provides a
    more informative error message than bed-reader's built-in check when
    files are corrupted or truncated.

    After the three-byte header, each major record contains four genotypes
    per byte and pads its last byte when needed.

    Args:
        bfile: Path prefix for PLINK files (without .bed/.bim/.fam extension).

    Raises:
        FileNotFoundError: If any of the .bed, .bim, or .fam files are missing.
        ValueError: If .bed file size does not match expected size from
            .fam and .bim dimensions.
    """
    bed_path = Path(f"{bfile}.bed")
    bim_path = Path(f"{bfile}.bim")
    fam_path = Path(f"{bfile}.fam")

    for path, ext in ((bed_path, ".bed"), (bim_path, ".bim"), (fam_path, ".fam")):
        if not path.exists():
            raise FileNotFoundError(f"PLINK {ext} file not found: {path}")

    logger.info(f"Validating PLINK dimensions: {fam_path}")
    n_fam = _count_lines_fast(fam_path)
    if n_fam < 1:
        raise ValueError(f"PLINK .fam file has no samples: {fam_path}")
    n_bim = _count_lines_fast(bim_path)

    with open(bed_path, "rb") as fh:
        header = fh.read(3)
    if len(header) != 3 or header[:2] != b"\x6c\x1b":
        raise ValueError(
            f"PLINK .bed file {bed_path} has an incomplete header or invalid magic "
            f"bytes: {header!r}"
        )
    if header[2] == 1:
        n_records, record_width = n_bim, n_fam
    elif header[2] == 0:
        n_records, record_width = n_fam, n_bim
    else:
        raise ValueError(f"PLINK .bed file {bed_path} has invalid layout {header[2]}")
    expected_size = 3 + n_records * ((record_width + 3) // 4)
    actual_size = bed_path.stat().st_size

    if actual_size != expected_size:
        raise ValueError(
            f"PLINK dimension mismatch: .fam has {n_fam} samples, "
            f".bim has {n_bim} SNPs, but .bed file size ({actual_size} bytes) "
            f"doesn't match expected ({expected_size} bytes)"
        )


def read_fam_table(fam_path: Path, *, ids_only: bool = False) -> np.ndarray:
    """Read the FAM table, optionally keeping only FID and IID in memory."""

    def rows() -> Iterator[str]:
        width = 0
        with Path(fam_path).open() as fh:
            for row_number, line in enumerate(fh, 1):
                fields = line.split()
                if not fields:
                    raise ValueError(
                        f"PLINK .fam file contains a blank line: {fam_path}"
                    )
                if row_number == 1:
                    width = len(fields)
                    if width < 6:
                        raise ValueError(
                            f"PLINK .fam file must have at least 6 columns, "
                            f"got {width}: {fam_path}"
                        )
                elif len(fields) != width:
                    raise ValueError(
                        f"PLINK .fam row {row_number} has {len(fields)} columns, "
                        f"expected {width}: {fam_path}"
                    )
                yield " ".join(fields[:2]) if ids_only else line
        if width == 0:
            raise ValueError(f"PLINK .fam file is empty: {fam_path}")

    return np.loadtxt(rows(), dtype=str, ndmin=2, comments=None)


def read_bim_table(bim_path: Path) -> np.ndarray:
    """Read a PLINK ``.bim`` file without stripping ``#`` or blank lines."""
    bim_path = Path(bim_path)
    n_lines = _count_lines_fast(bim_path)
    if n_lines == 0:
        return np.empty((0, 6), dtype=str)
    bim_data = np.loadtxt(bim_path, dtype=str, ndmin=2, comments=None)
    if bim_data.shape[0] != n_lines:
        raise ValueError(f"PLINK .bim file contains blank line(s): {bim_path}")
    if bim_data.shape[1] != 6:
        raise ValueError(
            f"PLINK .bim file must have 6 columns, got {bim_data.shape[1]}: {bim_path}"
        )
    return bim_data


def parse_bim_positions(tokens: np.ndarray) -> np.ndarray:
    """Read integer coordinates, allowing exact decimal or scientific notation."""
    with suppress(ValueError, OverflowError):
        return tokens.astype(np.int64)

    positions = np.empty(len(tokens), dtype=np.int64)
    for i, token in enumerate(tokens):
        try:
            value = Decimal(token)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid BIM base-pair position: {token!r}") from exc
        if not (
            value.is_finite()
            and -(2**63) <= value < 2**63
            and value == value.to_integral_value()
        ):
            raise ValueError(f"BIM base-pair position must be an int64: {token!r}")
        positions[i] = int(value)
    return positions


def validate_genotype_values(chunk: np.ndarray) -> int:
    """Check that all non-NaN genotype values are in {0.0, 1.0, 2.0}.

    Called per-chunk during pass-1 streaming. The caller accumulates
    the total count and logs a single summary warning at the end.

    Args:
        chunk: Genotype matrix chunk (n_samples, n_snps_chunk).

    Returns:
        Count of unexpected values (not in {0, 1, 2, NaN}).
    """
    not_nan = ~np.isnan(chunk)
    valid_geno = (chunk == 0.0) | (chunk == 1.0) | (chunk == 2.0)
    return int(np.count_nonzero(not_nan & ~valid_geno))


class PlinkReader:
    """bed-reader behind ``GenotypeDataset``'s reader strategy."""

    def __init__(
        self,
        bfile: Path,
        *,
        n_samples: int | None = None,
        n_variants: int | None = None,
    ) -> None:
        self._bed = Path(f"{bfile}.bed")
        self._bim = Path(f"{bfile}.bim")
        self._n_samples = n_samples
        self._n_variants = n_variants

    def _open_bed(self):
        if self._n_samples is not None and self._n_variants is not None:
            try:
                return open_bed(
                    self._bed,
                    iid_count=self._n_samples,
                    sid_count=self._n_variants,
                )
            except TypeError:
                return open_bed(self._bed)
        return open_bed(self._bed)

    def read(
        self,
        columns: np.ndarray,
        block_size: int,
        *,
        stats_only: bool,
        info_rows: np.ndarray | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield blocks of ``columns`` from one ``open_bed``, float32 for stats.

        ``info_rows`` is ignored: hard calls carry no INFO.

        A block of consecutive columns is read as a slice, any other block by
        index; both give the same values. Logs one ``Reading N SNPs`` line
        per pass, the user's record of how often the file was read.
        """
        blocks = (
            columns[i : i + block_size] for i in range(0, len(columns), block_size)
        )
        for _, data in self.read_blocks(
            blocks, block_size, stats_only=stats_only, count=len(columns)
        ):
            yield data
            del data

    def read_blocks(
        self,
        blocks: Iterable[np.ndarray],
        block_size: int,
        *,
        stats_only: bool = False,
        count: int | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Read validated column groups with one BED handle, preserving boundaries."""
        dtype = np.float32 if stats_only else np.float64
        with self._open_bed() as bed:
            if count is None:
                description = "filtered SNPs in original chunks"
            else:
                label = "SNPs" if count == bed.sid_count else "filtered SNPs"
                n_blocks = (count + block_size - 1) // block_size
                description = f"{count} {label} in {n_blocks} chunks"
            logger.info(
                f"Reading {description} of {block_size} ({bed.iid_count} samples)"
            )
            for block in blocks:
                first, last = int(block[0]), int(block[-1])
                index = (
                    np.s_[:, first : last + 1]
                    if last - first + 1 == len(block)
                    else (np.s_[:], block)
                )
                yield block, bed.read(index=index, dtype=dtype)

    def fingerprint(self) -> dict[str, str]:
        """Return the LOCO eigen cache's ``bed_fingerprint`` and ``bim_sha256``."""
        st = self._bed.stat()
        with open(self._bim, "rb") as fh:
            bim_sha256 = hashlib.file_digest(fh, "sha256").hexdigest()
        return {
            "bed_fingerprint": f"{self._bed.name}:{st.st_size}:{st.st_mtime_ns}",
            "bim_sha256": bim_sha256,
        }


def parse_fam_phenotype_column(fam_data: np.ndarray, column: int) -> np.ndarray:
    """Return phenotype ``column`` (1-based) of a ``.fam`` read as strings.

    ``-9`` and ``NA`` become NaN. Columns 1 to 5 of the file are FID, IID,
    father, mother and sex, so phenotype column 1 is file column 6.

    Raises:
        ValueError: If ``column < 1`` or the file has fewer phenotype columns
            than ``column``.
    """
    if column < 1:
        raise ValueError(f"phenotype column must be >= 1, got {column}")
    col_index = 4 + column
    n_cols = fam_data.shape[1]
    if col_index >= n_cols:
        n_pheno_cols = n_cols - 5
        raise ValueError(
            f"phenotype column {column} exceeds available columns "
            f"in .fam file ({n_pheno_cols} phenotype column"
            f"{'s' if n_pheno_cols != 1 else ''} available)"
        )
    return phenotype_values(fam_data[:, col_index])


def read_fam_phenotypes(fam_path: Path, column: int = 1) -> np.ndarray:
    """Read one phenotype column of a PLINK ``.fam`` file, NaN for missing."""
    fam_data = read_fam_table(fam_path)
    return parse_fam_phenotype_column(fam_data, column)
