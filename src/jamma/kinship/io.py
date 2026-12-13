"""Kinship matrix I/O in GEMMA format and binary .npy format.

Binary .npy is the default write format for performance at scale.
GEMMA text format (.cXX.txt) is available via legacy_text=True for
interoperability with external tools.

Read behaviour: .npy paths load directly. .txt paths check for a .npy sibling
(preferred if at least as new as the text file and not corrupt). Falls back to
text parsing and writes the sibling for the next read.
"""

import shutil
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from loguru import logger

from jamma.io.matrix_writer import _estimate_text_size, write_matrix_parallel
from jamma.utils.atomic_publish import OutputBatch
from jamma.utils.npy_cache import read_array_artifact, save_npy_atomic, sidecar_npy_path

_SYMMETRY_RTOL = 1e-10


def _validate_kinship(K: np.ndarray, n_samples: int | None, source: str) -> None:
    """Validate kinship matrix shape and symmetry.

    Args:
        K: Loaded kinship matrix.
        n_samples: Expected number of samples (optional).
        source: Description of where K was loaded from (for error messages).

    Raises:
        ValueError: If matrix is not square, not symmetric, or dimension mismatch.
    """
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"Kinship matrix must be square, got shape {K.shape}")
    if n_samples is not None and K.shape[0] != n_samples:
        raise ValueError(
            f"Kinship matrix dimension {K.shape[0]} does not match "
            f"expected n_samples={n_samples}"
        )
    # Compare both triangles with the same asymmetric relative tolerance as
    # the full-array check. Limit temporary arrays to a few rows at a time.
    for start in range(0, K.shape[0], 16):
        rows = slice(start, start + 16)
        row_block = K[rows]
        if not np.all(np.isfinite(row_block)):
            raise ValueError(f"Kinship matrix contains non-finite values: {source}")
        if not np.allclose(row_block, K.T[rows], rtol=_SYMMETRY_RTOL):
            raise ValueError("Kinship matrix is not symmetric")


def read_kinship_matrix(path: Path, n_samples: int | None = None) -> np.ndarray:
    """Read kinship matrix from binary .npy or GEMMA .cXX.txt format.

    Auto-detects format based on path suffix and sibling files:
    - .npy suffix: loads directly via np.load.
    - .txt suffix: checks for .npy sibling at least as new; uses it if valid,
      otherwise falls back to text parsing and writes the sibling.

    Binary inputs are mapped copy-on-write. The solver receives writable,
    C-contiguous float64 storage and can consume it without changing the file.

    Args:
        path: Path to kinship matrix file (.cXX.npy or .cXX.txt).
        n_samples: Expected number of samples (optional validation).

    Returns:
        Kinship matrix as numpy array (n x n).

    Raises:
        ValueError: If matrix is not square, not symmetric, or dimension mismatch.
    """

    def parse_text(txt_path: Path) -> np.ndarray:
        if n_samples is not None and n_samples > 50_000:
            logger.warning(
                f"Reading {n_samples}x{n_samples} kinship matrix from text file. "
                f"This may be slow (~{n_samples**2 * 24 / 1e9:.0f}GB parse memory). "
                "Consider binary kinship format for large cohorts."
            )
        return np.loadtxt(txt_path, dtype=np.float64, ndmin=2)

    def check(K: np.ndarray, source: Path) -> np.ndarray:
        _validate_kinship(K, n_samples, str(source))
        return np.asarray(K, dtype=np.float64, order="C")

    return read_array_artifact(
        path, what="kinship matrix", parse_text=parse_text, check=check, mmap_mode="c"
    )


def write_kinship_matrix(
    K: np.ndarray, path: Path, *, legacy_text: bool = False
) -> Path:
    """Write kinship matrix in binary .npy format (default) or GEMMA .cXX.txt.

    Binary format is the default for performance. At 50k+ samples, .npy I/O
    takes seconds vs minutes for text. Use legacy_text=True for GEMMA
    interoperability.

    GEMMA text format specifications (from legacy/src/param.cpp:1886-1911):
    - outfile.precision(10): 10 significant digits using general format
    - Tab separator between values
    - Newline after each row
    - No header row
    - No sample IDs in matrix file

    Args:
        K: Kinship matrix (n x n), should be symmetric.
        path: Output file path. When legacy_text=False (default), writes to
            a .npy path. GEMMA output names replace .txt with .npy. Custom
            names retain the full filename under a sibling jamma-arrays
            directory. With legacy_text=True, writes to the supplied path.
        legacy_text: If True, write GEMMA-compatible text format. Default False
            writes binary .npy.

    Returns:
        Path to the file actually written (.npy or .txt).

    Raises:
        ValueError: If K is not C-contiguous when writing binary (avoids
            memory doubling from copy at 100k samples).

    Example:
        >>> write_kinship_matrix(K, Path("output/result.cXX.txt"))  # writes .npy
        >>> write_kinship_matrix(K, Path("output/result.cXX.txt"), legacy_text=True)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if legacy_text:
        write_matrix_parallel(K, path, fmt="%.10g", delimiter="\t")
        return path
    else:
        if not K.flags["C_CONTIGUOUS"]:
            raise ValueError(
                "Kinship matrix must be C-contiguous before binary save to avoid "
                "memory doubling at large sizes. Use np.ascontiguousarray(K) first."
            )
        npy_path = sidecar_npy_path(path)
        save_npy_atomic(K, npy_path)
        return npy_path


def _validate_path_token(value: str, label: str) -> str:
    """Reject path separators, parent traversal, and NUL bytes in filename tokens."""
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or ".." in value
    ):
        raise ValueError(f"Unsafe {label}: {value!r}")
    return value


def loco_kinship_path(
    output_dir: Path,
    prefix: str,
    chr_name: str,
    *,
    legacy_text: bool = False,
) -> Path:
    """Build and validate the destination path for one chromosome's LOCO kinship.

    Binary naming: ``{prefix}.loco.cXX.chr{chr_name}.npy``
    Text naming: ``{prefix}.loco.cXX.chr{chr_name}.txt``

    Shared by standalone LOCO kinship writes and LOCO association with
    ``save_kinship=True`` so untrusted chromosome names or escaping prefixes
    cannot write outside ``output_dir``.

    Raises:
        ValueError: If ``chr_name`` contains unsafe path tokens, ``prefix``
            contains a NUL byte, or the resolved path escapes ``output_dir``.
    """
    _validate_path_token(chr_name, "chromosome name")
    if "\x00" in prefix:
        raise ValueError(f"Unsafe prefix: {prefix!r}")
    output_dir = Path(output_dir)
    suffix = ".txt" if legacy_text else ".npy"
    candidate = output_dir / f"{prefix}.loco.cXX.chr{chr_name}{suffix}"
    try:
        resolved_output_dir = output_dir.resolve()
        resolved_candidate = candidate.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(
            f"Cannot resolve LOCO kinship path {candidate}: {exc}"
        ) from exc
    if not resolved_candidate.is_relative_to(resolved_output_dir):
        raise ValueError(
            f"LOCO kinship path escapes output directory {resolved_output_dir}: "
            f"{candidate}"
        )
    return candidate


def output_filesystem_path(directory: Path) -> Path:
    """Find the filesystem to query even when the output directory is new."""
    directory = Path(directory)
    for path in (directory, *directory.parents):
        try:
            path.stat()
        except FileNotFoundError:
            continue
        return path
    raise FileNotFoundError(f"Could not find an existing directory for {directory}")


def loco_kinship_bytes(n_samples: int, n_chromosomes: int, *, legacy_text: bool) -> int:
    """Estimate space for all staged matrices while earlier files stay in place.

    Each 2-D float64 array includes the 128-byte header written by np.save.
    """
    per_matrix = (
        _estimate_text_size(n_samples, n_samples)
        if legacy_text
        else 128 + n_samples * n_samples * 8
    )
    return n_chromosomes * per_matrix


def warn_if_loco_family_exceeds_disk(
    output_dir: Path, *, n_samples: int, n_chromosomes: int, legacy_text: bool
) -> None:
    """Warn before computing when the disk cannot hold every staged LOCO matrix."""
    needed = loco_kinship_bytes(n_samples, n_chromosomes, legacy_text=legacy_text)
    try:
        free = shutil.disk_usage(output_filesystem_path(output_dir)).free
    except OSError as error:
        logger.warning(f"Could not check disk space for {output_dir}: {error}")
        return
    if free < needed:
        logger.warning(
            f"Low disk space for LOCO kinship in {output_dir}: "
            f"{free / 1e9:.1f} GB free, about {needed / 1e9:.1f} GB needed to "
            f"stage {n_chromosomes} matrices. Earlier files stay until the "
            "family is published. The run may fail with ENOSPC."
        )


def write_loco_kinship_matrices(
    loco_kinships: Iterable[tuple[str, np.ndarray]],
    output_dir: Path,
    prefix: str = "result",
    *,
    legacy_text: bool = False,
) -> list[Path]:
    """Write per-chromosome LOCO kinship matrices to disk.

    For each (chr_name, K) pair yielded by the iterator, writes the matrix
    to the output directory. By default writes binary .npy; use legacy_text=True
    for GEMMA text format.

    Binary naming: ``{prefix}.loco.cXX.chr{chr_name}.npy``
    Text naming: ``{prefix}.loco.cXX.chr{chr_name}.txt``

    This is a convenience wrapper for the ``gk -loco`` standalone command.

    Args:
        loco_kinships: Iterable of (chromosome_name, kinship_matrix) pairs,
            consumed once. Typically produced by
            ``compute_loco_kinship_streaming()``.
        output_dir: Directory for output files (created if needed).
        prefix: Filename prefix (default "result").
        legacy_text: If True, write GEMMA text format. Default False writes
            binary .npy.

    Returns:
        List of Paths to the written kinship files.

    Example:
        >>> from jamma.kinship import compute_loco_kinship_streaming
        >>> loco_iter = compute_loco_kinship_streaming(
        ...     GenotypeDataset.open_plink(Path("data/study")), consumer_gb=0.0
        ... )
        >>> paths = write_loco_kinship_matrices(loco_iter, Path("output"))
        >>> len(paths)  # One file per chromosome
        19
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    with OutputBatch() as outputs:
        for chr_name, K in loco_kinships:
            target = loco_kinship_path(
                output_dir, prefix, chr_name, legacy_text=legacy_text
            )
            if not legacy_text:
                K = np.ascontiguousarray(K)
            write_kinship_matrix(K, outputs.stage(target), legacy_text=legacy_text)
            written.append(target)
    return written
