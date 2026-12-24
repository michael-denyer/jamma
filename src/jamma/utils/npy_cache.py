"""Shared .npy sidecar cache validation and atomic publication for binary I/O.

``read_array_artifact`` is the one reader for the "binary .npy default, GEMMA
text legacy, .npy sidecar cache" contract that kinship and eigen files share.
"""

import os
import tokenize
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from loguru import logger

from jamma.utils.atomic_publish import AtomicOutput


def validate_path_token(value: str, label: str) -> str:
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


def require_path_within_root(
    path: Path, root: Path, *, what: str, root_name: str = "directory"
) -> None:
    """Verify ``path`` resolves inside ``root``, which errors call ``root_name``.

    Converts ``Path.resolve()`` failures — including ``RuntimeError`` from
    symlink loops on Python 3.11/3.12 and ``OSError`` (``ELOOP``) on newer
    Pythons — into ``ValueError`` so cache resolvers treat them as unusable.
    """
    try:
        resolved_root = Path(root).resolve()
        resolved_path = Path(path).resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(
            f"Cannot resolve {what} path {path} within {root}: {exc}"
        ) from exc
    if not resolved_path.is_relative_to(resolved_root):
        raise ValueError(
            f"{what[:1].upper()}{what[1:]} path escapes {root_name} "
            f"{resolved_root}: {path}"
        )


def sidecar_npy_path(txt_path: Path) -> Path:
    """Keep GEMMA output names and preserve the full name of custom sources."""
    txt_path = Path(txt_path)
    if txt_path.suffix == ".npy":
        return txt_path
    if txt_path.name.endswith(
        (".cXX.txt", ".sXX.txt", ".eigenD.txt", ".eigenU.txt")
    ) or (txt_path.suffix == ".txt" and ".loco.cXX.chr" in txt_path.stem):
        return txt_path.with_suffix(".npy")
    return txt_path.parent / "jamma-arrays" / f"{txt_path.name}.npy"


def _effective_mtime_ns(path: Path) -> int:
    """Return max(stat, lstat) mtime_ns so repointed symlinks invalidate caches."""
    return max(path.stat().st_mtime_ns, path.lstat().st_mtime_ns)


def _array_cache_paths(path: Path) -> tuple[Path, Path]:
    """Resolve the readable binary and cache destination from source provenance."""
    npy_path = sidecar_npy_path(path)
    if path.suffix == ".txt":
        legacy = path.with_suffix(".npy")
        other_source = path.with_suffix("")
    else:
        legacy = Path(f"{path}.npy")
        other_source = Path(f"{path}.txt")

    if path.is_file() and other_source.is_file():
        npy_path = path.parent / "jamma-arrays" / f"{path.name}.npy"
        if (
            npy_cache_valid(path, legacy) or npy_cache_valid(other_source, legacy)
        ) and legacy.stat().st_mtime_ns not in (
            _effective_mtime_ns(path),
            _effective_mtime_ns(other_source),
        ):
            raise ValueError(
                f"Ambiguous legacy binary {legacy} for {path} and {other_source}. "
                f"Pass the .npy path explicitly to use the binary."
            )
        return npy_path, npy_path

    if (
        not path.is_file()
        and other_source.is_file()
        and npy_path == legacy
        and npy_cache_valid(other_source, legacy)
        and legacy.stat().st_mtime_ns == _effective_mtime_ns(other_source)
    ):
        raise ValueError(
            f"Ambiguous legacy binary {legacy} for {path} and {other_source}. "
            f"Pass the .npy path explicitly to use the binary."
        )
    if npy_path.exists() or (
        path.is_file() and sidecar_npy_path(other_source) == legacy
    ):
        return npy_path, npy_path
    if legacy.exists():
        if not npy_cache_valid(path, legacy):
            return npy_path, npy_path
        if other_source.is_file():
            raise ValueError(
                f"Ambiguous legacy binary {legacy} for {path} and {other_source}. "
                f"Pass the .npy path explicitly to use the binary."
            )
        return legacy, npy_path
    replaced = path.with_suffix(".npy")
    if not path.exists() and replaced.is_file():
        return replaced, npy_path
    return npy_path, npy_path


def save_npy_atomic(array: np.ndarray, npy_path: Path) -> None:
    """Save ``array`` to ``npy_path``, publishing it atomically.

    np.save truncates its target on open, so an interrupted or failed save
    leaves a partial file. npy_cache_valid only rejects a zero-byte sidecar, so
    a truncated .npy is preferred over the text source on the next read. The
    write therefore goes to a sibling temp and is renamed onto the destination
    only once it is complete.

    This protects against an interrupted or failed write, not against power
    loss; see jamma.utils.atomic_publish for why nothing here fsyncs.

    Raises:
        OSError: If the write or the rename fails. The destination is left
            untouched and the temp is removed.
    """
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    with AtomicOutput(npy_path, suffix=".npy") as tmp_path:
        np.save(tmp_path, array)


def npy_cache_valid(txt_path: Path, npy_path: Path) -> bool:
    """Check if .npy cache exists and is at least as new as the text file.

    ``write_npy_cache`` stamps a sidecar with the mtime of the text it was
    built from, so a sidecar of an older text is older than the current one.
    A binary .npy written after the text is newer, and wins. If the text file
    doesn't exist, any non-empty .npy cache is considered valid (binary-only
    write scenario).

    Args:
        txt_path: Path to the text file (may not exist).
        npy_path: Path to the .npy cache file.

    Returns:
        True if the .npy cache is usable.
    """
    if not npy_path.exists():
        return False
    try:
        npy_stat = npy_path.stat()
        if npy_stat.st_size == 0:
            return False
        if not txt_path.exists():
            return True
        return npy_stat.st_mtime_ns >= _effective_mtime_ns(txt_path)
    except OSError as e:
        logger.warning(
            f"Could not stat .npy cache {npy_path}, falling back to text: {e}"
        )
        return False


def write_npy_cache(array: np.ndarray, npy_path: Path, *, source_mtime_ns: int) -> None:
    """Write the .npy sidecar stamped with its text's mtime, swallowing OS errors.

    ``source_mtime_ns`` is the text's ``st_mtime_ns`` when ``array`` was read
    or written, so a sidecar of a text that has since been replaced is older
    than the text and ``npy_cache_valid`` rejects it. The stamp goes on the
    temp before the rename, so no reader sees an unstamped sidecar.

    The sidecar is a read accelerator, not the artifact, so a read-only
    filesystem or a full disk must not abort a caller whose real output
    already landed.
    """
    try:
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        with AtomicOutput(npy_path, suffix=".npy") as tmp_path:
            np.save(tmp_path, array)
            os.utime(tmp_path, ns=(source_mtime_ns, source_mtime_ns))
    except OSError as e:
        logger.warning(f"Could not write .npy cache {npy_path}: {e}")


def _load_npy(npy_path: Path, mmap_mode: Literal["r", "c"] | None) -> Any:
    """``np.load`` with every damaged header reported as ``ValueError``.

    NumPy retokenizes a header it cannot parse, in case Python 2 wrote it, and
    lets the tokenizer's own errors through. A header that does parse can still
    hold a key that is not a string or a negative length.
    """
    try:
        return np.load(npy_path, mmap_mode=mmap_mode, allow_pickle=False)
    except (tokenize.TokenError, SyntaxError, TypeError, OverflowError) as e:
        raise ValueError(f"Cannot parse the header of {npy_path}: {e}") from e


def load_npy_cache(
    npy_path: Path, *, mmap_mode: Literal["r", "c"] | None = None
) -> np.ndarray | None:
    """Load a .npy sidecar, returning None when it cannot be used.

    With ``mmap_mode="r"`` the result is a read-only memory map whose pages
    the OS loads on demand. A corrupt sidecar (NumPy raises ValueError for a
    truncated or malformed file) is replaced only after parsing succeeds. A
    binary-only write can leave the ``.npy`` as the sole copy.
    """
    try:
        loaded = _load_npy(npy_path, mmap_mode)
        if not isinstance(loaded, np.ndarray):
            close = getattr(loaded, "close", None)
            if callable(close):
                close()
            raise ValueError("Expected a .npy ndarray, got a non-array archive")
        return loaded
    except OSError as e:
        logger.warning(f"Could not read .npy cache {npy_path}, will re-parse text: {e}")
        return None
    except (EOFError, ValueError, zipfile.BadZipFile) as e:
        logger.warning(f"Corrupt .npy cache {npy_path}, will re-parse text: {e}")
        return None


def read_array_artifact(
    path: Path,
    *,
    what: str,
    parse_text: Callable[[Path], np.ndarray],
    check: Callable[[np.ndarray, Path], np.ndarray],
    mmap_mode: Literal["r", "c"] | None = None,
    allowed_root: Path | None = None,
    write_sidecar: bool = True,
) -> np.ndarray:
    """Read one array from .npy, its .npy sidecar, or GEMMA text.

    A .npy path loads directly. A text path loads its sidecar when the sidecar
    is at least as new as the text and not corrupt, else parses the text and
    writes the sidecar for next time unless ``write_sidecar`` is false or
    the text changed during parsing. ``check`` runs before the array is returned or
    cached, so a sidecar never holds an array the caller would reject; it may
    return a promoted view of its input.
    ``mmap_mode`` applies to direct binary and sidecar loads. When
    ``allowed_root`` is set, the input path, any selected ``.npy`` sidecar,
    and the cache write destination must all resolve within ``allowed_root``.

    Raises:
        ValueError: If the text cannot be parsed, is empty, ``check``
            rejects the array, or a confined path escapes ``allowed_root``.
    """
    path = Path(path)
    if allowed_root is not None:
        require_path_within_root(path, allowed_root, what=what)
    if path.suffix == ".npy":
        logger.info(f"Reading {what} from {path}")
        return check(_load_npy(path, mmap_mode), path)

    read_path, npy_path = _array_cache_paths(path)
    if allowed_root is not None:
        require_path_within_root(read_path, allowed_root, what=f"{what} cache")
        if npy_path != read_path:
            require_path_within_root(npy_path, allowed_root, what=f"{what} cache")
    if read_path != npy_path:
        logger.warning(f"Reading {what} from legacy binary {read_path} for {path}")
    if npy_cache_valid(path, read_path):
        data = load_npy_cache(read_path, mmap_mode=mmap_mode)
        if data is not None:
            logger.info(f"Reading {what} from cache {read_path}")
            return check(data, read_path)

    logger.info(f"Reading {what} from {path}")
    source_mtime_ns = _effective_mtime_ns(path)
    try:
        data = parse_text(path)
    except ValueError as e:
        raise ValueError(f"Cannot parse {what} file {path}: {e}") from e
    if data.size == 0:
        raise ValueError(f"{what.capitalize()} file is empty: {path}")
    data = check(data, path)
    if not write_sidecar:
        return data
    if _effective_mtime_ns(path) == source_mtime_ns:
        if allowed_root is not None:
            require_path_within_root(npy_path, allowed_root, what=f"{what} cache")
        write_npy_cache(data, npy_path, source_mtime_ns=source_mtime_ns)
    else:
        logger.warning(f"{path} changed while it was read; not caching it")
    return data
