"""Kinship accumulators: written before use, updated below the diagonal, mirrored once.

The page tests build 2,896-sample matrices, 64 MB each, and run on Linux only.
glibc serves a request above 32 MB from fresh pages, so a matrix from
``np.zeros`` arrives untouched there, and 64 MB leaves room for 2 MB huge
pages to align. Another allocator can hand back a freed block it zeroed, and
that block is resident whether or not its new owner wrote to it.
"""

from __future__ import annotations

import ctypes
import mmap
import re
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from jamma.core import memory
from jamma.genotype.dataset import GenotypeDataset
from jamma.genotype.variants import SnpMeta
from jamma.kinship import (
    compute_kinship_streaming,
    compute_loco_kinship_streaming,
    loco,
    stream,
)
from jamma.kinship.accumulation import (
    accumulate_kinship,
    new_accumulator,
    symmetrize_kinship,
)

pytestmark = pytest.mark.tier0

PAGE_TEST_SAMPLES = 2896
SNPS_PER_CHROMOSOME = 32

_LINUX_ONLY = pytest.mark.skipif(
    sys.platform != "linux", reason="needs glibc's fresh pages and /proc/self/smaps"
)
_MAPPING_LINE = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) ")

FirstUpdates = list[tuple[np.ndarray, float]]


def _dataset(n_samples: int, chromosomes: tuple[str, ...]) -> GenotypeDataset:
    rng = np.random.default_rng(len(chromosomes))
    n_snps = SNPS_PER_CHROMOSOME * len(chromosomes)
    genotypes = rng.integers(0, 3, size=(n_samples, n_snps)).astype(np.float64)
    return GenotypeDataset.from_matrix(
        genotypes,
        SnpMeta(
            chr=np.repeat(chromosomes, SNPS_PER_CHROMOSOME),
            rs=np.arange(n_snps).astype(str),
            pos=np.arange(n_snps, dtype=np.int64),
            a1=np.full(n_snps, "A"),
            a0=np.full(n_snps, "G"),
        ),
    )


def _resident_fraction(array: np.ndarray) -> float:
    """Fraction of the array's whole pages that ``mincore`` reports resident."""
    page = mmap.PAGESIZE
    start = -(-array.ctypes.data // page) * page
    stop = (array.ctypes.data + array.nbytes) // page * page
    flags = (ctypes.c_ubyte * ((stop - start) // page))()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_ubyte),
    ]
    if libc.mincore(start, stop - start, flags) != 0:
        raise OSError(ctypes.get_errno(), "mincore failed")
    return sum(flag & 1 for flag in flags) / len(flags)


def _huge_page_fraction(array: np.ndarray) -> float:
    """Fraction of the array's bytes that ``/proc/self/smaps`` shows on huge pages.

    NumPy asks for huge pages from the first page boundary inside an array to
    its end, which makes that range a mapping of its own. Only mappings that
    lie inside the array are counted, so a neighbour never adds to the total.
    """
    page = mmap.PAGESIZE
    start = array.ctypes.data // page * page
    stop = -(-(array.ctypes.data + array.nbytes) // page) * page
    huge_kb = 0
    inside = False
    for line in Path("/proc/self/smaps").read_text().splitlines():
        mapping = _MAPPING_LINE.match(line)
        if mapping:
            inside = start <= int(mapping[1], 16) and int(mapping[2], 16) <= stop
        elif inside and line.startswith("AnonHugePages:"):
            huge_kb += int(line.split()[1])
    return huge_kb * 1024 / array.nbytes


def _recording(
    real_accumulate: Callable[[np.ndarray, np.ndarray], None],
    first_updates: FirstUpdates,
) -> Callable[[np.ndarray, np.ndarray], None]:
    """Wrap ``accumulate_kinship`` to note each accumulator at its first update.

    Records the accumulator and how much of it is resident before the update
    runs. Holding the accumulator keeps its address from being reused.
    """

    def recording(K: np.ndarray, X: np.ndarray) -> None:
        if not any(K is seen for seen, _ in first_updates):
            first_updates.append((K, _resident_fraction(K)))
        real_accumulate(K, X)

    return recording


def test_new_accumulator_is_a_float64_zero_matrix():
    K = new_accumulator(5)

    assert K.dtype == np.float64
    assert K.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(K, np.zeros((5, 5)))


def test_updates_ignore_what_sits_above_the_diagonal():
    """Updates read and write the lower triangle only.

    A NaN above the diagonal therefore never reaches the matrix that
    ``symmetrize_kinship`` completes, which is why one mirror after the last
    update is enough.
    """
    rng = np.random.default_rng(7)
    n = 300
    chunks = [rng.standard_normal((n, width)) for width in (20, 33)]
    K = new_accumulator(n)
    K[np.triu_indices(n, 1)] = np.nan

    for X in chunks:
        accumulate_kinship(K, X)
    symmetrize_kinship(K)

    expected = chunks[0] @ chunks[0].T + chunks[1] @ chunks[1].T
    np.testing.assert_allclose(K, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(K, K.T)


def test_loco_budget_includes_the_deferred_mirror():
    """A later LOCO pass mirrors with all three matrices still live."""
    n_samples = 1023
    budget_gb = memory.budget_needed_gb((3 * n_samples**2 * 8 + 1_000_000) / 1e9)

    with pytest.raises(MemoryError, match="LOCO working set"):
        compute_loco_kinship_streaming(
            _dataset(n_samples, ("1", "2")),
            chunk_size=2,
            show_progress=False,
            mem_budget=budget_gb,
            _max_batch_chrs=1,
            consumer_gb=0.0,
        ).materialize()


@_LINUX_ONLY
def test_streaming_accumulator_is_written_before_its_first_update(monkeypatch):
    """DSYRK reads its output before writing it, so the write has to come first."""
    first_updates: FirstUpdates = []
    monkeypatch.setattr(
        stream,
        "accumulate_kinship",
        _recording(stream.accumulate_kinship, first_updates),
    )

    compute_kinship_streaming(
        _dataset(PAGE_TEST_SAMPLES, ("1",)),
        chunk_size=16,
        check_memory=False,
        show_progress=False,
    )

    resident = [fraction for _, fraction in first_updates]
    assert len(resident) == 1
    assert min(resident) > 0.99, resident


@_LINUX_ONLY
@pytest.mark.parametrize("max_batch_chrs", [None, 1])
def test_loco_accumulators_are_written_before_their_first_update(
    monkeypatch, max_batch_chrs
):
    """The whole-genome sum and each chromosome's sum, in every pass."""
    first_updates: FirstUpdates = []
    monkeypatch.setattr(
        loco,
        "accumulate_kinship",
        _recording(loco.accumulate_kinship, first_updates),
    )

    for _ in compute_loco_kinship_streaming(
        _dataset(PAGE_TEST_SAMPLES, ("1", "2")),
        chunk_size=16,
        check_memory=False,
        show_progress=False,
        _max_batch_chrs=max_batch_chrs,
        consumer_gb=0.0,
    ):
        pass

    resident = [fraction for _, fraction in first_updates]
    assert len(resident) == 3
    assert min(resident) > 0.99, resident


@_LINUX_ONLY
def test_streaming_kinship_sits_on_huge_pages_where_the_host_gives_them():
    """Linux gives 4 KB pages to memory read before its first write.

    A matrix written first gets 2 MB pages. The control array shows what this
    host gives a written-first array of the same size, so the test runs only
    where that is most of it.
    """
    control = np.empty((PAGE_TEST_SAMPLES, PAGE_TEST_SAMPLES))
    control.fill(1.0)
    available = _huge_page_fraction(control)
    del control
    if available < 0.5:
        pytest.skip(f"host puts {available:.0%} of a written array on huge pages")

    K = compute_kinship_streaming(
        _dataset(PAGE_TEST_SAMPLES, ("1",)),
        chunk_size=16,
        check_memory=False,
        show_progress=False,
    )

    assert _huge_page_fraction(K) > 0.5 * available
