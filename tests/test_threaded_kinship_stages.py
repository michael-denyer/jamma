"""Threaded kinship stages must return the bits one thread returns."""

import signal
import threading
import time
import weakref

import numpy as np
import pytest

from jamma.core.thread_pool import map_blocks, split_evenly
from jamma.core.threading import get_blas_thread_count
from jamma.jlinalg import mirror_lower
from jamma.kinship.accumulation import new_accumulator
from jamma.kinship.loco import _yield_loco_matrices
from jamma.lmm.eigen import center_kinship

pytestmark = pytest.mark.tier0

THREADED_SIZES = [2047, 2049, 3073]


@pytest.fixture(params=["1", "8"], autouse=True)
def thread_count(request, monkeypatch) -> int:
    monkeypatch.setenv("JAMMA_BLAS_THREADS", request.param)
    return get_blas_thread_count()


def _square(n: int, seed: int = 11) -> np.ndarray:
    """Return values of mixed sign and size, so a reordered sum shows."""
    rng = np.random.default_rng([seed, n])
    return rng.standard_normal((n, n)) ** 3


class TestSplitEvenly:
    @pytest.mark.parametrize("size", [2, 3, 7, 512])
    @pytest.mark.parametrize("n", [0, 1, 2, 5, 9, 33, 513, 1025])
    def test_covers_the_range_without_a_short_slice(self, n: int, size: int) -> None:
        blocks = split_evenly(n, size)

        covered = [i for block in blocks for i in range(block.start, block.stop)]
        assert covered == list(range(n))
        assert all(block.stop - block.start >= min(n, size) for block in blocks)


class TestMapBlocks:
    def test_returns_results_in_block_order(self) -> None:
        blocks = split_evenly(100, 7)

        assert map_blocks(lambda block: block.start, blocks) == [
            block.start for block in blocks
        ]

    def test_uses_no_more_threads_than_the_blas_setting(self, thread_count) -> None:
        workers: set[int] = set()
        together = threading.Barrier(thread_count)

        def work(block: slice) -> None:
            workers.add(threading.get_ident())
            together.wait(timeout=10)

        map_blocks(work, split_evenly(4 * thread_count, 1))

        assert len(workers) == thread_count

    def test_raises_what_a_block_raises(self) -> None:
        def work(block: slice) -> None:
            if block.start == 40:
                raise ValueError("block 40")

        with pytest.raises(ValueError, match="block 40"):
            map_blocks(work, split_evenly(100, 10))

    def test_interrupts_wait_for_the_running_blocks(self, thread_count) -> None:
        running: set[int] = set()
        started = threading.Barrier(thread_count)
        caller = threading.get_ident()

        def work(block: slice) -> None:
            running.add(block.start)
            try:
                started.wait(timeout=10)
                for _ in range(3):
                    if block.start == 0:
                        signal.pthread_kill(caller, signal.SIGINT)
                    time.sleep(0.05)
            finally:
                running.discard(block.start)

        with pytest.raises(KeyboardInterrupt):
            map_blocks(work, split_evenly(thread_count, 1))

        assert not running


@pytest.mark.parametrize("n", [1, 5, *THREADED_SIZES])
def test_accumulator_is_all_zeros(n: int) -> None:
    K = new_accumulator(n)

    assert K.shape == (n, n)
    assert not K.any()


@pytest.mark.parametrize("n", THREADED_SIZES)
def test_mirror_never_reads_above_the_diagonal(n: int) -> None:
    K = _square(n)
    lower = np.tril(K)
    K[np.triu_indices(n, 1)] = np.nan

    mirror_lower(K)

    np.testing.assert_array_equal(K, lower + np.tril(lower, -1).T)


@pytest.mark.parametrize("layout", [np.ascontiguousarray, np.asfortranarray])
@pytest.mark.parametrize("n", [1, 2, 9, 1025, *THREADED_SIZES])
def test_centring_keeps_every_bit(n: int, layout) -> None:
    K = layout(_square(n))
    means = K.mean(axis=0)
    expected = K - means[np.newaxis, :] - means[:, np.newaxis] + means.mean()

    center_kinship(K)

    np.testing.assert_array_equal(K, expected)


def test_centring_keeps_single_precision() -> None:
    K = _square(2049).astype(np.float32)
    means = K.mean(axis=0)
    expected = K - means[np.newaxis, :] - means[:, np.newaxis] + means.mean()

    center_kinship(K)

    assert expected.dtype == np.float32
    np.testing.assert_array_equal(K, expected)


@pytest.mark.parametrize("n", THREADED_SIZES)
def test_loco_matrices_keep_every_bit(n: int) -> None:
    """Chromosome 2 has no kinship SNPs, so its matrix is a scaled S_full."""
    S_full, S_chr = _square(n, 1), _square(n, 2)
    expected = {"1": (S_full - S_chr) / 70, "2": S_full / 100}

    found = {
        name: K.copy()
        for name, K in _yield_loco_matrices(
            S_full, {"1": S_chr}, ["1", "2"], {"1": 30, "2": 0}, 100, np.empty((n, n))
        )
    }

    for name, K in expected.items():
        np.testing.assert_array_equal(found[name], K)


def test_a_spent_accumulator_is_freed_before_its_matrix_is_yielded() -> None:
    """The memory plan charges no S_chr beside the solve that follows."""
    n = 2561
    S_chr = {"1": _square(n, 2)}
    spent = weakref.ref(S_chr["1"])

    matrices = _yield_loco_matrices(
        _square(n, 1), S_chr, ["1"], {"1": 30}, 100, np.empty((n, n))
    )
    next(matrices)

    assert spent() is None
