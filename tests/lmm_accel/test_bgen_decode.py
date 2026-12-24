"""``decode_bgen_probabilities_c`` against the NumPy BGEN oracle.

Drives the C entry point directly with probability-data buffers packed here,
so the fingerprint suite covers the decoder with deterministic inputs: the
outputs start zeroed and the recorder digests them after the call.
"""

from __future__ import annotations

import struct
import subprocess
import sys
import textwrap
import zlib
from pathlib import Path

import numpy as np
import pytest

from tests.reference.bgen import decode_probabilities
from tests.support import requires_c

pytestmark = [pytest.mark.tier0, requires_c]

N = 37  # 2 * 37 values of an odd bit depth end mid-byte


def _pack(q11, q12, ploidy, bits: int, *, n_alleles: int = 2) -> bytes:
    """Encode one layout-2 probability block, values little-endian by bit."""
    values = np.column_stack([q11, q12]).ravel().astype(np.uint64)
    bitarr = ((values[:, None] >> np.arange(bits, dtype=np.uint64)) & 1).astype(
        np.uint8
    )
    data = np.packbits(bitarr.ravel(), bitorder="little").tobytes()
    head = struct.pack("<IHBB", len(q11), n_alleles, 2, 2)
    return head + bytes(ploidy) + bytes([0, bits]) + data


def _variant(rng: np.random.Generator, bits: int) -> bytes:
    mask = (1 << bits) - 1
    q11 = rng.integers(0, mask + 1, N)
    q12 = rng.integers(0, mask + 1 - q11)
    ploidy = np.where(rng.random(N) < 0.1, 0x82, 0x02).astype(np.uint8)
    q11[ploidy == 0x82] = 0
    q12[ploidy == 0x82] = 0
    return _pack(q11, q12, ploidy, bits)


def _outputs(
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.zeros((N, k), dtype=np.float64, order="F"),
        np.zeros((N, k), dtype=np.uint16, order="F"),
        np.zeros((N, k), dtype=np.uint16, order="F"),
        np.zeros((N, k), dtype=np.bool_, order="F"),
        np.zeros(k, dtype=np.uint8),
    )


def _assert_decode_matches_oracle(zlib_input: bool, n_threads: int) -> None:
    from jamma.lmm import accel

    rng = np.random.default_rng(7)
    raw = [_variant(rng, bits) for bits in range(1, 17)]
    buffers = [zlib.compress(r) for r in raw] if zlib_input else raw
    lengths = np.array([len(r) for r in raw], dtype=np.int64) if zlib_input else None
    dosages, q11, q12, missing, bit_depth = _outputs(len(raw))

    failure = accel.require().decode_bgen_probabilities_c(
        buffers, lengths, N, dosages, q11, q12, missing, bit_depth, n_threads
    )

    assert failure is None
    for j, block in enumerate(raw):
        e_dosage, e_q11, e_q12, e_missing, e_bits = decode_probabilities(block, N)
        np.testing.assert_array_equal(
            dosages[:, j].view(np.uint64), e_dosage.view(np.uint64)
        )
        np.testing.assert_array_equal(q11[:, j], e_q11, strict=True)
        np.testing.assert_array_equal(q12[:, j], e_q12, strict=True)
        np.testing.assert_array_equal(missing[:, j], e_missing, strict=True)
        assert bit_depth[j] == e_bits


@pytest.mark.parametrize("zlib_input", [False, True])
@pytest.mark.parametrize("n_threads", [1, 3])
def test_decode_matches_oracle_at_every_bit_depth(zlib_input: bool, n_threads: int):
    _assert_decode_matches_oracle(zlib_input, n_threads)


_DECODE = """
from tests.lmm_accel.test_bgen_decode import _assert_decode_matches_oracle
_assert_decode_matches_oracle(False, 4)
"""
_MATMUL = """
import numpy as np
a = np.ones((3000, 3000))
a @ a.T
"""
_DISPATCH_APPLY = """
import ctypes
libc = ctypes.CDLL(None)
work_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t)
work = work_type(lambda _context, _i: None)
libc.dispatch_apply_f.argtypes = [
    ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, work_type
]
libc.dispatch_apply_f(64, None, None, work)
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS threads differ")
@pytest.mark.parametrize(
    ("parent_work", "parent_loads_jamma"),
    [(_DECODE, True), (_MATMUL, False), (_DISPATCH_APPLY, False)],
    ids=["decode", "matmul", "dispatch_apply"],
)
def test_threaded_decode_runs_in_a_forked_child(parent_work, parent_loads_jamma):
    """Grand Central Dispatch crashes in a child whose parent already used it.

    The parent need not have loaded JAMMA: one Accelerate matmul is enough.
    """
    script = f"""
import os, sys, warnings
warnings.filterwarnings("ignore", message=".*fork.*")
{parent_work}
assert ("jamma" in sys.modules) is {parent_loads_jamma}
pid = os.fork()
if pid == 0:
    status = 1
    try:
{textwrap.indent(_DECODE, " " * 8)}
        status = 0
    finally:
        os._exit(status)
print(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
"""
    run = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert run.stdout == "0\n", run.stderr


@pytest.mark.parametrize("zlib_input", [False, True])
@pytest.mark.parametrize("n_threads", [1, 4])
@pytest.mark.parametrize("masked", [False, True])
def test_decode_info_sums_match_numpy(zlib_input: bool, n_threads: int, masked: bool):
    """E, E2, F, N over the non-missing kept rows, exact at every bit depth."""
    from jamma.lmm import accel

    rng = np.random.default_rng(13)
    raw = [_variant(rng, bits) for bits in range(1, 17)]
    buffers = [zlib.compress(r) for r in raw] if zlib_input else raw
    lengths = np.array([len(r) for r in raw], dtype=np.int64) if zlib_input else None
    keep = rng.random(N) < 0.6 if masked else None
    sums = np.zeros((len(raw), 4), dtype=np.int64)

    failure = accel.require().decode_bgen_probabilities_c(
        buffers,
        lengths,
        N,
        *_outputs(len(raw)),
        n_threads,
        info_rows=keep,
        info_sums=sums,
    )

    assert failure is None
    for j, block in enumerate(raw):
        _, q11, q12, missing, _ = decode_probabilities(block, N)
        w = ~missing if keep is None else ~missing & keep
        e = 2 * q11.astype(np.int64) + q12
        expected = [e @ w, (e * e) @ w, (e + 2 * q11.astype(np.int64)) @ w, w.sum()]
        np.testing.assert_array_equal(sums[j], expected, err_msg=f"variant {j}")


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (lambda b: b[:9], "shorter than its 10 + N byte header"),
        (lambda b: struct.pack("<I", N + 1) + b[4:], "sample count differs"),
        (lambda b: b[:4] + struct.pack("<H", 3) + b[6:], "not biallelic"),
        (lambda b: b[:8] + b"\x01" + b[9:], "ploidy is not 2"),
        (lambda b: b[: 8 + N] + b"\x01" + b[9 + N :], "phased data"),
        (lambda b: b[: 8 + N] + b"\x02" + b[9 + N :], "Phased flag"),
        (lambda b: b[: 9 + N] + b"\x00" + b[10 + N :], "outside 1..32"),
        (lambda b: b[: 9 + N] + b"\x11" + b[10 + N :], "above 16"),
        (lambda b: b + b"\x00", "length differs"),
    ],
)
def test_decode_reports_the_first_bad_variant(bad, reason: str):
    from jamma.lmm import accel

    rng = np.random.default_rng(11)
    raw = [_variant(rng, 8) for _ in range(4)]
    raw[2] = bad(raw[2])
    raw[3] = bad(raw[3])
    outputs = _outputs(len(raw))

    failure = accel.require().decode_bgen_probabilities_c(raw, None, N, *outputs, 2)

    assert failure is not None
    position, message = failure
    assert position == 2
    assert reason in message


def test_decode_rejects_probabilities_summing_above_one():
    from jamma.lmm import accel

    block = _pack(np.full(N, 200), np.full(N, 100), np.full(N, 2, np.uint8), 8)
    failure = accel.require().decode_bgen_probabilities_c(
        [block], None, N, *_outputs(1), 1
    )
    assert failure == (0, "stored P(11) + P(12) exceeds 1")


def test_decode_rejects_zlib_data_of_the_wrong_length():
    from jamma.lmm import accel

    raw = _variant(np.random.default_rng(1), 8)
    failure = accel.require().decode_bgen_probabilities_c(
        [zlib.compress(raw)],
        np.array([len(raw) + 1], dtype=np.int64),
        N,
        *_outputs(1),
        1,
    )
    assert failure == (0, "zlib data does not inflate to the declared length")


def test_decode_rejects_c_ordered_outputs():
    from jamma.lmm import accel

    dosages, q11, q12, missing, bit_depth = _outputs(2)
    with pytest.raises(ValueError, match="dosages must be a writeable Fortran"):
        accel.require().decode_bgen_probabilities_c(
            [b"", b""],
            None,
            N,
            np.ascontiguousarray(dosages),
            q11,
            q12,
            missing,
            bit_depth,
            1,
        )


@pytest.mark.parametrize(
    ("info_rows", "info_sums", "match"),
    [
        (np.ones(N - 1, dtype=bool), None, "info_rows must be None"),
        (np.ones(N, dtype=np.uint8), None, "info_rows must be None"),
        (None, np.zeros((2, 3), dtype=np.int64), "info_sums must be None"),
        (None, np.zeros((2, 4), dtype=np.int32), "info_sums must be None"),
        (None, np.zeros((4, 2), dtype=np.int64).T, "info_sums must be None"),
    ],
)
def test_decode_rejects_bad_info_arguments(info_rows, info_sums, match: str):
    from jamma.lmm import accel

    rng = np.random.default_rng(17)
    raw = [_variant(rng, 8) for _ in range(2)]
    with pytest.raises(ValueError, match=match):
        accel.require().decode_bgen_probabilities_c(
            raw, None, N, *_outputs(2), 1, info_rows=info_rows, info_sums=info_sums
        )


def test_decode_normalizes_non_unit_bool_bytes_in_info_rows():
    from jamma.lmm import accel

    rng = np.random.default_rng(23)
    raw = [_variant(rng, 8)]
    keep_ff = np.frombuffer(bytes([0xFF] * N), dtype=np.bool_)
    keep_01 = np.ones(N, dtype=np.bool_)
    sums_ff = np.zeros((1, 4), dtype=np.int64)
    sums_01 = np.zeros((1, 4), dtype=np.int64)
    accel.require().decode_bgen_probabilities_c(
        raw, None, N, *_outputs(1), 1, info_rows=keep_ff, info_sums=sums_ff
    )
    accel.require().decode_bgen_probabilities_c(
        raw, None, N, *_outputs(1), 1, info_rows=keep_01, info_sums=sums_01
    )
    np.testing.assert_array_equal(sums_ff, sums_01)


def test_decode_rejects_unaligned_output_array():
    from jamma.lmm import accel

    rng = np.random.default_rng(29)
    raw = [_variant(rng, 8)]
    buf = bytearray(N * 8 + 1)
    unaligned_dosages = np.ndarray(
        (N, 1), dtype=np.float64, buffer=memoryview(buf)[1:], order="F"
    )
    _, q11, q12, missing, bit_depth = _outputs(1)
    with pytest.raises(ValueError, match="dosages"):
        accel.require().decode_bgen_probabilities_c(
            raw, None, N, unaligned_dosages, q11, q12, missing, bit_depth, 1
        )


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="Python buffer hooks require Python 3.12"
)
def test_decode_handles_list_mutating_buffer_provider_safely():
    from jamma.lmm import accel

    rng = np.random.default_rng(31)
    v = _variant(rng, 8)

    class MutatingBuffer:
        def __buffer__(self, flags: int) -> memoryview:
            bufs.clear()
            return memoryview(v)

    bufs = [MutatingBuffer(), v]
    res = accel.require().decode_bgen_probabilities_c(bufs, None, N, *_outputs(2), 1)
    assert res is None


INFLATE = "zlib data does not inflate to the declared length"
SIZE = "probability data length differs from 10 + N + ceil(2*N*B/8)"


def _assert_matches_oracle(outputs, sums, j: int, block: bytes) -> None:
    dosages, q11, q12, missing, bit_depth = outputs
    e_dosage, e_q11, e_q12, e_missing, e_bits = decode_probabilities(block, N)
    np.testing.assert_array_equal(
        dosages[:, j].view(np.uint64), e_dosage.view(np.uint64)
    )
    np.testing.assert_array_equal(q11[:, j], e_q11, strict=True)
    np.testing.assert_array_equal(q12[:, j], e_q12, strict=True)
    np.testing.assert_array_equal(missing[:, j], e_missing, strict=True)
    assert bit_depth[j] == e_bits
    e = 2 * e_q11.astype(np.int64) + e_q12
    w = ~e_missing
    expected = [e @ w, (e * e) @ w, (e + 2 * e_q11.astype(np.int64)) @ w, w.sum()]
    np.testing.assert_array_equal(sums[j], expected, err_msg=f"variant {j}")


@pytest.mark.parametrize("zlib_input", [False, True])
@pytest.mark.parametrize("n_threads", [1, 4])
def test_decode_fills_ok_columns_beside_failing_variants(
    zlib_input: bool, n_threads: int
):
    """A failing variant reports, and every other column is still decoded."""
    from jamma.lmm import accel

    rng = np.random.default_rng(37)
    raw = [_variant(rng, bits) for bits in (8, 3, 16, 5, 12, 1)]
    if zlib_input:
        buffers = [zlib.compress(r) for r in raw]
        lengths = np.array([len(r) for r in raw], dtype=np.int64)
        lengths[1] += 1
        lengths[4] = 10 + 9 * N + 1
        first = (1, INFLATE)
    else:
        buffers = list(raw)
        buffers[1] = raw[1][:9]
        buffers[4] = raw[4] + b"\x00"
        lengths = None
        first = (1, "probability data is shorter than its 10 + N byte header")
    outputs = _outputs(len(raw))
    sums = np.zeros((len(raw), 4), dtype=np.int64)

    failure = accel.require().decode_bgen_probabilities_c(
        buffers, lengths, N, *outputs, n_threads, info_sums=sums
    )

    assert failure == first
    for j in (0, 2, 3, 5):
        _assert_matches_oracle(outputs, sums, j, raw[j])


@pytest.mark.parametrize(
    ("declared", "message"),
    [
        (10 + 9 * N, INFLATE),
        (10 + 9 * N + 1, SIZE),
        (2**32 - 1, SIZE),
    ],
)
def test_decode_rejects_inflated_lengths_past_ten_plus_nine_n_as_size(
    declared: int, message: str
):
    """No valid block is longer than 10 + 9N, so longer is SIZE, never inflated."""
    from jamma.lmm import accel

    raw = _variant(np.random.default_rng(41), 16)
    failure = accel.require().decode_bgen_probabilities_c(
        [zlib.compress(raw)],
        np.array([declared], dtype=np.int64),
        N,
        *_outputs(1),
        1,
    )
    assert failure == (0, message)


@pytest.mark.parametrize("with_failures", [False, True])
def test_decode_large_zlib_batch_is_the_same_at_any_thread_count(
    with_failures: bool,
):
    """Per-thread scratch reused across blocks of every length decodes each
    block alone, and the report is the first failure in batch order."""
    from jamma.lmm import accel

    rng = np.random.default_rng(43)
    raw = [_variant(rng, bits) for bits in [16, 1, 9, 4, 13, 2] * 40]
    buffers = [zlib.compress(r) for r in raw]
    lengths = np.array([len(r) for r in raw], dtype=np.int64)
    expected = None
    if with_failures:
        lengths[150] = 10 + 9 * N + 1
        lengths[100] -= 1
        expected = (100, INFLATE)
    runs = {}
    for n_threads in (1, 8):
        outputs = _outputs(len(raw))
        sums = np.zeros((len(raw), 4), dtype=np.int64)
        failure = accel.require().decode_bgen_probabilities_c(
            buffers, lengths, N, *outputs, n_threads, info_sums=sums
        )
        assert failure == expected
        runs[n_threads] = (outputs, sums)

    outputs, sums = runs[8]
    for j, block in enumerate(raw):
        if not with_failures or j not in (100, 150):
            _assert_matches_oracle(outputs, sums, j, block)
    for a, b in zip((*runs[1][0], runs[1][1]), (*outputs, sums), strict=True):
        assert a.tobytes() == b.tobytes()


def test_decode_of_an_empty_batch_succeeds():
    from jamma.lmm import accel

    assert (
        accel.require().decode_bgen_probabilities_c([], None, N, *_outputs(0), 1)
        is None
    )
