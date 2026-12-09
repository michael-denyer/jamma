"""Security hardening tests for path validation, bounds, and pickle safety."""

from __future__ import annotations

import sqlite3
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from jamma.genotype.dataset import GenotypeDataset
from jamma.io.bgen import BgenFormatError, _require_zstd, _zstd_module
from jamma.kinship.io import write_loco_kinship_matrices
from jamma.lmm.eigen_cache import _member_complete, resolve_eigen_cache
from jamma.lmm.eigen_io import EigenGeneration
from jamma.utils.npy_cache import load_npy_cache, read_array_artifact
from tests.bgen_files import random_probabilities, write_bgen
from tests.support import requires_c

pytestmark = pytest.mark.tier0

_UNSAFE_PATH_TOKENS = [
    "",
    ".",
    "..",
    "../escape",
    "sub/dir",
    "sub\\dir",
    "/abs/path",
    "chr1\x00.txt",
    "chr..1",
]


@pytest.mark.parametrize("bad_chr", _UNSAFE_PATH_TOKENS)
def test_write_loco_kinship_rejects_path_traversal_chr_name(
    tmp_path: Path, bad_chr: str
) -> None:
    """LOCO kinship writer rejects path separators, traversal, and NUL in chr_name."""
    out_dir = tmp_path / "out"
    K = np.eye(3, dtype=np.float64)
    with pytest.raises(ValueError, match="Unsafe chromosome name"):
        write_loco_kinship_matrices([(bad_chr, K)], out_dir)
    assert list(out_dir.glob("*")) == []
    assert list(tmp_path.glob("*.npy")) == []
    assert list(tmp_path.glob("*.txt")) == []


def test_write_loco_kinship_rejects_escaping_prefix(tmp_path: Path) -> None:
    """LOCO kinship writer rejects a prefix whose resolved path escapes output_dir."""
    out_dir = tmp_path / "nested" / "out"
    K = np.eye(3, dtype=np.float64)
    with pytest.raises(ValueError, match="escapes output directory"):
        write_loco_kinship_matrices([("1", K)], out_dir, prefix="../../escape")
    assert list(tmp_path.glob("*escape*")) == []


def test_write_loco_kinship_allows_dotted_chromosome_names(tmp_path: Path) -> None:
    """Single dots remain valid in scaffold and contig chromosome names."""
    K = np.eye(3, dtype=np.float64)
    paths = write_loco_kinship_matrices([("NW_012345.1", K)], tmp_path)
    assert len(paths) == 1
    assert paths[0].parent.resolve() == tmp_path.resolve()


@pytest.mark.parametrize("bad_token", _UNSAFE_PATH_TOKENS)
def test_eigen_generation_rejects_unsafe_generation_token(
    tmp_path: Path, bad_token: str
) -> None:
    """EigenGeneration rejects traversal, separators, and NUL in generation IDs."""
    with pytest.raises(ValueError, match="Unsafe eigen generation"):
        EigenGeneration(tmp_path, "result", bad_token)

    manifest_path = tmp_path / "result.eigen_manifest.json"
    with pytest.raises(ValueError):
        EigenGeneration.committed(
            {"generation": bad_token}, tmp_path, "result", manifest_path
        )


@pytest.mark.parametrize("bad_partition", _UNSAFE_PATH_TOKENS)
def test_eigen_generation_rejects_unsafe_partition_token(
    tmp_path: Path, bad_partition: str
) -> None:
    """EigenGeneration rejects traversal, separators, and NUL in LOCO partitions."""
    gen = EigenGeneration(tmp_path, "result", "validgen01")
    with pytest.raises(ValueError, match="Unsafe eigen partition"):
        gen.member_paths(bad_partition, ".npy")

    evals = np.ones(3, dtype=np.float64)
    evecs = np.eye(3, dtype=np.float64)
    with pytest.raises(ValueError, match="Unsafe eigen partition"):
        gen.write_member(bad_partition, evals, evecs)

    manifest_path = tmp_path / "result.eigen_manifest.json"
    with pytest.raises(ValueError):
        gen.resolve(
            {bad_partition: {"eigenD": "x.npy", "eigenU": "y.npy"}}, manifest_path
        )


def test_eigen_generation_rejects_escaping_prefix_and_cache_manifest(
    tmp_path: Path,
) -> None:
    """Member paths escaping self.directory and unsafe cache manifests are rejected."""
    out_dir = tmp_path / "eigen"
    out_dir.mkdir()
    gen = EigenGeneration(out_dir, "../../escape", "validgen01")
    with pytest.raises(ValueError, match="escapes directory"):
        gen.member_paths(None, ".npy")

    unsafe_manifest: dict[str, object] = {
        "generation": "../escape",
        "artifacts": {"1": {"eigenD": "a.npy", "eigenU": "b.npy"}},
    }
    assert resolve_eigen_cache(unsafe_manifest, out_dir, "result", ["1"]) is None


def test_zstd_bounded_inflate_caps_decompression_bomb() -> None:
    """Bounded zstd helper halts at max_bytes instead of inflating a full bomb."""
    zstd_mod = _zstd_module()
    if zstd_mod is None:
        pytest.skip("zstd module unavailable on this interpreter")

    bomb = zstd_mod.compress(b"\x00" * (16 * 1024 * 1024))
    assert len(bomb) < 8192

    inflate = _require_zstd()
    truncated = inflate(bomb, 65)
    assert len(truncated) == 65

    part1 = zstd_mod.compress(b"hello ")
    part2 = zstd_mod.compress(b"world")
    assert inflate(part1 + part2, 12) == b"hello world"

    with pytest.raises(ValueError, match="truncated zstd frame"):
        inflate(part1[:-2], 64)


@requires_c
def test_bgen_reader_rejects_zstd_decompression_bomb(tmp_path: Path) -> None:
    """BgenReader rejects a zstd payload that expands beyond its declared length."""
    zstd_mod = _zstd_module()
    if zstd_mod is None:
        pytest.skip("zstd module unavailable on this interpreter")

    rng = np.random.default_rng(7)
    probs = random_probabilities(rng, 1, 8, missing_rate=0.0)
    files = write_bgen(tmp_path / "bomb.bgen", probs, bit_depth=8, compression="zstd")

    con = sqlite3.connect(files.bgi)
    try:
        offset, size = con.execute(
            "SELECT file_start_position, size_in_bytes FROM Variant"
        ).fetchone()
    finally:
        con.close()

    raw_bgen = bytearray(files.bgen.read_bytes())
    block = bytes(raw_bgen[offset : offset + size])
    p = 0
    for _ in range(3):
        (length,) = struct.unpack_from("<H", block, p)
        p += 2 + length
    p += 4
    (n_alleles,) = struct.unpack_from("<H", block, p)
    p += 2
    for _ in range(n_alleles):
        (length,) = struct.unpack_from("<I", block, p)
        p += 4 + length

    header_bytes = block[:p]
    declared_len = 10 + 3 * 8
    bomb_payload = zstd_mod.compress(b"\x00" * (8 * 1024 * 1024))
    new_block = (
        header_bytes
        + struct.pack("<II", 4 + len(bomb_payload), declared_len)
        + bomb_payload
    )
    new_bgen = bytes(raw_bgen[:offset]) + new_block
    files.bgen.write_bytes(new_bgen)

    con = sqlite3.connect(files.bgi, isolation_level=None)
    try:
        con.execute("UPDATE Variant SET size_in_bytes = ?", (len(new_block),))
    finally:
        con.close()

    dataset = GenotypeDataset.open_bgen(files.bgen, files.sample, files.bgi)
    with pytest.raises(
        BgenFormatError, match="zstd data does not inflate to the declared length"
    ):
        next(dataset.blocks(1)).dosages()


@requires_c
def test_decode_bgen_c_rejects_uncompressed_length_above_layout_cap() -> None:
    """C BGEN decoder rejects declared inflated lengths above 10 + 9*N before malloc."""
    from jamma.lmm import accel

    n = 16
    cap = 10 + 9 * n
    dosages = np.empty((n, 1), dtype=np.float64, order="F")
    q11 = np.empty((n, 1), dtype=np.uint16, order="F")
    q12 = np.empty((n, 1), dtype=np.uint16, order="F")
    missing = np.empty((n, 1), dtype=np.bool_, order="F")
    bit_depth = np.empty(1, dtype=np.uint8)
    compressed = [zlib.compress(b"\x00" * 32)]

    for bad_len in (cap + 1, 2**32 - 1):
        failure = accel.require().decode_bgen_probabilities_c(
            compressed,
            np.array([bad_len], dtype=np.int64),
            n,
            dosages,
            q11,
            q12,
            missing,
            bit_depth,
            1,
        )
        assert failure == (
            0,
            "probability data length differs from 10 + N + ceil(2*N*B/8)",
        )


@requires_c
def test_create_workspace_c_enforces_thread_cap_and_overflow_check() -> None:
    """create_workspace_c rejects excessive n_threads and size_t overflows."""
    from jamma.lmm import accel

    lib = accel.require()
    n_samples = 10
    eigenvalues = np.linspace(0.5, 2.0, n_samples)
    uab_inv = np.ones((3, n_samples), dtype=np.float64)
    utw = np.ones((n_samples, 1), dtype=np.float64)
    uty = np.ones(n_samples, dtype=np.float64)

    with pytest.raises(ValueError, match="n_threads must be <="):
        lib.create_workspace_c(
            eigenvalues,
            uab_inv,
            utw,
            uty,
            n_samples,
            1e-5,
            1e5,
            10,
            5,
            100_000,
            1,
            lmm_mode=1,
        )

    with pytest.raises(OverflowError, match="overflow size_t"):
        lib.workspace_sizes_c(2_000_000_000, 100, 1_000_000_000, 1, 2_000_000_000)

    with pytest.raises(OverflowError, match="overflow size_t"):
        lib.create_workspace_c(
            eigenvalues,
            uab_inv,
            utw,
            uty,
            2_000_000_000,
            1e-5,
            1e5,
            1_000_000_000,
            5,
            2_000_000_000,
            100,
            lmm_mode=1,
        )


def test_npy_and_eigen_caches_reject_pickled_object_arrays(tmp_path: Path) -> None:
    """Explicit allow_pickle=False blocks object-dtype .npy cache files."""
    evil = tmp_path / "evil.npy"
    np.save(evil, np.array([{"k": "v"}], dtype=object), allow_pickle=True)

    assert load_npy_cache(evil) is None
    assert _member_complete(evil) is False
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        read_array_artifact(
            evil,
            what="test array",
            parse_text=lambda p: np.zeros((1, 1)),
            check=lambda a, p: a,
        )
