"""Security hardening tests for path validation, bounds, and pickle safety."""

from __future__ import annotations

import sqlite3
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from jamma.genotype.dataset import GenotypeDataset
from jamma.io.bgen import (
    _ZSTD_INPUT_CHUNK,
    BgenFormatError,
    _require_zstd,
    _zstd_module,
)
from jamma.kinship.io import loco_kinship_path, write_loco_kinship_matrices
from jamma.lmm.eigen_cache import _member_complete, resolve_eigen_cache
from jamma.lmm.eigen_io import (
    EigenGeneration,
    read_eigen_files,
    write_eigen_files,
)
from jamma.lmm.loco_config import LocoConfig
from jamma.lmm.loco_eigen import _save_loco_kinship
from jamma.utils.atomic_publish import OutputBatch
from jamma.utils.npy_cache import (
    load_npy_cache,
    read_array_artifact,
    require_path_within_root,
)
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


@pytest.mark.parametrize("bad_chr", _UNSAFE_PATH_TOKENS)
@pytest.mark.parametrize("legacy_text", [False, True])
def test_loco_config_kinship_path_rejects_unsafe_chr_name(
    tmp_path: Path, bad_chr: str, legacy_text: bool
) -> None:
    """LocoConfig.kinship_path uses the same validated builder as standalone writes."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    loco = LocoConfig(kinship_output_dir=out_dir, legacy_text=legacy_text)
    with pytest.raises(ValueError, match="Unsafe chromosome name"):
        loco.kinship_path(bad_chr)


def test_loco_config_kinship_path_rejects_escaping_prefix_and_symlink(
    tmp_path: Path,
) -> None:
    """LocoConfig.kinship_path and _save_loco_kinship reject escaping targets."""
    out_dir = tmp_path / "nested" / "out"
    out_dir.mkdir(parents=True)
    outside = tmp_path / "outside.npy"

    escaping_prefix = LocoConfig(
        kinship_output_dir=out_dir, prefix="../../escape", legacy_text=False
    )
    with pytest.raises(ValueError, match="escapes output directory"):
        escaping_prefix.kinship_path("1")

    symlink_target = out_dir / "result.loco.cXX.chr1.npy"
    symlink_target.symlink_to(outside)
    loco = LocoConfig(kinship_output_dir=out_dir, legacy_text=False)
    with pytest.raises(ValueError, match="escapes output directory"):
        _save_loco_kinship(
            np.eye(3, dtype=np.float64),
            "1",
            loco=loco,
            show_progress=False,
            outputs=OutputBatch(),
        )
    assert not outside.exists()

    assert (
        loco_kinship_path(out_dir, "result", "NW_012345.1")
        == out_dir / "result.loco.cXX.chrNW_012345.1.npy"
    )


@pytest.mark.parametrize("error", [OSError, RuntimeError])
def test_loco_kinship_path_rejects_unresolvable_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    """A target that ``Path.resolve`` fails on is rejected as a ValueError."""
    real_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "result.loco.cXX.chr1.npy":
            raise error(f"Cannot follow {self}")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(ValueError, match=r"Cannot resolve LOCO kinship path .* within"):
        loco_kinship_path(tmp_path, "result", "1")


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


def test_legacy_eigen_sidecar_symlink_escape_rejected(tmp_path: Path) -> None:
    """Managed legacy .txt eigen reads reject .npy sidecar symlinks outside root."""
    gen_dir = tmp_path / "eigen"
    gen_dir.mkdir()
    outside = tmp_path / "outside.npy"
    np.save(outside, np.array([999.0, 999.0], dtype=np.float64))

    d_path, u_path = write_eigen_files(
        np.array([1.0, 2.0], dtype=np.float64),
        np.eye(2, dtype=np.float64),
        gen_dir,
        prefix="study",
        legacy_text=True,
    )
    d_sidecar = d_path.with_suffix(".npy")
    d_sidecar.unlink()
    d_sidecar.symlink_to(outside)

    with pytest.raises(ValueError, match="escapes directory"):
        read_eigen_files(
            gen_dir / "study.eigenD.txt",
            gen_dir / "study.eigenU.txt",
        )
    with pytest.raises(ValueError, match="escapes directory"):
        read_eigen_files(d_path, u_path)

    loco_gen = EigenGeneration(gen_dir, "loco", "gen01")
    loco_d, loco_u = loco_gen.write_member(
        "1",
        np.array([1.0, 2.0], dtype=np.float64),
        np.eye(2, dtype=np.float64),
        legacy_text=True,
    )
    loco_sidecar = loco_d.with_suffix(".npy")
    loco_sidecar.unlink()
    loco_sidecar.symlink_to(outside)

    loco_manifest: dict[str, object] = {
        "generation": "gen01",
        "artifacts": {"1": {"eigenD": loco_d.name, "eigenU": loco_u.name}},
    }
    assert resolve_eigen_cache(loco_manifest, gen_dir, "loco", ["1"]) is None


def test_read_array_artifact_confines_sidecar_read_and_cache_write(
    tmp_path: Path,
) -> None:
    """allowed_root blocks both escaping sidecar reads and escaping cache writes."""
    root = tmp_path / "confined"
    root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    txt_path = root / "custom.txt"
    txt_path.write_text("1.0\n2.0\n", encoding="utf-8")

    (root / "jamma-arrays").symlink_to(outside_dir)
    with pytest.raises(ValueError, match="escapes directory"):
        read_array_artifact(
            txt_path,
            what="eigenvalue",
            parse_text=lambda p: np.loadtxt(p, dtype=np.float64),
            check=lambda a, p: a,
            allowed_root=root,
        )
    assert list(outside_dir.glob("*")) == []


def test_eigen_confinement_converts_symlink_loop_to_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Symlink loops (OSError or Python 3.11/3.12 RuntimeError) become ValueError."""
    gen_dir = tmp_path / "eigen"
    gen_dir.mkdir()
    gen = EigenGeneration(gen_dir, "study", "loopgen")
    loop_d = gen_dir / "study.generation.loopgen.loco.chr1.eigenD.npy"
    loop_u = gen_dir / "study.generation.loopgen.loco.chr1.eigenU.npy"
    loop_d.symlink_to(loop_d)
    loop_u.symlink_to(loop_u)

    manifest: dict[str, object] = {
        "generation": "loopgen",
        "artifacts": {"1": {"eigenD": loop_d.name, "eigenU": loop_u.name}},
    }
    assert resolve_eigen_cache(manifest, gen_dir, "study", ["1"]) is None

    real_resolve = Path.resolve
    for exc_factory in (
        lambda p: RuntimeError(f"Symlink loop from {p}"),
        lambda p: OSError(f"Too many levels of symbolic links: {p}"),
    ):

        def fake_resolve(self: Path, strict: bool = False, _make=exc_factory) -> Path:
            if self.name == loop_d.name:
                raise _make(self)
            return real_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", fake_resolve)
        with pytest.raises(ValueError, match="Cannot resolve"):
            require_path_within_root(loop_d, gen_dir, what="eigen member")
        with pytest.raises(ValueError, match="Cannot resolve"):
            gen.member_paths("1", ".npy")
        with pytest.raises(ValueError, match="Cannot resolve"):
            read_array_artifact(
                loop_d,
                what="eigenvalue",
                parse_text=lambda p: np.zeros(1),
                check=lambda a, p: a,
                allowed_root=gen_dir,
            )
        assert resolve_eigen_cache(manifest, gen_dir, "study", ["1"]) is None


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


def test_zstd_chunked_multiframe_and_window_limit() -> None:
    """Chunked zstd inflation handles multi-frame streams and caps decoder windows."""
    zstd_mod = _zstd_module()
    if zstd_mod is None:
        pytest.skip("zstd module unavailable on this interpreter")

    inflate = _require_zstd()

    n_frames = (_ZSTD_INPUT_CHUNK * 3) // 20
    payload_piece = b"0123456789abcdef"
    multi_stream = b"".join(zstd_mod.compress(payload_piece) for _ in range(n_frames))
    assert len(multi_stream) > _ZSTD_INPUT_CHUNK * 2
    expected = payload_piece * n_frames
    assert inflate(multi_stream, len(expected) + 1) == expected
    assert len(inflate(multi_stream, 50)) == 50

    rng = np.random.default_rng(12345)
    incompressible = rng.integers(0, 256, size=_ZSTD_INPUT_CHUNK * 3, dtype=np.uint8)
    raw_bytes = incompressible.tobytes()
    compressed_big = zstd_mod.compress(raw_bytes)
    assert len(compressed_big) > _ZSTD_INPUT_CHUNK * 2
    assert inflate(compressed_big, len(raw_bytes) + 1) == raw_bytes

    empty_frame = zstd_mod.compress(b"")
    many_empty = empty_frame * 2_000 + zstd_mod.compress(b"tail")
    assert inflate(many_empty, 16) == b"tail"
    assert inflate(empty_frame, 1) == b""

    comp_big_win = zstd_mod.ZstdCompressor(
        options={zstd_mod.CompressionParameter.window_log: 27}
    )
    huge_window_stream = comp_big_win.compress(b"x" * 64) + comp_big_win.flush()
    with pytest.raises(zstd_mod.ZstdError):
        inflate(huge_window_stream, 128)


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
