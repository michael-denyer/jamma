"""Tests for LOCO per-chromosome eigendecomposition caching.

Validates:
- _validated_eigen_cache: complete and partial cache reuse, .txt fallback
- run_lmm_loco write_eigen: per-chr eigen file creation with correct dimensions
- write_eigen=True without eigen_dir raises ValueError
- Dimension mismatch on cached read raises ValueError
- Cached LOCO run produces identical results to non-cached run
- The PLINK cache key is pinned, so caches written before the dataset
  migration still hit
"""

from __future__ import annotations

import errno
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jamma.genotype.dataset import GenotypeDataset
from jamma.io import read_fam_phenotypes
from jamma.lmm.eigen_cache import (
    EIGEN_CACHE_SCHEMA_VERSION,
    EigenCacheComponents,
    compute_eigen_cache_key,
    read_eigen_cache_manifest,
    resolve_eigen_cache,
    write_eigen_cache_manifest,
)
from jamma.lmm.eigen_io import EigenGeneration, read_eigen_files, write_eigen_files
from jamma.lmm.loco import LocoConfig
from jamma.lmm.loco_eigen import (
    CachedEigenPair,
    _cached_eigen_pairs,
    _validated_eigen_cache,
)
from jamma.lmm.schema import LmmConfig
from tests.fixture_paths import LOCO, MOUSE
from tests.support import require_fixture

MOUSE_HS1940_DIR = MOUSE.dir
MOUSE_HS1940_BFILE = MOUSE.bfile


require_fixture(
    MOUSE_HS1940_BFILE.with_suffix(".bed"), MOUSE_HS1940_BFILE.with_suffix(".fam")
)


def _dummy_components(maf_threshold: float = 0.01) -> EigenCacheComponents:
    """Build a complete EigenCacheComponents for manifest write tests.

    The manifest tests care about the cache_key, not the components payload,
    so a valid fully-populated default keeps the call sites type-clean.
    maf_threshold is exposed because the roundtrip test asserts on it.
    """
    return {
        "schema_version": EIGEN_CACHE_SCHEMA_VERSION,
        "bed_fingerprint": "data.bed:64:1",
        "bim_sha256": "0" * 64,
        "maf_threshold": maf_threshold,
        "miss_threshold": 0.05,
        "valid_mask_sha256": "1" * 64,
        "ksnps": "none",
    }


_TEST_KEY = "TESTKEY"


def _write_cache_entries(
    loco: LocoConfig, chr_names: list[str], *, n: int = 10
) -> None:
    """Populate the eigen cache for the given chromosomes.

    Names the files via ``EigenGeneration.write_member``, the method the
    production writer uses, so a test cannot pass by re-encoding the naming
    convention the reader is supposed to agree with.
    """
    assert loco.eigen_dir is not None
    generation = EigenGeneration(loco.eigen_dir, loco.prefix, "testgeneration")
    members = {
        ch: generation.write_member(
            ch,
            np.random.default_rng(42).random(n),
            np.eye(n),
            legacy_text=loco.legacy_text,
        )
        for ch in chr_names
    }
    write_eigen_cache_manifest(
        generation, _TEST_KEY, components=_dummy_components(), members=members
    )


def _cache(
    loco: LocoConfig, chr_names: list[str], *, n: int = 10
) -> dict[str, CachedEigenPair]:
    """Look the cache up under the key ``_write_cache_entries`` commits."""
    assert loco.eigen_dir is not None
    return _validated_eigen_cache(
        loco,
        chr_names,
        _TEST_KEY,
        eigen_dir=loco.eigen_dir,
        sample_digest="basis",
        n_samples=n,
    )


def _committed_cache(
    eigen_dir: Path, prefix: str, chr_names: list[str]
) -> dict[str, tuple[Path, Path]] | None:
    """Resolve whatever generation a real run committed, whatever its key."""
    manifest = read_eigen_cache_manifest(eigen_dir, prefix)
    assert manifest is not None, f"no LOCO eigen manifest in {eigen_dir}"
    return resolve_eigen_cache(manifest, eigen_dir, prefix, chr_names)


@pytest.mark.tier0
def test_loco_config_still_importable_from_jamma_lmm_loco() -> None:
    """LocoConfig moved to ``loco_config`` but the old path stays.

    ``from jamma.lmm.loco import LocoConfig`` is what ``jamma.pipeline`` and
    ``jamma.lmm.__init__`` use, and LocoConfig is public API as of 7.0.0.

    Identity rather than importability: a second class definition with the same
    name would satisfy an import check while breaking ``isinstance``.
    """
    from jamma.lmm import loco, loco_config

    for name in ("LocoConfig", "DEFAULT_LOCO_CONFIG"):
        assert getattr(loco, name) is getattr(loco_config, name), (
            f"jamma.lmm.loco.{name} is not the same object as "
            f"jamma.lmm.loco_config.{name}"
        )


@pytest.mark.tier0
class TestLocoConfigArtifactNaming:
    """LocoConfig owns the on-disk names for LOCO kinship artifacts.

    Pinned literally rather than derived, because these filenames are the
    contract with the CLI's -eigen-dir cache and with GEMMA's .cXX.txt layout.
    Building them from the config under test would assert nothing.
    """

    def test_kinship_path(self, tmp_path: Path) -> None:
        loco = LocoConfig(kinship_output_dir=tmp_path, prefix="study")
        assert loco.kinship_path("3") == tmp_path / "study.loco.cXX.chr3.npy"

    def test_kinship_path_legacy_text(self, tmp_path: Path) -> None:
        loco = LocoConfig(kinship_output_dir=tmp_path, prefix="study", legacy_text=True)
        assert loco.kinship_path("3") == tmp_path / "study.loco.cXX.chr3.txt"

    def test_paths_raise_without_their_directory(self) -> None:
        """The path builder names its missing field rather than returning a
        path rooted at the process cwd."""
        loco = LocoConfig()
        with pytest.raises(ValueError, match="requires kinship_output_dir"):
            loco.kinship_path("1")


@pytest.mark.tier0
class TestValidatedEigenCache:
    """Tests for the _validated_eigen_cache lookup."""

    def test_complete_cache_returns_dict(self, tmp_path: Path) -> None:
        """When all per-chr .npy files exist, every chromosome is a hit."""
        chr_names = ["1", "2", "3"]
        loco = LocoConfig(eigen_dir=tmp_path)
        _write_cache_entries(loco, chr_names)

        result = _cache(loco, chr_names)
        assert result is not None
        assert set(result.keys()) == set(chr_names)
        for ch in chr_names:
            assert result[ch].eigenvalues.exists()
            assert result[ch].eigenvectors.exists()

    def test_partial_cache_returns_committed_pairs(self, tmp_path: Path) -> None:
        """Missing chromosomes leave valid hits available."""
        loco = LocoConfig(eigen_dir=tmp_path)
        _write_cache_entries(loco, ["1", "2"])

        assert set(_cache(loco, ["1", "2", "3"])) == {"1", "2"}

    def test_legacy_text_fallback(self, tmp_path: Path) -> None:
        """When legacy_text=True, checks for .txt files instead of .npy."""
        chr_names = ["1", "2"]
        loco = LocoConfig(eigen_dir=tmp_path, legacy_text=True)
        _write_cache_entries(loco, chr_names)

        result = _cache(loco, chr_names)
        assert result is not None
        assert set(result.keys()) == set(chr_names)

    def test_manifest_format_overrides_requested_write_format(
        self, tmp_path: Path
    ) -> None:
        """A committed cache reads the exact members named by its manifest."""
        _write_cache_entries(LocoConfig(eigen_dir=tmp_path), ["1"])

        text_lookup = LocoConfig(eigen_dir=tmp_path, legacy_text=True)
        cache = _cache(text_lookup, ["1"])
        assert cache is not None
        assert cache["1"].eigenvalues.suffix == ".npy"

    def test_text_cache_also_satisfies_binary_lookup(self, tmp_path: Path) -> None:
        """The .npy sidecar written alongside GEMMA text is a usable cache."""
        _write_cache_entries(LocoConfig(eigen_dir=tmp_path, legacy_text=True), ["1"])

        assert "1" in _cache(LocoConfig(eigen_dir=tmp_path), ["1"])

    def test_large_text_hit_needs_no_temporary_disk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing sidecar must not require a scratch matrix on disk."""
        n = 512
        d_path, u_path = tmp_path / "d.eigenD.txt", tmp_path / "u.eigenU.txt"
        np.savetxt(d_path, np.ones(n))
        np.savetxt(u_path, np.eye(n), fmt="%.10g")

        def no_temp_space(*args, **kwargs):
            raise OSError("No temporary disk space")

        monkeypatch.setattr(tempfile, "mkdtemp", no_temp_space)
        [(name, values, vectors)] = _cached_eigen_pairs(
            {"1": CachedEigenPair("1", d_path, u_path, tmp_path, n)},
            {"1": np.array([0])},
            show_progress=False,
        )
        assert name == "1"
        np.testing.assert_array_equal(values, np.ones(n))
        np.testing.assert_array_equal(vectors, np.eye(n))
        assert set(tmp_path.iterdir()) == {d_path, u_path}

    @pytest.mark.parametrize(
        ("damage", "error", "code"),
        [("deleted", FileNotFoundError, errno.ENOENT), ("emptied", ValueError, None)],
    )
    def test_member_lost_after_validation_is_named(
        self, tmp_path: Path, damage: str, error: type[Exception], code: int | None
    ) -> None:
        """A pair can be damaged between the lookup and the read."""
        loco = LocoConfig(eigen_dir=tmp_path)
        _write_cache_entries(loco, ["7"])
        pair = _cache(loco, ["7"])["7"]
        if damage == "deleted":
            pair.eigenvalues.unlink()
        else:
            pair.eigenvalues.write_bytes(b"")

        with pytest.raises(error, match="chromosome 7") as failure:
            pair.read()
        assert str(pair.eigenvalues) in str(failure.value)
        assert str(pair.eigenvectors) in str(failure.value)
        assert getattr(failure.value, "errno", None) == code

    def test_empty_dir_returns_no_hits(self, tmp_path: Path) -> None:
        result = _cache(LocoConfig(eigen_dir=tmp_path), ["1", "2"])
        assert result == {}

    def test_reader_retains_selected_loco_generation_after_commit(
        self, tmp_path: Path
    ) -> None:
        loco = LocoConfig(eigen_dir=tmp_path, prefix="study")
        _write_cache_entries(loco, ["1", "2"], n=2)
        selected = _cache(loco, ["1", "2"], n=2)
        assert selected is not None

        replacement = EigenGeneration(tmp_path, "study", "replacement")
        members = {
            chromosome: replacement.write_member(
                chromosome, np.full(2, 4.0), np.fliplr(np.eye(2))
            )
            for chromosome in ("1", "2")
        }
        write_eigen_cache_manifest(
            replacement, "NEWKEY", components=_dummy_components(), members=members
        )

        pairs = list(
            _cached_eigen_pairs(
                selected,
                {"1": np.array([0]), "2": np.array([1])},
                show_progress=False,
            )
        )
        for _chromosome, eigenvalues, eigenvectors in pairs:
            assert not np.all(eigenvalues == 4.0)
            np.testing.assert_array_equal(eigenvectors, np.eye(2))


@pytest.mark.slow
class TestLocoWriteEigen:
    """Tests for run_lmm_loco with write_eigen=True."""

    def test_write_eigen_produces_correct_per_chr_files(self, tmp_path: Path) -> None:
        """write_eigen=True writes eigenD/eigenU per chromosome with correct dims."""
        from jamma.lmm.loco import run_lmm_loco
        from jamma.lmm.prepare_common import compute_valid_mask

        fam_path = MOUSE_HS1940_BFILE.with_suffix(".fam")
        phenotypes = read_fam_phenotypes(fam_path)
        ds = GenotypeDataset.open_plink(MOUSE_HS1940_BFILE)
        partitions = ds.partitions
        unique_chrs = sorted(partitions.keys())

        valid_mask = compute_valid_mask(phenotypes, None)
        n_valid = int(np.sum(valid_mask))

        result = run_lmm_loco(
            dataset=GenotypeDataset.open_plink(MOUSE_HS1940_BFILE),
            phenotypes=phenotypes,
            output_path=tmp_path / "result.assoc.txt",
            config=LmmConfig(lmm_mode=1, check_memory=False, show_progress=False),
            loco=LocoConfig(write_eigen=True, eigen_dir=tmp_path, prefix="result"),
        )
        assert result.n_tested > 0

        cache = _committed_cache(tmp_path, "result", unique_chrs)
        assert cache is not None
        for ch in unique_chrs:
            d_path, u_path = cache[ch]
            assert d_path.exists(), f"Missing eigenD for chr {ch}"
            assert u_path.exists(), f"Missing eigenU for chr {ch}"
            eigenvalues = np.load(d_path)
            eigenvectors = np.load(u_path)
            assert eigenvalues.shape == (n_valid,)
            assert eigenvectors.shape == (n_valid, n_valid)
            assert np.all(eigenvalues[:-1] <= eigenvalues[1:])
            np.testing.assert_allclose(
                np.sum(eigenvectors * eigenvectors, axis=0),
                np.ones(n_valid),
                rtol=1e-12,
                atol=1e-12,
            )
            assert abs(eigenvectors[:, 0] @ eigenvectors[:, -1]) < 1e-12


@pytest.mark.slow
class TestLocoEigenCacheIntegration:
    """End-to-end tests for LOCO eigen cache write/read cycle."""

    def test_cached_run_produces_identical_results(self, tmp_path: Path) -> None:
        """Write eigen, then read cache: results must be numerically identical.

        Also pins that the cache is actually reused: a regression that silently
        recomputes instead of loading would emit no cache-found line, which the
        log-sink assertion below catches. (loguru does not propagate to pytest's
        caplog without wiring, so we capture via a logger sink, the project's
        established pattern.)
        """
        from loguru import logger

        from jamma.lmm.loco import run_lmm_loco
        from jamma.validation.compare import load_gemma_assoc

        fam_path = MOUSE_HS1940_BFILE.with_suffix(".fam")
        phenotypes = read_fam_phenotypes(fam_path)
        eigen_dir = tmp_path / "eigen_cache"
        eigen_dir.mkdir()

        out1 = tmp_path / "run1.assoc.txt"
        run_lmm_loco(
            dataset=GenotypeDataset.open_plink(MOUSE_HS1940_BFILE),
            phenotypes=phenotypes,
            output_path=out1,
            config=LmmConfig(lmm_mode=1, check_memory=False, show_progress=False),
            loco=LocoConfig(write_eigen=True, eigen_dir=eigen_dir, prefix="result"),
        )

        out2 = tmp_path / "run2.assoc.txt"
        cache_messages: list[str] = []
        handler_id = logger.add(
            lambda msg: cache_messages.append(msg),
            level="INFO",
            format="{message}",
        )
        try:
            run_lmm_loco(
                dataset=GenotypeDataset.open_plink(MOUSE_HS1940_BFILE),
                phenotypes=phenotypes,
                output_path=out2,
                config=LmmConfig(lmm_mode=1, check_memory=False, show_progress=False),
                loco=LocoConfig(eigen_dir=eigen_dir, prefix="result"),
            )
        finally:
            logger.remove(handler_id)

        assert any("Found complete LOCO eigen cache" in m for m in cache_messages), (
            f"cache was not reused (no cache-found log line): {cache_messages!r}"
        )

        results1 = load_gemma_assoc(out1)
        results2 = load_gemma_assoc(out2)
        assert len(results1) > 0
        assert len(results2) > 0

        r2_by_rs = {r.rs: r for r in results2}

        common_count = 0
        for r1 in results1:
            r2 = r2_by_rs.get(r1.rs)
            if r2 is None:
                continue
            common_count += 1
            np.testing.assert_allclose(
                r1.beta,
                r2.beta,
                rtol=1e-10,
                atol=1e-14,
                err_msg=f"beta mismatch for {r1.rs}",
            )
            np.testing.assert_allclose(
                r1.se,
                r2.se,
                rtol=1e-10,
                atol=1e-14,
                err_msg=f"se mismatch for {r1.rs}",
            )
            assert r1.p_wald is not None, f"p_wald absent in fresh run for {r1.rs}"
            assert r2.p_wald is not None, f"p_wald absent in cached run for {r1.rs}"
            np.testing.assert_allclose(
                r1.p_wald,
                r2.p_wald,
                rtol=1e-8,
                atol=1e-14,
                err_msg=f"p_wald mismatch for {r1.rs}",
            )

        min_expected = int(0.99 * min(len(results1), len(results2)))
        assert common_count >= min_expected, (
            f"Only {common_count} common SNPs out of "
            f"{len(results1)}/{len(results2)} — expected >= {min_expected}"
        )


@pytest.mark.slow
class TestLocoEigenCacheFallback:
    """Integration tests for LOCO eigen cache fallback behavior."""

    def test_empty_eigen_dir_falls_back_to_compute(self, tmp_path: Path) -> None:
        """LOCO with eigen_dir pointing to empty dir runs normally."""
        from jamma.lmm.loco import run_lmm_loco

        fam_path = MOUSE_HS1940_BFILE.with_suffix(".fam")
        phenotypes = read_fam_phenotypes(fam_path)
        empty_dir = tmp_path / "empty_eigen"
        empty_dir.mkdir()

        result = run_lmm_loco(
            dataset=GenotypeDataset.open_plink(MOUSE_HS1940_BFILE),
            phenotypes=phenotypes,
            output_path=tmp_path / "result.assoc.txt",
            config=LmmConfig(lmm_mode=1, check_memory=False, show_progress=False),
            loco=LocoConfig(eigen_dir=empty_dir, prefix="result"),
        )
        assert result.n_tested > 0

    def test_partial_cache_falls_back_to_compute(self, tmp_path: Path) -> None:
        """A missing member falls back to computing that chromosome."""
        from jamma.lmm.loco import run_lmm_loco

        fam_path = MOUSE_HS1940_BFILE.with_suffix(".fam")
        phenotypes = read_fam_phenotypes(fam_path)
        ds = GenotypeDataset.open_plink(MOUSE_HS1940_BFILE)
        partitions = ds.partitions
        unique_chrs = sorted(partitions.keys())

        eigen_dir = tmp_path / "partial_eigen"
        eigen_dir.mkdir()
        run_lmm_loco(
            dataset=GenotypeDataset.open_plink(MOUSE_HS1940_BFILE),
            phenotypes=phenotypes,
            output_path=tmp_path / "full.assoc.txt",
            config=LmmConfig(lmm_mode=1, check_memory=False, show_progress=False),
            loco=LocoConfig(write_eigen=True, eigen_dir=eigen_dir, prefix="result"),
        )

        cache = _committed_cache(eigen_dir, "result", unique_chrs)
        assert cache is not None
        first_chr = unique_chrs[0]
        cache[first_chr][0].unlink()

        result = run_lmm_loco(
            dataset=GenotypeDataset.open_plink(MOUSE_HS1940_BFILE),
            phenotypes=phenotypes,
            output_path=tmp_path / "partial.assoc.txt",
            config=LmmConfig(lmm_mode=1, check_memory=False, show_progress=False),
            loco=LocoConfig(eigen_dir=eigen_dir, prefix="result"),
        )
        assert result.n_tested > 0


@pytest.mark.tier0
class TestLocoEigenCacheValidation:
    """Validation and error tests for LOCO eigen cache."""

    def test_write_eigen_without_eigen_dir_raises(self) -> None:
        """write_eigen=True with eigen_dir=None raises at LocoConfig construction.

        The raise is on the config, not on run_lmm_loco. Wrapping the call
        instead would still pass — the ValueError fires while the argument list
        is evaluated, so the runner is never entered — but it would hide which
        object enforces the rule, and needs a PLINK fixture to assert nothing.
        """
        with pytest.raises(ValueError, match="write_eigen=True requires eigen_dir"):
            LocoConfig(write_eigen=True, eigen_dir=None)

    def test_dimension_mismatch_on_cached_eigen_raises(self, tmp_path: Path) -> None:
        """Cached eigen with wrong n_samples raises ValueError with chr context."""
        n_written = 10
        chr_names = ["1", "2"]
        for ch in chr_names:
            eigenvalues = np.random.default_rng(42).random(n_written)
            eigenvectors = np.eye(n_written)
            write_eigen_files(
                eigenvalues,
                eigenvectors,
                tmp_path,
                prefix=f"result.loco.chr{ch}",
            )

        d_path = tmp_path / "result.loco.chr1.eigenD.npy"
        u_path = tmp_path / "result.loco.chr1.eigenU.npy"
        with pytest.raises(ValueError, match="have 10 samples but pipeline expects 20"):
            read_eigen_files(d_path, u_path, n_samples=20)


@pytest.mark.tier0
class TestPlinkEigenCacheKeyPin:
    """The PLINK key is byte-identical to the one master computed from a path.

    The literals were computed by master's ``compute_eigen_cache_key(bfile,
    ...)`` on the same copy. A changed literal means every eigen cache users
    already have on disk silently stops hitting.
    """

    MTIME_NS = 1_700_000_000_123_456_789

    @pytest.mark.parametrize(
        ("ksnps_step", "expected"),
        [
            (None, "868f241d18fc713d9f40e9eed2436ff65845c563fdb68dc5928e60a796d0f1b6"),
            (3, "d8f5cb36477051c266de89b4790d7673af381cd3d85857ce18bcbbe6593481f9"),
        ],
    )
    def test_key_matches_master_literal(
        self, tmp_path: Path, ksnps_step: int | None, expected: str
    ) -> None:
        require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
        prefix = tmp_path / LOCO.bfile.name
        for ext in (".bed", ".bim", ".fam"):
            shutil.copy(LOCO.bfile.with_suffix(ext), prefix.with_suffix(ext))
        os.utime(prefix.with_suffix(".bed"), ns=(self.MTIME_NS, self.MTIME_NS))
        dataset = GenotypeDataset.open_plink(prefix)
        valid_mask = np.ones(dataset.n_samples, dtype=bool)
        valid_mask[::7] = False

        key, components = compute_eigen_cache_key(
            dataset,
            maf_threshold=0.01,
            miss_threshold=0.05,
            valid_mask=valid_mask,
            ksnps_indices=None
            if ksnps_step is None
            else np.arange(0, dataset.n_variants, ksnps_step),
        )

        assert components["bed_fingerprint"] == (
            f"{LOCO.bfile.name}.bed:12503:{self.MTIME_NS}"
        )
        assert key == expected


@pytest.mark.tier0
class TestEigenDirCLI:
    """Tests for --eigen-dir CLI flag."""

    def test_eigen_dir_accepted_by_pipeline_config(self) -> None:
        """PipelineConfig accepts eigen_dir field."""
        from jamma.pipeline import PipelineConfig

        config = PipelineConfig(
            bfile=Path("dummy"),
            lmm_mode=1,
            loco=True,
            eigen_dir=Path("/tmp/eigen"),
        )
        assert config.eigen_dir == Path("/tmp/eigen")

    def test_eigen_dir_none_by_default(self) -> None:
        """PipelineConfig.eigen_dir is None by default."""
        from jamma.pipeline import PipelineConfig

        config = PipelineConfig(
            bfile=Path("dummy"),
            lmm_mode=1,
        )
        assert config.eigen_dir is None


@pytest.mark.tier0
class TestLocoWriteEigenAutoDefault:
    """PipelineConfig defaults eigen_dir for LOCO write_eigen (Python API parity).

    The CLI defaults --eigen-dir to the output directory when -loco -eigen
    is set; the Python API (gwas / PipelineConfig) must do the same so that
    ``gwas(..., loco=True, write_eigen=True)`` does not raise. Regression
    test for the broken eigen-cache API.
    """

    def test_loco_write_eigen_defaults_eigen_dir_to_output_dir(self) -> None:
        """loco + write_eigen + no eigen_dir → eigen_dir becomes output_dir."""
        from jamma.pipeline import PipelineConfig

        config = PipelineConfig(
            bfile=Path("dummy"),
            lmm_mode=1,
            loco=True,
            write_eigen=True,
            output_dir=Path("out"),
        )
        assert config.eigen_dir == Path("out")

    def test_explicit_eigen_dir_not_overridden(self) -> None:
        """An explicitly supplied eigen_dir is preserved, not defaulted."""
        from jamma.pipeline import PipelineConfig

        config = PipelineConfig(
            bfile=Path("dummy"),
            lmm_mode=1,
            loco=True,
            write_eigen=True,
            output_dir=Path("out"),
            eigen_dir=Path("custom_eigen"),
        )
        assert config.eigen_dir == Path("custom_eigen")

    def test_non_loco_write_eigen_does_not_default_eigen_dir(self) -> None:
        """Standard (non-LOCO) write_eigen leaves eigen_dir as None.

        The non-LOCO path writes eigen files to output_dir directly and never
        consults eigen_dir, so it must stay None.
        """
        from jamma.pipeline import PipelineConfig

        config = PipelineConfig(
            bfile=Path("dummy"),
            lmm_mode=1,
            loco=False,
            write_eigen=True,
            output_dir=Path("out"),
        )
        assert config.eigen_dir is None


@pytest.mark.slow
class TestGwasLocoWriteEigen:
    """End-to-end: gwas(loco=True, write_eigen=True) without eigen_dir works.

    Regression for the broken Python eigen-cache API: this call previously
    raised ``ValueError: write_eigen=True requires eigen_dir to be set``
    because the API never defaulted eigen_dir the way the CLI does.
    """

    def test_gwas_loco_write_eigen_writes_eigen_to_output_dir(
        self, tmp_path: Path
    ) -> None:
        """No eigen_dir given: per-chr eigen files land in output_dir."""
        from jamma import gwas

        out_dir = tmp_path / "out"
        result = gwas(
            str(MOUSE_HS1940_BFILE),
            loco=True,
            write_eigen=True,
            output_dir=str(out_dir),
            check_memory=False,
            show_progress=False,
        )
        assert result.n_snps_tested > 0

        ds = GenotypeDataset.open_plink(MOUSE_HS1940_BFILE)
        unique_chrs = sorted(ds.partitions.keys())
        for ch in unique_chrs:
            assert list(out_dir.glob(f"result.generation.*.loco.chr{ch}.eigenD.npy")), (
                f"Missing eigenD for chr {ch} in output_dir"
            )
            assert list(out_dir.glob(f"result.generation.*.loco.chr{ch}.eigenU.npy")), (
                f"Missing eigenU for chr {ch} in output_dir"
            )


@pytest.mark.slow
class TestLocoLegacyText:
    """LOCO honors legacy_text for kinship and eigen artifacts.

    Regression test for GEMMA_DIVERGENCES §13: --legacy-text was ignored on
    the LOCO path, producing .npy instead of GEMMA-compatible .txt files.
    """

    def test_run_lmm_loco_legacy_text_writes_txt_artifacts(
        self, tmp_path: Path
    ) -> None:
        """legacy_text=True writes .txt eigen and kinship files."""
        from jamma.lmm.loco import run_lmm_loco

        fam_path = MOUSE_HS1940_BFILE.with_suffix(".fam")
        phenotypes = read_fam_phenotypes(fam_path)
        ds = GenotypeDataset.open_plink(MOUSE_HS1940_BFILE)
        unique_chrs = sorted(ds.partitions.keys())

        run_lmm_loco(
            dataset=GenotypeDataset.open_plink(MOUSE_HS1940_BFILE),
            phenotypes=phenotypes,
            output_path=tmp_path / "result.assoc.txt",
            config=LmmConfig(lmm_mode=1, check_memory=False, show_progress=False),
            loco=LocoConfig(
                kinship_output_dir=tmp_path,
                prefix="result",
                write_eigen=True,
                eigen_dir=tmp_path,
                legacy_text=True,
            ),
        )

        for ch in unique_chrs:
            assert list(
                tmp_path.glob(f"result.generation.*.loco.chr{ch}.eigenD.txt")
            ), f"Missing .txt eigenD for chr {ch}"
            assert list(
                tmp_path.glob(f"result.generation.*.loco.chr{ch}.eigenU.txt")
            ), f"Missing .txt eigenU for chr {ch}"
            assert (tmp_path / f"result.loco.cXX.chr{ch}.txt").exists(), (
                f"Missing .txt kinship for chr {ch}"
            )


@pytest.mark.slow
class TestLocoEigenCacheStaleDetection:
    """End-to-end: a cache whose inputs changed must NOT be silently reused."""

    def test_changed_filter_invalidates_cache(self, tmp_path: Path) -> None:
        """Cache written at maf=0.01, then read with maf=0.05, must recompute.

        Proven by equality to a from-scratch maf=0.05 run: if the stale maf=0.01
        eigen cache were silently reused, results would differ.
        """
        from jamma.lmm.loco import run_lmm_loco
        from jamma.validation.compare import load_gemma_assoc

        fam_path = MOUSE_HS1940_BFILE.with_suffix(".fam")
        phenotypes = read_fam_phenotypes(fam_path)
        eigen_dir = tmp_path / "eigen_cache"
        eigen_dir.mkdir()

        common: dict[str, Any] = {
            "dataset": GenotypeDataset.open_plink(MOUSE_HS1940_BFILE),
            "phenotypes": phenotypes,
        }

        def quiet_lmm_config(maf_threshold: float) -> LmmConfig:
            return LmmConfig(
                lmm_mode=1,
                check_memory=False,
                show_progress=False,
                miss_threshold=0.05,
                maf_threshold=maf_threshold,
            )

        out_fresh = tmp_path / "fresh.assoc.txt"
        run_lmm_loco(
            **common,
            config=quiet_lmm_config(maf_threshold=0.05),
            output_path=out_fresh,
        )

        run_lmm_loco(
            **common,
            config=quiet_lmm_config(maf_threshold=0.01),
            loco=LocoConfig(write_eigen=True, eigen_dir=eigen_dir),
            output_path=tmp_path / "populate.assoc.txt",
        )

        out_cached = tmp_path / "cached.assoc.txt"
        run_lmm_loco(
            **common,
            config=quiet_lmm_config(maf_threshold=0.05),
            loco=LocoConfig(eigen_dir=eigen_dir),
            output_path=out_cached,
        )

        fresh = {r.rs: r for r in load_gemma_assoc(out_fresh)}
        cached = {r.rs: r for r in load_gemma_assoc(out_cached)}
        assert fresh
        assert cached
        common_rs = set(fresh) & set(cached)
        assert common_rs
        for rs in common_rs:
            b_fresh = fresh[rs].beta
            b_cached = cached[rs].beta
            assert b_fresh is not None
            assert b_cached is not None
            np.testing.assert_allclose(
                b_cached,
                b_fresh,
                rtol=1e-8,
                atol=1e-14,
                err_msg=f"beta {rs}: stale maf=0.01 cache silently reused",
            )

    def test_interrupted_rewrite_preserves_prior_committed_generation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An interrupted rewrite leaves the prior complete cache readable.

        Run 1 writes a complete maf=0.01 cache + manifest. Run 2 rewrites with
        maf=0.05 but is interrupted on the second chromosome. The maf=0.01
        manifest remains the commit record for the old immutable generation.
        """
        from jamma.lmm.eigen_cache import eigen_cache_manifest_path
        from jamma.lmm.loco import run_lmm_loco

        fam_path = MOUSE_HS1940_BFILE.with_suffix(".fam")
        phenotypes = read_fam_phenotypes(fam_path)
        eigen_dir = tmp_path / "eigen_cache"
        eigen_dir.mkdir()

        common: dict[str, Any] = {
            "dataset": GenotypeDataset.open_plink(MOUSE_HS1940_BFILE),
            "phenotypes": phenotypes,
        }

        def quiet_lmm_config(maf_threshold: float) -> LmmConfig:
            return LmmConfig(
                lmm_mode=1,
                check_memory=False,
                show_progress=False,
                miss_threshold=0.05,
                maf_threshold=maf_threshold,
            )

        run_lmm_loco(
            **common,
            config=quiet_lmm_config(maf_threshold=0.01),
            loco=LocoConfig(write_eigen=True, eigen_dir=eigen_dir),
            output_path=tmp_path / "populate.assoc.txt",
        )
        manifest = eigen_cache_manifest_path(eigen_dir, "result")
        assert manifest.exists()
        old_manifest = manifest.read_bytes()

        real_write_member = EigenGeneration.write_member
        calls = {"n": 0}

        def interrupting_write_member(
            self: EigenGeneration,
            partition: str | None,
            eigenvalues: np.ndarray,
            eigenvectors: np.ndarray,
            *,
            legacy_text: bool = False,
        ) -> tuple[Path, Path]:
            calls["n"] += 1
            if calls["n"] == 1:
                return real_write_member(
                    self,
                    partition,
                    eigenvalues,
                    eigenvectors,
                    legacy_text=legacy_text,
                )
            raise RuntimeError("simulated interruption")

        monkeypatch.setattr(EigenGeneration, "write_member", interrupting_write_member)

        with pytest.raises(RuntimeError, match="simulated interruption"):
            run_lmm_loco(
                **common,
                config=quiet_lmm_config(maf_threshold=0.05),
                loco=LocoConfig(write_eigen=True, eigen_dir=eigen_dir),
                output_path=tmp_path / "interrupted.assoc.txt",
            )

        assert calls["n"] >= 2, "interruption did not run the real writer first"
        assert manifest.read_bytes() == old_manifest


@pytest.mark.tier1
def test_cached_loco_reports_no_eigen_workers(tmp_path, monkeypatch):
    from loguru import logger

    from jamma.lmm.loco import run_lmm_loco

    require_fixture(LOCO.bed, LOCO.fam)
    monkeypatch.setenv("JAMMA_LOCO_WORKERS", "3")
    config = LmmConfig(check_memory=False, show_progress=False)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    run_lmm_loco(
        GenotypeDataset.open_plink(LOCO.bfile),
        phenotypes,
        config=config,
        loco=LocoConfig(write_eigen=True, eigen_dir=tmp_path),
    )
    messages = []
    sink = logger.add(messages.append, level="INFO", format="{message}")
    try:
        result = run_lmm_loco(
            GenotypeDataset.open_plink(LOCO.bfile),
            phenotypes,
            config=config,
            loco=LocoConfig(eigen_dir=tmp_path),
        )
    finally:
        logger.remove(sink)
    assert result.n_tested > 0
    assert [m for m in messages if m.startswith("LOCO workers:")] == [
        "LOCO workers: 0 (cached eigenpairs)\n"
    ]


@pytest.mark.tier1
def test_write_eigen_with_workers_matches_sequential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """write_eigen under three workers lays down the same cache as under one.

    The same key, components and per-chromosome member names (after the
    per-run generation id), and eigenD/eigenU arrays equal to rounding.
    Concurrent solves on OpenBLAS or MKL share one thread pool, so the last
    bits move between runs: run 34404442767 saw 327 of 10,000 eigenvector
    entries differ by at most 1.94e-16 where the PR run had none. On
    Accelerate each solve is single-threaded and the arrays are identical.
    """
    require_fixture(LOCO.bed, LOCO.fam)
    from jamma.lmm.eigen_cache import read_eigen_cache_manifest
    from jamma.lmm.loco import run_lmm_loco

    phenotypes = read_fam_phenotypes(LOCO.fam)

    def write(workers: int, eigen_dir: Path) -> dict:
        monkeypatch.setenv("JAMMA_LOCO_WORKERS", str(workers))
        run_lmm_loco(
            dataset=GenotypeDataset.open_plink(LOCO.bfile),
            phenotypes=phenotypes,
            config=LmmConfig(check_memory=False, show_progress=False),
            loco=LocoConfig(write_eigen=True, eigen_dir=eigen_dir, prefix="loco"),
        )
        manifest = read_eigen_cache_manifest(eigen_dir, "loco")
        assert manifest is not None
        return manifest

    one = write(1, tmp_path / "w1")
    three = write(3, tmp_path / "w3")

    assert one["cache_key"] == three["cache_key"]
    assert one["components"] == three["components"]
    assert set(one["artifacts"]) == set(three["artifacts"]) == {"1", "2", "3"}
    for chr_name in one["artifacts"]:
        names_one = {
            member: name.replace(one["generation"], "GEN")
            for member, name in one["artifacts"][chr_name].items()
        }
        names_three = {
            member: name.replace(three["generation"], "GEN")
            for member, name in three["artifacts"][chr_name].items()
        }
        assert names_one == names_three
        for member in ("eigenD", "eigenU"):
            np.testing.assert_allclose(
                np.load(tmp_path / "w1" / one["artifacts"][chr_name][member]),
                np.load(tmp_path / "w3" / three["artifacts"][chr_name][member]),
                rtol=1e-10,
                atol=1e-14,
            )
