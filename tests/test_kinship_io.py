"""Tests for kinship I/O and CLI integration.

These tests verify the GEMMA-format kinship output and CLI end-to-end workflow.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from loguru import logger

from jamma.cli import main
from jamma.kinship import write_kinship_matrix
from jamma.kinship.io import read_kinship_matrix, write_loco_kinship_matrices
from jamma.utils.npy_cache import npy_cache_valid
from tests.fixture_paths import SYNTHETIC


@pytest.fixture
def runner():
    """CLI test runner."""
    return CliRunner()


@pytest.fixture
def example_plink_path() -> Path:
    """Path prefix for example PLINK files."""
    return SYNTHETIC.bfile


@pytest.mark.tier0
class TestWriteKinshipFormat:
    """Tests for write_kinship_matrix format compliance."""

    def test_write_kinship_format(self, tmp_path):
        """Verify tab-separated output with precision 10 (legacy_text=True)."""
        K = np.array([[0.123456789012345, 0.987654321098765], [0.987654321098765, 0.5]])
        output_path = tmp_path / "test.cXX.txt"

        write_kinship_matrix(K, output_path, legacy_text=True)

        content = output_path.read_text()
        lines = content.strip().split("\n")

        # Check format: tab-separated
        assert "\t" in lines[0]

        # Check 2 rows for 2x2 matrix
        assert len(lines) == 2

        # Parse first row values
        values = lines[0].split("\t")
        assert len(values) == 2

        # Check precision (10 significant figures, trailing zeros may be dropped)
        # 0.123456789012345 rounds to 10 sig figs as 0.123456789
        assert values[0] == "0.123456789"
        # Verify numeric equivalence to original
        assert np.isclose(float(values[0]), 0.123456789012345, rtol=1e-9)

    def test_write_kinship_creates_directory(self, tmp_path):
        """Parent directories should be created if they don't exist (binary default)."""
        K = np.array([[1.0, 0.5], [0.5, 1.0]])
        output_path = tmp_path / "nested" / "dir" / "test.cXX.txt"

        write_kinship_matrix(K, output_path)

        # Binary default writes .npy, not .txt
        npy_path = output_path.with_suffix(".npy")
        assert npy_path.exists()

    def test_write_kinship_symmetric_matrix(self, tmp_path):
        """Symmetric matrix should write correctly via legacy text."""
        K = np.array(
            [[1.0, 0.3, 0.2], [0.3, 1.0, 0.4], [0.2, 0.4, 1.0]], dtype=np.float64
        )
        output_path = tmp_path / "test.cXX.txt"

        write_kinship_matrix(K, output_path, legacy_text=True)

        # Read back and verify
        lines = output_path.read_text().strip().split("\n")
        assert len(lines) == 3

        # Parse and verify symmetry
        K_read = np.array(
            [[float(v) for v in line.split("\t")] for line in lines], dtype=np.float64
        )
        assert np.allclose(K, K_read)
        assert np.allclose(K_read, K_read.T)

    def test_write_kinship_no_header(self, tmp_path):
        """Output should have no header row (legacy text format)."""
        K = np.array([[0.5, 0.1], [0.1, 0.5]])
        output_path = tmp_path / "test.cXX.txt"

        write_kinship_matrix(K, output_path, legacy_text=True)

        first_line = output_path.read_text().split("\n")[0]
        # First line should be numeric values, not header
        values = first_line.split("\t")
        for v in values:
            float(v)  # Should not raise

    def test_write_kinship_large_values(self, tmp_path):
        """Large values should use scientific notation correctly (legacy text)."""
        K = np.array([[1234567890.123, 0.0], [0.0, 1.0]])
        output_path = tmp_path / "test.cXX.txt"

        write_kinship_matrix(K, output_path, legacy_text=True)

        content = output_path.read_text()
        lines = content.strip().split("\n")
        values = lines[0].split("\t")
        # Should be able to parse back
        assert np.isclose(float(values[0]), 1234567890.123, rtol=1e-9)

    def test_write_kinship_small_values(self, tmp_path):
        """Small values should preserve precision (legacy text)."""
        K = np.array([[1e-10, 0.0], [0.0, 1.0]])
        output_path = tmp_path / "test.cXX.txt"

        write_kinship_matrix(K, output_path, legacy_text=True)

        content = output_path.read_text()
        lines = content.strip().split("\n")
        values = lines[0].split("\t")
        # Should be able to parse back
        assert np.isclose(float(values[0]), 1e-10, rtol=1e-9)

    def test_savetxt_matches_python_loop(self, tmp_path):
        """np.savetxt output must be byte-identical to the old Python loop.

        Guards against format drift if np.savetxt ever changes its %.10g
        rendering. Uses a 50x50 random matrix for non-trivial coverage.
        """
        rng = np.random.default_rng(12345)
        K = rng.standard_normal((50, 50))
        K = (K + K.T) / 2  # Make symmetric like a real kinship matrix

        # Write with np.savetxt (legacy text implementation)
        savetxt_path = tmp_path / "savetxt.cXX.txt"
        write_kinship_matrix(K, savetxt_path, legacy_text=True)

        # Write with old Python loop
        loop_path = tmp_path / "loop.cXX.txt"
        with open(loop_path, "w") as f:
            for i in range(K.shape[0]):
                values = [f"{K[i, j]:.10g}" for j in range(K.shape[1])]
                f.write("\t".join(values) + "\n")

        assert savetxt_path.read_bytes() == loop_path.read_bytes()


@pytest.mark.tier0
class TestKinshipRoundtrip:
    """Tests for write-then-read consistency."""

    def test_kinship_roundtrip(self, tmp_path):
        """Written kinship should load back correctly (binary default)."""

        # Create a realistic kinship matrix
        rng = np.random.default_rng(42)
        n = 10
        X = rng.random((n, 50))
        K = X @ X.T / 50  # Simple kinship-like matrix

        output_path = tmp_path / "test.cXX.txt"
        write_kinship_matrix(K, output_path)

        # Binary default writes .npy
        npy_path = output_path.with_suffix(".npy")
        K_loaded = np.load(npy_path)

        # Binary round-trip is lossless (exact equality)
        np.testing.assert_array_equal(K, K_loaded)

    def test_kinship_roundtrip_legacy_text(self, tmp_path):
        """Written kinship via legacy text round-trips within text precision."""
        # Create a realistic kinship matrix
        rng = np.random.default_rng(42)
        n = 10
        X = rng.random((n, 50))
        K = X @ X.T / 50  # Simple kinship-like matrix

        output_path = tmp_path / "test.cXX.txt"
        write_kinship_matrix(K, output_path, legacy_text=True)

        # Read back
        lines = output_path.read_text().strip().split("\n")
        K_read = np.array(
            [[float(v) for v in line.split("\t")] for line in lines], dtype=np.float64
        )

        # Should match original within precision limits
        # 10 significant figures means about 1e-9 relative tolerance
        assert np.allclose(K, K_read, rtol=1e-9)


@pytest.mark.tier0
class TestReadKinshipValidation:
    """Tests for read_kinship_matrix error paths (non-square, asymmetric, mismatch)."""

    def test_read_kinship_non_square_raises(self, tmp_path):
        """Non-square matrix file raises ValueError mentioning 'square'."""
        from jamma.kinship import read_kinship_matrix

        path = tmp_path / "nonsquare.cXX.txt"
        K_rect = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3]], dtype=np.float64)
        np.savetxt(path, K_rect, fmt="%.10g", delimiter="\t")

        with pytest.raises(ValueError, match="square"):
            read_kinship_matrix(path)

    def test_read_kinship_non_symmetric_raises(self, tmp_path):
        """Asymmetric matrix raises ValueError mentioning 'symmetric'."""
        from jamma.kinship import read_kinship_matrix

        path = tmp_path / "asymm.cXX.txt"
        K_asym = np.array(
            [[1.0, 1.0, 0.2], [0.0, 1.0, 0.3], [0.2, 0.3, 1.0]], dtype=np.float64
        )
        np.savetxt(path, K_asym, fmt="%.10g", delimiter="\t")

        with pytest.raises(ValueError, match="symmetric"):
            read_kinship_matrix(path)

    def test_read_kinship_single_off_diagonal_asymmetry_detected(self, tmp_path):
        """A single asymmetric entry is caught by the exact symmetry check."""
        from jamma.kinship import read_kinship_matrix

        n = 50
        K = np.eye(n, dtype=np.float64)
        K[1, 2] = 0.5  # asymmetric: K[1,2] != K[2,1]
        path = tmp_path / "sneaky_asymm.cXX.npy"
        np.save(path, K)

        with pytest.raises(ValueError, match="symmetric"):
            read_kinship_matrix(path)

    def test_read_kinship_dimension_mismatch_raises(self, tmp_path):
        """Correct symmetric 5x5 matrix with n_samples=10 raises dimension error."""
        from jamma.kinship import read_kinship_matrix

        path = tmp_path / "dim_mismatch.cXX.txt"
        rng = np.random.default_rng(42)
        A = rng.standard_normal((5, 5))
        K = (A @ A.T) / 5
        K = (K + K.T) / 2
        np.savetxt(path, K, fmt="%.10g", delimiter="\t")

        with pytest.raises(ValueError, match="dimension"):
            read_kinship_matrix(path, n_samples=10)

    def test_read_kinship_valid_roundtrip(self, tmp_path):
        """Valid symmetric PSD matrix round-trips through write/read correctly."""
        from jamma.kinship import read_kinship_matrix

        rng = np.random.default_rng(42)
        A = rng.standard_normal((5, 5))
        K = (A @ A.T) / 5
        K = (K + K.T) / 2  # Ensure exact symmetry

        # Binary default: write .npy, read via .txt path (auto-detect)
        path = tmp_path / "valid.cXX.txt"
        write_kinship_matrix(K, path)

        # Pass the .txt path; auto-detect finds .npy sibling
        K_loaded = read_kinship_matrix(path, n_samples=5)

        assert K_loaded.shape == (5, 5)
        np.testing.assert_array_equal(K, K_loaded)


@pytest.mark.tier0
class TestWriteLocoKinshipMatrices:
    """Tests for write_loco_kinship_matrices."""

    def _make_kinship(self, n: int = 4, seed: int = 0) -> np.ndarray:
        """Return a small symmetric PSD kinship matrix."""
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((n, n))
        K = (A @ A.T) / n
        return (K + K.T) / 2

    def test_writes_one_file_per_chromosome(self, tmp_path):
        """One output file is written for each (chr, K) pair."""
        loco_iter = (
            ("1", self._make_kinship(seed=1)),
            ("2", self._make_kinship(seed=2)),
            ("X", self._make_kinship(seed=3)),
        )

        paths = write_loco_kinship_matrices(loco_iter, tmp_path)

        assert len(paths) == 3

    def test_output_filenames_use_expected_pattern(self, tmp_path):
        """Files are named {prefix}.loco.cXX.chr{chr}.npy (binary default)."""
        loco_iter = [
            ("1", self._make_kinship(seed=0)),
            ("22", self._make_kinship(seed=1)),
        ]

        paths = write_loco_kinship_matrices(loco_iter, tmp_path, prefix="study")

        names = {p.name for p in paths}
        assert "study.loco.cXX.chr1.npy" in names
        assert "study.loco.cXX.chr22.npy" in names

    def test_output_filenames_legacy_text(self, tmp_path):
        """legacy_text=True produces .txt files."""
        loco_iter = [
            ("1", self._make_kinship(seed=0)),
            ("22", self._make_kinship(seed=1)),
        ]

        paths = write_loco_kinship_matrices(
            loco_iter, tmp_path, prefix="study", legacy_text=True
        )

        names = {p.name for p in paths}
        assert "study.loco.cXX.chr1.txt" in names
        assert "study.loco.cXX.chr22.txt" in names

    def test_default_prefix_is_result(self, tmp_path):
        """Default prefix is 'result', binary writes .npy."""
        loco_iter = [("3", self._make_kinship())]

        paths = write_loco_kinship_matrices(loco_iter, tmp_path)

        assert paths[0].name == "result.loco.cXX.chr3.npy"

    def test_output_directory_created_if_missing(self, tmp_path):
        """Output directory (and parents) are created if they don't exist."""
        output_dir = tmp_path / "nested" / "loco"
        loco_iter = [("1", self._make_kinship())]

        write_loco_kinship_matrices(loco_iter, output_dir)

        assert output_dir.exists()

    def test_matrix_content_roundtrips(self, tmp_path):
        """Written kinship matrices load back with GEMMA-format precision."""
        from jamma.kinship.io import read_kinship_matrix

        K1 = self._make_kinship(n=5, seed=10)
        K2 = self._make_kinship(n=5, seed=20)
        loco_iter = [("1", K1.copy()), ("2", K2.copy())]

        paths = write_loco_kinship_matrices(loco_iter, tmp_path)

        for path, K_expected in zip(paths, [K1, K2], strict=True):
            K_loaded = read_kinship_matrix(path)
            np.testing.assert_allclose(K_loaded, K_expected, rtol=1e-9)

    def test_returns_paths_in_iterator_order(self, tmp_path):
        """Returned paths preserve the same order as the input iterator."""
        chromosomes = ["5", "3", "1"]
        loco_iter = [(c, self._make_kinship(seed=i)) for i, c in enumerate(chromosomes)]

        paths = write_loco_kinship_matrices(loco_iter, tmp_path)

        for path, chr_name in zip(paths, chromosomes, strict=True):
            assert f"chr{chr_name}" in path.name

    def test_empty_iterator_returns_empty_list(self, tmp_path):
        """Empty iterator produces an empty result list."""
        paths = write_loco_kinship_matrices(iter([]), tmp_path)

        assert paths == []


@pytest.mark.tier0
class TestBinaryKinship:
    """Tests for binary .npy kinship I/O (new default format)."""

    def _make_kinship(self, n: int = 5, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((n, n))
        K = (A @ A.T) / n
        return (K + K.T) / 2

    def test_binary_kinship_roundtrip(self, tmp_path):
        """write_kinship_matrix writes .npy by default; reading it back is exact."""

        K = self._make_kinship(n=8)
        txt_path = tmp_path / "test.cXX.txt"
        write_kinship_matrix(K, txt_path)

        npy_path = tmp_path / "test.cXX.npy"
        assert npy_path.exists(), ".npy file should be written by default"

        K_loaded = np.load(npy_path)
        np.testing.assert_array_equal(K, K_loaded)

    def test_binary_publication_failure_preserves_destination(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed binary write leaves a pre-existing .npy intact.

        np.save truncates its target on open, and npy_cache_valid accepts any
        non-empty sidecar, so a half-written .npy is preferred on the next
        read. The text path got this guarantee in #222; the default binary
        path is the one that carries the real matrices.
        """
        npy_path = tmp_path / "kinship.cXX.npy"
        np.save(npy_path, self._make_kinship(n=4))
        old_bytes = npy_path.read_bytes()

        def raise_on_replace(self: Path, target: object) -> None:
            raise OSError("injected publication failure")

        monkeypatch.setattr(Path, "replace", raise_on_replace)
        with pytest.raises(OSError, match="injected publication failure"):
            write_kinship_matrix(self._make_kinship(n=9), tmp_path / "kinship.cXX.txt")

        assert npy_path.read_bytes() == old_bytes
        leftovers = [p for p in tmp_path.iterdir() if p != npy_path]
        assert not leftovers, f"Temp artifacts not cleaned up: {leftovers}"

    def test_kinship_autodetect_prefers_npy(self, tmp_path):
        """read_kinship_matrix prefers .npy over .txt when both exist."""
        import time

        from jamma.kinship.io import read_kinship_matrix

        K = self._make_kinship(n=5)
        txt_path = tmp_path / "test.cXX.txt"
        npy_path = tmp_path / "test.cXX.npy"

        # Write text first
        write_kinship_matrix(K, txt_path, legacy_text=True)

        # Tamper with text to detect which format is loaded
        K_bad = K * 999.0
        time.sleep(0.05)  # ensure distinct mtime
        np.savetxt(txt_path, K_bad, fmt="%.10g", delimiter="\t")

        # Write .npy AFTER tampering so it's newer
        time.sleep(0.05)
        write_kinship_matrix(K, txt_path)  # writes .npy sibling
        assert npy_path.exists()

        # .npy is newer → autodetect should prefer it
        K_read = read_kinship_matrix(txt_path)
        np.testing.assert_array_equal(K_read, K)

    def test_kinship_text_fallback(self, tmp_path):
        """read_kinship_matrix falls back to .txt when no .npy exists."""
        from jamma.kinship.io import read_kinship_matrix

        K = self._make_kinship(n=5)
        txt_path = tmp_path / "test.cXX.txt"
        write_kinship_matrix(K, txt_path, legacy_text=True)

        # Ensure no .npy exists
        npy_path = tmp_path / "test.cXX.npy"
        npy_path.unlink(missing_ok=True)

        K_read = read_kinship_matrix(txt_path)
        np.testing.assert_allclose(K_read, K, rtol=1e-9)

    def test_write_kinship_legacy_text(self, tmp_path):
        """legacy_text=True writes .txt file (GEMMA-compatible)."""
        K = self._make_kinship(n=4)
        txt_path = tmp_path / "test.cXX.txt"
        write_kinship_matrix(K, txt_path, legacy_text=True)

        assert txt_path.exists(), ".txt file should be written with legacy_text=True"
        # Should be tab-separated text
        content = txt_path.read_text()
        assert "\t" in content

    def test_write_kinship_default_no_txt(self, tmp_path):
        """write_kinship_matrix default (binary) writes .npy, not .txt."""
        K = self._make_kinship(n=4)
        txt_path = tmp_path / "test.cXX.txt"
        write_kinship_matrix(K, txt_path)

        npy_path = tmp_path / "test.cXX.npy"
        assert npy_path.exists(), ".npy should be written"
        assert not txt_path.exists(), (
            ".txt should NOT be written in default binary mode"
        )

    def test_read_npy_path_directly(self, tmp_path):
        """read_kinship_matrix accepts .npy path directly."""
        from jamma.kinship.io import read_kinship_matrix

        K = self._make_kinship(n=6)
        txt_path = tmp_path / "test.cXX.txt"
        write_kinship_matrix(K, txt_path)  # writes .npy

        npy_path = tmp_path / "test.cXX.npy"
        K_loaded = read_kinship_matrix(npy_path)
        np.testing.assert_array_equal(K, K_loaded)

    def test_write_kinship_c_contiguous_assertion(self, tmp_path):
        """write_kinship_matrix raises ValueError for non-C-contiguous binary writes."""
        K = self._make_kinship(n=5)
        # Make Fortran-contiguous
        K_f = np.asfortranarray(K)
        assert K_f.flags["F_CONTIGUOUS"]
        assert not K_f.flags["C_CONTIGUOUS"]

        txt_path = tmp_path / "test.cXX.txt"
        # Binary write with F-contiguous should raise ValueError
        with pytest.raises(ValueError, match="C-contiguous"):
            write_kinship_matrix(K_f, txt_path)


@pytest.mark.tier1
class TestCLIIntegration:
    """Tests for CLI gk command integration."""

    def test_cli_gk_creates_kinship_file(self, runner, tmp_path, example_plink_path):
        """Test that gk command creates kinship file (binary .npy by default)."""
        result = runner.invoke(
            main,
            [
                "-outdir",
                str(tmp_path),
                "-o",
                "test",
                "-gk",
                "1",
                "-bfile",
                str(example_plink_path),
            ],
        )

        assert result.exit_code == 0, f"CLI failed: {result.stdout}"
        kinship_file = tmp_path / "test.cXX.npy"
        assert kinship_file.exists(), "Kinship file not created"

    def test_cli_gk_creates_log_file(self, runner, tmp_path, example_plink_path):
        """Test that gk command creates log file."""
        result = runner.invoke(
            main,
            [
                "-outdir",
                str(tmp_path),
                "-o",
                "test",
                "-gk",
                "1",
                "-bfile",
                str(example_plink_path),
            ],
        )

        assert result.exit_code == 0, f"CLI failed: {result.stdout}"
        log_file = tmp_path / "test.log.txt"
        assert log_file.exists(), "Log file not created"

    def test_cli_gk_kinship_file_format(self, runner, tmp_path, example_plink_path):
        """Test that kinship binary file has correct shape (100x100)."""
        result = runner.invoke(
            main,
            [
                "-outdir",
                str(tmp_path),
                "-o",
                "test",
                "-gk",
                "1",
                "-bfile",
                str(example_plink_path),
            ],
        )

        assert result.exit_code == 0
        kinship_file = tmp_path / "test.cXX.npy"

        # Check file exists and has correct shape
        assert kinship_file.exists(), "Binary kinship file not created"
        K = np.load(kinship_file)
        assert K.shape == (100, 100), f"Expected (100, 100) shape, got {K.shape}"

    def test_cli_gk_log_contains_kinship_file(
        self, runner, tmp_path, example_plink_path
    ):
        """Test that log file mentions kinship output."""
        result = runner.invoke(
            main,
            [
                "-outdir",
                str(tmp_path),
                "-o",
                "test",
                "-gk",
                "1",
                "-bfile",
                str(example_plink_path),
            ],
        )

        assert result.exit_code == 0
        log_file = tmp_path / "test.log.txt"
        log_content = log_file.read_text()

        # Log should contain kinship file path
        assert "kinship_file" in log_content

    def test_cli_gk_invalid_bfile(self, runner, tmp_path):
        """Test error handling for non-existent PLINK file."""
        result = runner.invoke(
            main,
            [
                "-outdir",
                str(tmp_path),
                "-o",
                "test",
                "-gk",
                "1",
                "-bfile",
                str(tmp_path / "nonexistent"),
            ],
        )

        assert result.exit_code != 0

    def test_cli_gk_output_shows_timing(self, runner, tmp_path, example_plink_path):
        """Test that CLI output shows timing information."""
        result = runner.invoke(
            main,
            [
                "-outdir",
                str(tmp_path),
                "-o",
                "test",
                "-gk",
                "1",
                "-bfile",
                str(example_plink_path),
            ],
        )

        assert result.exit_code == 0
        assert "computed in" in result.stdout.lower()


@pytest.mark.tier0
class TestKinshipSidecarRecovery:
    """A text kinship file's .npy sidecar is a cache, never the source of truth."""

    @staticmethod
    def _write_text_kinship(tmp_path):
        K = np.array([[1.0, 0.25, 0.1], [0.25, 1.0, 0.3], [0.1, 0.3, 1.0]])
        txt_path = tmp_path / "test.cXX.txt"
        write_kinship_matrix(K, txt_path, legacy_text=True)
        return K, txt_path

    def test_truncated_sidecar_falls_back_to_text(self, tmp_path):
        """A truncated sidecar newer than the text is dropped and the text re-parsed."""
        K, txt_path = self._write_text_kinship(tmp_path)
        npy_path = txt_path.with_suffix(".npy")
        np.save(npy_path, K)
        full = npy_path.read_bytes()
        npy_path.write_bytes(full[: len(full) // 2])
        os.utime(npy_path, None)
        assert npy_cache_valid(txt_path, npy_path)

        K_loaded = read_kinship_matrix(txt_path)

        np.testing.assert_array_equal(K_loaded, K)
        assert K_loaded.flags.writeable
        assert not npy_path.exists() or npy_path.read_bytes() != full[: len(full) // 2]

    def test_unreadable_binary_kinship_is_kept(self, tmp_path):
        """A read error is not corruption: the only copy must survive it.

        A binary run writes ``X.cXX.npy`` alone, and a text-path read treats
        it as the sidecar. Deleting it on a permission error loses the matrix.
        """
        K = np.array([[1.0, 0.25], [0.25, 1.0]])
        npy_path = tmp_path / "result.cXX.npy"
        write_kinship_matrix(K, npy_path)
        npy_path.chmod(0)
        try:
            with pytest.raises(OSError):
                read_kinship_matrix(tmp_path / "result.cXX.txt")
        finally:
            npy_path.chmod(0o644)

        np.testing.assert_array_equal(np.load(npy_path), K)

    def test_text_rewritten_during_parse_leaves_no_stale_sidecar(self, tmp_path):
        """A sidecar parsed from v1 must not outlive a v2 published mid-parse."""
        from jamma.utils.npy_cache import read_array_artifact

        K1 = np.array([[1.0, 0.5], [0.5, 1.0]])
        K2 = 2 * K1
        txt_path = tmp_path / "result.cXX.txt"
        write_kinship_matrix(K1, txt_path, legacy_text=True)

        def parse_then_rewrite(path):
            parsed = np.loadtxt(path)
            write_kinship_matrix(K2, txt_path, legacy_text=True)
            return parsed

        first = read_array_artifact(
            txt_path,
            what="kinship",
            parse_text=parse_then_rewrite,
            check=lambda a, p: a,
        )

        np.testing.assert_array_equal(first, K1)
        np.testing.assert_array_equal(read_kinship_matrix(txt_path), K2)

    def test_sidecar_of_a_replaced_text_is_stale_however_late_it_lands(self, tmp_path):
        """A sidecar carries its source text's mtime, not its own write time.

        A reader can publish a v1 sidecar after v2 replaced the text; the stamp
        still dates it to v1, so the next read parses v2.
        """
        from jamma.utils.npy_cache import write_npy_cache

        K1 = np.array([[1.0, 0.5], [0.5, 1.0]])
        txt_path = tmp_path / "result.cXX.txt"
        write_kinship_matrix(K1, txt_path, legacy_text=True)
        v1_mtime_ns = txt_path.stat().st_mtime_ns
        os.utime(txt_path, ns=(v1_mtime_ns, v1_mtime_ns - 10**9))
        write_kinship_matrix(2 * K1, txt_path, legacy_text=True)

        write_npy_cache(
            K1, txt_path.with_suffix(".npy"), source_mtime_ns=v1_mtime_ns - 10**9
        )

        assert not npy_cache_valid(txt_path, txt_path.with_suffix(".npy"))
        np.testing.assert_array_equal(read_kinship_matrix(txt_path), 2 * K1)

    def test_text_parse_writes_sidecar(self, tmp_path):
        """Parsing the text leaves a valid .npy sidecar for the next read."""
        K, txt_path = self._write_text_kinship(tmp_path)
        npy_path = txt_path.with_suffix(".npy")
        assert not npy_path.exists()

        read_kinship_matrix(txt_path)

        assert npy_cache_valid(txt_path, npy_path)
        np.testing.assert_array_equal(np.load(npy_path), K)


@pytest.mark.tier0
@pytest.mark.parametrize(("dtype", "order"), [("f8", "F"), ("f4", "C")])
def test_kinship_read_provides_solver_buffer(tmp_path, dtype, order):
    path = tmp_path / "input.npy"
    original = np.array([[1, 0.25], [0.25, 2]], dtype=dtype, order=order)
    np.save(path, original)
    matrix = read_kinship_matrix(path)
    assert matrix.flags.c_contiguous
    assert matrix.flags.writeable
    assert matrix.dtype == np.float64
    np.testing.assert_array_equal(matrix, original)
    matrix[:] = 0
    np.testing.assert_array_equal(np.load(path), original)


@pytest.mark.tier0
def test_kinship_read_checks_symmetry_with_bounded_scratch(tmp_path):
    import tracemalloc

    matrix = np.eye(2048)
    path = tmp_path / "matrix.npy"
    np.save(path, matrix)
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        loaded = read_kinship_matrix(path)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    assert peak < matrix.nbytes * 1.25
    np.testing.assert_array_equal(loaded, matrix)
    matrix[-1, 0] = 0.1
    np.save(path, matrix)
    with pytest.raises(ValueError, match="symmetric"):
        read_kinship_matrix(path)


@pytest.mark.tier0
def test_kinship_read_rejects_symmetric_inf(tmp_path):
    from jamma.kinship.io import read_kinship_matrix

    K = np.array([[np.inf, 0.0], [0.0, 1.0]])
    path = tmp_path / "inf.npy"
    np.save(path, K)
    with pytest.raises(ValueError, match="non-finite"):
        read_kinship_matrix(path)


@pytest.mark.tier0
def test_sidecar_paths_do_not_collide_for_custom_suffixes_or_repointed_symlinks(
    tmp_path,
):
    import os

    from jamma.kinship.io import read_kinship_matrix, write_kinship_matrix

    K1 = np.array([[1.0, 0.2], [0.2, 1.0]])
    K2 = np.array([[2.0, 0.4], [0.4, 2.0]])
    p1 = tmp_path / "study.gk1"
    p2 = tmp_path / "study.gk2"
    write_kinship_matrix(K1, p1, legacy_text=True)
    write_kinship_matrix(K2, p2, legacy_text=True)

    np.testing.assert_allclose(read_kinship_matrix(p1), K1)
    np.testing.assert_allclose(read_kinship_matrix(p2), K2)
    np.testing.assert_allclose(read_kinship_matrix(p1), K1)

    # Repointing a symlink to an older target file must invalidate its sidecar
    old_target = tmp_path / "old_target.txt"
    new_target = tmp_path / "new_target.txt"
    write_kinship_matrix(K2, old_target, legacy_text=True)
    old_mtime = old_target.stat().st_mtime_ns - 10**10
    os.utime(old_target, ns=(old_mtime, old_mtime))
    write_kinship_matrix(K1, new_target, legacy_text=True)

    link = tmp_path / "active.cXX.txt"
    link.symlink_to(new_target)
    np.testing.assert_allclose(read_kinship_matrix(link), K1)

    link.unlink()
    link.symlink_to(old_target)
    np.testing.assert_allclose(read_kinship_matrix(link), K2)


@pytest.mark.tier0
def test_constant_fractional_dosage_standardizes_to_zero():
    from jamma.kinship.accumulation import validate_valid_indices
    from jamma.kinship.missing import impute_center_and_standardize

    X = np.full((20, 1), 11.0 / 255.0, dtype=np.float64)
    Z = impute_center_and_standardize(X)
    np.testing.assert_array_equal(Z, np.zeros_like(X))

    with pytest.raises(ValueError, match="1-D integer"):
        validate_valid_indices(np.array([0.0, 1.0]), 5)


@pytest.mark.tier0
@pytest.mark.parametrize("second_suffix", [".gk2", ".gk1.txt"])
def test_custom_binary_kinship_names_round_trip_independently(tmp_path, second_suffix):
    from jamma.kinship.io import read_kinship_matrix, write_kinship_matrix

    a, b = tmp_path / "study.gk1", tmp_path / f"study{second_suffix}"
    assert write_kinship_matrix(np.eye(2), a) != write_kinship_matrix(2 * np.eye(2), b)
    np.testing.assert_array_equal(read_kinship_matrix(a), np.eye(2))
    np.testing.assert_array_equal(read_kinship_matrix(b), 2 * np.eye(2))


@pytest.mark.tier0
def test_custom_text_kinships_with_common_stem_have_independent_caches(tmp_path):
    older, newer = tmp_path / "study.kin", tmp_path / "study.kin.txt"
    np.savetxt(older, np.eye(2))
    np.savetxt(newer, 2 * np.eye(2))
    os.utime(older, (1000, 1000))
    os.utime(newer, (2000, 2000))
    np.testing.assert_array_equal(read_kinship_matrix(newer), 2 * np.eye(2))
    np.testing.assert_array_equal(read_kinship_matrix(older), np.eye(2))


@pytest.mark.tier0
def test_custom_binary_kinship_reads_legacy_filename(tmp_path):
    matrix = np.eye(2)
    np.save(tmp_path / "study.npy", matrix)
    records: list[str] = []
    handler_id = logger.add(lambda m: records.append(str(m)), level="WARNING")
    try:
        result = read_kinship_matrix(tmp_path / "study.gk1")
    finally:
        logger.remove(handler_id)
    np.testing.assert_array_equal(result, matrix)
    # The legacy name is shared by every custom suffix, so the fallback must
    # say which file it substituted.
    assert any(str(tmp_path / "study.npy") in r for r in records), records


@pytest.mark.tier0
def test_newer_legacy_custom_binary_precedes_its_old_text(tmp_path):
    path = tmp_path / "study.kin"
    np.savetxt(path, np.eye(2))
    os.utime(path, (1000, 1000))
    np.save(tmp_path / "study.kin.npy", 2 * np.eye(2))
    np.testing.assert_array_equal(read_kinship_matrix(path), 2 * np.eye(2))


@pytest.mark.tier0
def test_loco_chromosome_label_keeps_its_canonical_binary_name(tmp_path):
    matrix = np.eye(2)
    paths = write_loco_kinship_matrices([("scaffold.array", matrix)], tmp_path)
    assert paths == [tmp_path / "result.loco.cXX.chrscaffold.array.npy"]
    np.testing.assert_array_equal(read_kinship_matrix(paths[0]), matrix)


@pytest.mark.tier0
def test_colliding_old_cache_is_not_used_for_two_text_sources(tmp_path):
    older, newer = tmp_path / "study.kin", tmp_path / "study.kin.txt"
    for source, value, timestamp in [(older, 1, 1000), (newer, 2, 2000)]:
        np.savetxt(source, value * np.eye(2))
        os.utime(source, (timestamp, timestamp))
    old_cache = tmp_path / "study.kin.npy"
    np.save(old_cache, 2 * np.eye(2))
    os.utime(old_cache, (2000, 2000))
    np.testing.assert_array_equal(read_kinship_matrix(older), np.eye(2))
    np.testing.assert_array_equal(read_kinship_matrix(newer), 2 * np.eye(2))


@pytest.mark.tier0
def test_ambiguous_legacy_binary_names_the_explicit_input(tmp_path):
    for name in ("study.kin", "study.kin.txt"):
        source = tmp_path / name
        np.savetxt(source, np.eye(2))
        os.utime(source, (1000, 1000))
    binary = tmp_path / "study.kin.npy"
    np.save(binary, 2 * np.eye(2))
    with pytest.raises(ValueError, match="Ambiguous legacy binary"):
        read_kinship_matrix(tmp_path / "study.kin")
    np.testing.assert_array_equal(read_kinship_matrix(binary), 2 * np.eye(2))


@pytest.mark.tier0
def test_empty_sidecar_load_recovers(tmp_path):
    from jamma.utils.npy_cache import load_npy_cache

    sidecar = tmp_path / "study.gk1.npy"
    sidecar.touch()
    assert load_npy_cache(sidecar) is None


@pytest.mark.tier0
def test_center_readonly_integer_genotypes():
    from jamma.kinship.missing import impute_and_center

    x = np.array([[0, 1], [2, 1]], dtype=np.int8)
    x.flags.writeable = False
    np.testing.assert_array_equal(impute_and_center(x), [[-1.0, 0.0], [1.0, 0.0]])


@pytest.mark.tier0
def test_center_array_like_leaves_writable_source_unchanged():
    from jamma.kinship.missing import impute_and_center

    x = np.array([[0.0, 1.0], [2.0, 1.0]])
    result = impute_and_center(x.data)
    np.testing.assert_array_equal(result, [[-1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_array_equal(x, [[0.0, 1.0], [2.0, 1.0]])
