"""Tests for PLINK dimension and genotype value validation."""

from __future__ import annotations

import shutil
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from bed_reader import to_bed

from jamma.genotype.dataset import GenotypeDataset
from jamma.io.phenotype import phenotype_file_column, read_phenotype_table
from jamma.io.plink import (
    _count_lines_fast,
    validate_genotype_values,
    validate_plink_dimensions,
)
from tests.fixture_paths import SYNTHETIC

pytestmark = pytest.mark.tier0

BFILE = SYNTHETIC.bfile


class TestValidatePlinkDimensions:
    """Tests for validate_plink_dimensions."""

    def test_valid_dimensions(self) -> None:
        """Valid PLINK files pass dimension check without raising."""
        validate_plink_dimensions(BFILE)  # Should not raise

    def test_truncated_bed(self, tmp_path: Path) -> None:
        """Truncated .bed file raises ValueError with dimension mismatch message."""
        # Copy all three PLINK files
        for ext in (".bed", ".bim", ".fam"):
            shutil.copy(SYNTHETIC.dir / f"test{ext}", tmp_path / f"test{ext}")

        # Truncate the .bed file by 10 bytes
        bed_path = tmp_path / "test.bed"
        original_size = bed_path.stat().st_size
        with open(bed_path, "r+b") as f:
            f.truncate(original_size - 10)

        with pytest.raises(ValueError, match="dimension mismatch"):
            validate_plink_dimensions(tmp_path / "test")

    def test_missing_files(self, tmp_path: Path) -> None:
        """Non-existent PLINK prefix raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            validate_plink_dimensions(tmp_path / "nonexistent")

    def test_individual_major_round_trip(self, tmp_path: Path) -> None:
        # Five samples and three variants have different byte counts in the two layouts.
        values = np.arange(15, dtype=np.float64).reshape(5, 3) % 3
        prefix = tmp_path / "study"
        bed = prefix.with_suffix(".bed")
        to_bed(bed, values, major="individual")
        dataset = GenotypeDataset.open_plink(prefix)
        np.testing.assert_array_equal(
            np.column_stack([b.dosages() for b in dataset.blocks(2)]), values
        )
        bed.write_bytes(bed.read_bytes()[:-1])
        with pytest.raises(ValueError, match="dimension mismatch"):
            validate_plink_dimensions(prefix)

    @pytest.mark.parametrize("header", [b"\x6c\x1b", b"\x00\x1b\x00", b"\x6c\x1b\x02"])
    def test_rejects_invalid_bed_header(self, tmp_path: Path, header: bytes) -> None:
        prefix = tmp_path / "study"
        prefix.with_suffix(".fam").write_text("F I 0 0 0 1\n")
        prefix.with_suffix(".bim").touch()
        prefix.with_suffix(".bed").write_bytes(header)
        with pytest.raises(ValueError, match=r"header|invalid layout"):
            validate_plink_dimensions(prefix)


class TestValidateGenotypeValues:
    """Tests for validate_genotype_values."""

    def test_all_valid(self) -> None:
        """Chunk with only 0, 1, 2, NaN returns 0 unexpected values."""
        chunk = np.array(
            [[0.0, 1.0, 2.0, np.nan], [2.0, 0.0, 1.0, np.nan]], dtype=np.float32
        )
        assert validate_genotype_values(chunk) == 0

    def test_with_unexpected(self) -> None:
        """Chunk with values outside {0, 1, 2, NaN} returns correct count."""
        chunk = np.array([[0.0, 3.0, 1.0], [2.0, -1.0, 0.0]], dtype=np.float32)
        assert validate_genotype_values(chunk) == 2

    def test_all_nan(self) -> None:
        """All-NaN chunk returns 0 unexpected values."""
        chunk = np.full((3, 4), np.nan, dtype=np.float32)
        assert validate_genotype_values(chunk) == 0

    def test_single_unexpected_value(self) -> None:
        """Chunk with exactly one unexpected value returns 1."""
        chunk = np.array([[0.0, 1.0, 2.0], [np.nan, 3.5, 1.0]], dtype=np.float32)
        assert validate_genotype_values(chunk) == 1

    def test_boundary_values_valid(self) -> None:
        """Values 0.0, 1.0, 2.0 are all valid; 0.5, 1.5, 2.5 are not."""
        chunk_valid = np.array([[0.0, 1.0, 2.0]], dtype=np.float32)
        assert validate_genotype_values(chunk_valid) == 0

        chunk_invalid = np.array([[0.5, 1.5, 2.5]], dtype=np.float32)
        assert validate_genotype_values(chunk_invalid) == 3


class TestCountLinesFast:
    """Tests for binary line counting."""

    def test_count_matches_text_mode(self, tmp_path: Path) -> None:
        """Binary count matches text-mode sum(1 for _ in f)."""
        content = "line1\nline2\nline3\n"
        path = tmp_path / "test.txt"
        path.write_text(content)

        expected = 3  # 3 newline characters
        assert _count_lines_fast(path) == expected

        # Cross-check with text-mode
        with open(path) as f:
            text_count = sum(1 for _ in f)
        assert _count_lines_fast(path) == text_count

    def test_count_empty_file(self, tmp_path: Path) -> None:
        """Empty file has 0 lines."""
        path = tmp_path / "empty.txt"
        path.write_text("")
        assert _count_lines_fast(path) == 0

    def test_count_no_trailing_newline(self, tmp_path: Path) -> None:
        """File without trailing newline still counts all logical lines."""
        content = "line1\nline2\nline3"  # no trailing newline: 3 logical lines
        path = tmp_path / "test.txt"
        path.write_text(content)
        assert _count_lines_fast(path) == 3

    def test_count_single_line_no_newline(self, tmp_path: Path) -> None:
        """Single line without any newline returns 1."""
        path = tmp_path / "test.txt"
        path.write_text("hello")
        assert _count_lines_fast(path) == 1

    def test_count_single_line_with_newline(self, tmp_path: Path) -> None:
        """Single line file with trailing newline."""
        path = tmp_path / "test.txt"
        path.write_text("single\n")
        assert _count_lines_fast(path) == 1

    def test_count_large_file_chunked(self, tmp_path: Path) -> None:
        """Large file counted correctly across chunk boundaries."""
        # Create file larger than default chunk_size to test multi-chunk path
        lines = [f"chr1\trs{i}\t0\t{i * 1000}\tA\tG" for i in range(10_000)]
        content = "\n".join(lines) + "\n"
        path = tmp_path / "large.bim"
        path.write_text(content)

        # Use small chunk_size to force multiple reads
        assert _count_lines_fast(path, chunk_size=1024) == 10_000

    def test_count_lines_fast_crlf(self, tmp_path: Path) -> None:
        """CRLF (\\r\\n) line endings are counted as one line each.

        Windows-style line endings contain one \\n per line, so the binary
        \\n counter treats each CRLF pair as a single line terminator.
        """
        content = "line1\r\nline2\r\nline3\r\n"
        path = tmp_path / "crlf.txt"
        path.write_bytes(content.encode("ascii"))
        assert _count_lines_fast(path) == 3

    def test_count_lines_fast_mixed_endings(self, tmp_path: Path) -> None:
        """Mixed LF and CRLF line endings are each counted as one line.

        Each line terminator (\\n or \\r\\n) contains exactly one \\n byte,
        so the binary counter produces the correct logical line count.
        """
        content = "line1\nline2\r\nline3\n"
        path = tmp_path / "mixed.txt"
        path.write_bytes(content.encode("ascii"))
        assert _count_lines_fast(path) == 3


class TestPlinkEdgeCaseRegressions:
    """Regressions for PLINK parsing, column bounds, and metadata invariants."""

    def test_exact_decimal_bim_positions(self, tmp_path: Path) -> None:
        prefix = tmp_path / "study"
        prefix.with_suffix(".bed").write_bytes(b"\x6c\x1b\x01" + bytes(3))
        prefix.with_suffix(".fam").write_text("F I 0 0 0 1\n")
        bim = prefix.with_suffix(".bim")
        bim.write_text(
            "1 rs1 0 123.0 A G\n1 rs2 0 1.2e3 C G\n1 rs3 0 9007199254740993.0 A C\n"
        )
        np.testing.assert_array_equal(
            GenotypeDataset.open_plink(prefix).variants.pos,
            [123, 1200, 9007199254740993],
        )
        for bad in ("123.5", "9007199254740993.1", "9223372036854775808", "nan"):
            bim.write_text(f"1 rs1 0 {bad} A G\n1 rs2 0 0 C G\n1 rs3 0 0 A C\n")
            with pytest.raises(ValueError):
                GenotypeDataset.open_plink(prefix)

    def test_sample_metadata_memory_independent_of_phenotype_count(self, tmp_path):
        n_samples, n_traits = 256, 512
        value = "1.000000000000001"
        prefix = tmp_path / "study"
        prefix.with_suffix(".bed").write_bytes(b"\x6c\x1b\x01" + bytes(n_samples // 4))
        prefix.with_suffix(".bim").write_text("1 rs1 0 1 A G\n")
        traits = " ".join([value] * n_traits)
        with prefix.with_suffix(".fam").open("w") as fam:
            for i in range(n_samples):
                fam.write(f"F I#{i} 0 0 0 {traits}\n")
        tracemalloc.start()
        try:
            dataset = GenotypeDataset.open_plink(prefix)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert dataset.samples.iid[-1] == "I#255"
        # Materialising even one fixed-width Unicode copy would exceed this bound.
        assert peak < n_samples * n_traits * len(value) * 4

    @pytest.mark.parametrize("second", ["F2 I2 0 0", "F2 I2 0 0 0 1 2"])
    def test_sample_metadata_rejects_inconsistent_fam_width(self, tmp_path, second):
        prefix = tmp_path / "study"
        prefix.with_suffix(".bed").write_bytes(b"\x6c\x1b\x01\x00")
        prefix.with_suffix(".bim").write_text("1 rs1 0 1 A G\n")
        prefix.with_suffix(".fam").write_text(f"F1 I1 0 0 0 1\n{second}\n")
        with pytest.raises(ValueError, match="column"):
            GenotypeDataset.open_plink(prefix)

    def test_external_phenotype_comments(self, tmp_path):
        path = tmp_path / "traits.txt"
        path.write_text("# trait columns\n1.0 NA # first sample\n2.0 3.0\n")
        table = read_phenotype_table(path)
        np.testing.assert_array_equal(phenotype_file_column(table, 1), [1.0, 2.0])
        np.testing.assert_array_equal(phenotype_file_column(table, 2), [np.nan, 3.0])

    def test_open_plink_handles_hash_and_missing_trailing_newline(
        self, tmp_path: Path
    ) -> None:
        """IDs containing '#' and files without trailing newlines parse cleanly."""
        from jamma.io.plink import read_fam_phenotypes

        prefix = tmp_path / "hash_nonl"
        prefix.with_suffix(".bed").write_bytes(b"\x6c\x1b\x01\x00\xff")
        prefix.with_suffix(".fam").write_text("F#1 I#1 0 0 1 1.5\nF2 I2 0 0 2 2.5")
        prefix.with_suffix(".bim").write_text("1 rs#1 0 100 A G\n1 rs2 0 200 C T")

        ds = GenotypeDataset.open_plink(prefix)
        assert list(ds.samples.fid) == ["F#1", "F2"]
        assert list(ds.samples.iid) == ["I#1", "I2"]
        assert list(ds.variants.rs) == ["rs#1", "rs2"]

        pheno = read_fam_phenotypes(prefix.with_suffix(".fam"))
        np.testing.assert_allclose(pheno, [1.5, 2.5])

        blocks = list(ds.blocks(2))
        assert len(blocks) == 1
        assert blocks[0].dosages().shape == (2, 2)

    def test_open_plink_rejects_blank_lines_in_fam_and_bim(
        self, tmp_path: Path
    ) -> None:
        """Blank lines in .fam or .bim raise ValueError instead of shifting rows."""
        prefix = tmp_path / "blank_fam"
        prefix.with_suffix(".bed").write_bytes(b"\x6c\x1b\x01\x00")
        prefix.with_suffix(".fam").write_text("F1 I1 0 0 1 1.0\n\n")
        prefix.with_suffix(".bim").write_text("1 rs1 0 100 A G\n")

        with pytest.raises(ValueError, match="blank line"):
            GenotypeDataset.open_plink(prefix)

    def test_open_plink_rejects_zero_samples(self, tmp_path: Path) -> None:
        """Empty .fam (0 samples) raises ValueError."""
        prefix = tmp_path / "empty_fam"
        prefix.with_suffix(".bed").write_bytes(b"\x6c\x1b\x01")
        prefix.with_suffix(".fam").write_text("")
        prefix.with_suffix(".bim").write_text("")

        with pytest.raises(ValueError, match=r"no samples|empty"):
            GenotypeDataset.open_plink(prefix)

    def test_phenotype_column_below_one_rejected(self) -> None:
        """Column <= 0 raises ValueError in both .fam and -p column selectors."""
        from jamma.io.plink import parse_fam_phenotype_column

        fam_data = np.array([["F1", "I1", "0", "0", "1", "2.5"]])
        with pytest.raises(ValueError, match=">= 1"):
            parse_fam_phenotype_column(fam_data, 0)

        table = np.array([["1.0", "2.0"]])
        with pytest.raises(ValueError, match=">= 1"):
            phenotype_file_column(table, 0)

    def test_snp_meta_normalizes_dtypes_including_empty(self) -> None:
        """SnpMeta normalizes string/int64 arrays and empty from_dicts()."""
        from jamma.genotype.variants import SnpMeta

        empty = SnpMeta.from_dicts([])
        assert empty.chr.dtype.kind == "U"
        assert empty.rs.dtype.kind == "U"
        assert empty.pos.dtype == np.int64
        assert empty.a1.dtype.kind == "U"
        assert empty.a0.dtype.kind == "U"

        from_lists = SnpMeta(["1"], ["rs1"], [100], ["A"], ["G"])  # type: ignore[arg-type]
        assert isinstance(from_lists.rs, np.ndarray)
        assert from_lists.pos.dtype == np.int64

    def test_dataset_blocks_rejects_wrong_reader_shape(self) -> None:
        """GenotypeDataset.blocks rejects a reader block with mismatched shape."""
        from jamma.genotype.dataset import (
            GenotypeEncoding,
            SampleTable,
        )
        from jamma.genotype.variants import SnpMeta

        class _BadShapeReader:
            def read(self, columns, block_size, *, stats_only, info_rows=None):
                yield np.zeros((3, len(columns)), dtype=np.float64)

            def fingerprint(self):
                return {}

        ds = GenotypeDataset(
            _BadShapeReader(),  # type: ignore[arg-type]
            GenotypeEncoding.HARD_CALLS,
            SampleTable(fid=np.array(["1", "2"]), iid=np.array(["1", "2"])),
            SnpMeta.from_dicts(
                [{"chr": "1", "rs": "rs1", "pos": 100, "a1": "A", "a0": "G"}]
            ),
        )
        with pytest.raises(ValueError, match="shape"):
            list(ds.blocks(1))
