"""Direct unit tests for the extracted PipelineRunner helpers.

Covers the helpers extracted out of ``_run_inner``:

- ``pipeline_memory.memory_preflight`` (streaming / batch / batch-with-budget /
  insufficient)
- ``pipeline_samples.load_analysed_samples`` (happy, disjoint, shrink-warning,
  unreadable .fam, covariate row count, appended intercept)
- the LOCO branch of ``run`` (delegation contract: LmmRunResult fields map to
  PipelineResult fields, only lmm_s is timed, config and errors pass through).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pytest

import jamma.pipeline as pipeline_mod
from jamma.core import memory
from jamma.genotype.dataset import GenotypeEncoding
from jamma.lmm.association_plan import plan_association
from jamma.lmm.schema import LmmConfig, LmmRunResult
from jamma.pipeline import PipelineConfig, PipelineResult, PipelineRunner
from jamma.pipeline_samples import load_analysed_samples
from tests.fixture_paths import LOCO
from tests.support import preflight, require_fixture

if TYPE_CHECKING:
    from collections.abc import Callable

    from jamma.lmm.assoc_output import AssocResult
    from jamma.lmm.loco import LocoRun

pytestmark = pytest.mark.tier0


def _association_plan(
    mode: Literal["batch", "streaming"],
    *,
    n_valid: int,
    n_snps: int,
    n_cvt: int,
    mem_budget: float | None = None,
):
    return plan_association(
        n_valid,
        n_snps,
        config=LmmConfig(mem_budget=mem_budget),
        backend="numpy-streaming" if mode == "streaming" else "numpy",
        n_cvt=n_cvt,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )


def _make_runner(tmp_path: Path, **overrides) -> PipelineRunner:
    """Construct a PipelineRunner with a dummy bfile and any config overrides."""
    bfile = tmp_path / "dummy"
    overrides.setdefault("check_memory", False)
    config = PipelineConfig(bfile=bfile, **overrides)
    return PipelineRunner(config)


class TestMemoryPreflightStreaming:
    """Streaming mode prices the plan's own geometry and passes the gate."""

    def test_prices_streaming_geometry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The quote carries the chunk the engine will size and the
        driver-aware eigendecomposition figure, and the gate passes."""
        monkeypatch.setattr(memory, "available_ram_gb", lambda: 64.0)
        runner = _make_runner(tmp_path, check_memory=True)
        plan = _association_plan("streaming", n_valid=1000, n_snps=50_000, n_cvt=3)

        eigen = preflight(runner.config, plan)

        assert eigen is not None
        assert eigen.required_gb > 0
        quote = plan.price(eigen=eigen)
        assert quote.compute_chunk_size >= 100
        assert memory.fits(quote.total_peak_gb, 64.0)

    def test_streaming_check_memory_false_logs_skip(self, tmp_path: Path) -> None:
        """Streaming path with check_memory=False must log the skip with the
        runner label so the log stream shows why no preflight ran.
        Paired with the batch counterpart in TestMemoryPreflightBatch.
        """
        from loguru import logger

        runner = _make_runner(tmp_path, check_memory=False)
        plan = _association_plan("streaming", n_valid=1000, n_snps=50_000, n_cvt=3)

        records: list[str] = []
        handler_id = logger.add(lambda m: records.append(str(m)), level="INFO")
        try:
            result = preflight(runner.config, plan)
        finally:
            logger.remove(handler_id)

        assert result is None
        assert any(
            "Memory preflight skipped (numpy-streaming)" in r for r in records
        ), f"streaming skip must log the runner label; got {records!r}"


class TestMemoryPreflightBatch:
    """Batch mode paths: check_memory=False short-circuit, budget, sufficiency."""

    def test_check_memory_false_short_circuits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When check_memory=False preflight must not reprice AND the skip
        must be logged — the log is the only observable signal that the
        preflight was intentionally bypassed (closes the silent-skip
        asymmetry between batch and streaming).
        """
        from loguru import logger

        runner = _make_runner(tmp_path, check_memory=False)
        plan = _association_plan("batch", n_valid=1000, n_snps=100, n_cvt=1)
        monkeypatch.setattr(memory, "available_ram_gb", lambda: 0.001)
        records: list[str] = []
        handler_id = logger.add(lambda m: records.append(str(m)), level="INFO")
        try:
            preflight(runner.config, plan)
        finally:
            logger.remove(handler_id)

        assert any("Memory preflight skipped" in r for r in records), (
            f"batch skip must log intent; got {records!r}"
        )
        assert any("numpy" in r for r in records if "Memory preflight" in r), (
            f"batch skip log must include runner name; got {records!r}"
        )

    def test_budget_exceeded_raises_before_sufficiency_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A peak above mem_budget raises even when the machine has room.

        Ordering is load-bearing: a generous budget on a large machine must
        not mask a user-set cap.
        """
        runner = _make_runner(tmp_path, check_memory=True, mem_budget=0.001)
        monkeypatch.setattr(memory, "available_ram_gb", lambda: 128.0)
        plan = _association_plan(
            "batch", n_valid=1000, n_snps=100, n_cvt=1, mem_budget=0.001
        )

        with pytest.raises(MemoryError, match=r"exceeds .*budget \(0\.001GB\)"):
            preflight(runner.config, plan)

    def test_insufficient_memory_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runner = _make_runner(tmp_path, check_memory=True)
        plan = _association_plan("batch", n_valid=1000, n_snps=100, n_cvt=1)
        monkeypatch.setattr(memory, "available_ram_gb", lambda: 0.001)

        with pytest.raises(MemoryError, match=r"Insufficient memory"):
            preflight(runner.config, plan)

    def test_sufficient_passes_silently(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runner = _make_runner(tmp_path, check_memory=True)
        monkeypatch.setattr(memory, "available_ram_gb", lambda: 128.0)
        plan = _association_plan("batch", n_valid=1000, n_snps=100, n_cvt=1)

        preflight(runner.config, plan)


def _write_fam(path: Path, rows: list[list[str]]) -> None:
    """Write a minimal .fam-style file (space-separated)."""
    path.write_text("\n".join(" ".join(r) for r in rows) + "\n")


class TestLoadAnalysedSamples:
    """Multi-phenotype loading, covariate loading, and mask intersection."""

    def _config_with_fam(
        self,
        tmp_path: Path,
        pheno_cols: list[list[str]],
        *,
        phenotype_columns: list[int] | None = None,
        covariate_rows: list[str] | None = None,
    ) -> PipelineConfig:
        """Build a config whose .fam has FID/IID/PID/MID/SEX plus pheno cols."""
        n_samples = len(pheno_cols[0])
        rows = []
        for i in range(n_samples):
            row = [f"F{i}", f"I{i}", "0", "0", "1"] + [col[i] for col in pheno_cols]
            rows.append(row)
        bfile = tmp_path / "dummy"
        _write_fam(Path(f"{bfile}.fam"), rows)
        covariate_file = None
        if covariate_rows is not None:
            covariate_file = tmp_path / "cov.txt"
            covariate_file.write_text("\n".join(covariate_rows) + "\n")
        return PipelineConfig(
            bfile=bfile,
            check_memory=False,
            phenotype_columns=phenotype_columns or [1],
            covariate_file=covariate_file,
        )

    def test_happy_path_multi_column_intersection(self, tmp_path: Path) -> None:
        config = self._config_with_fam(
            tmp_path,
            pheno_cols=[
                ["1.0", "2.0", "3.0", "4.0"],
                ["0.5", "1.5", "2.5", "3.5"],
            ],
            phenotype_columns=[1, 2],
        )
        samples = load_analysed_samples(config, n_samples=4)
        assert samples.basis.analyzed_sample_count == 4
        assert samples.valid_mask.tolist() == [True, True, True, True]
        assert set(samples.phenotypes) == {1, 2}
        assert samples.filter_indices is None

    def test_intersection_is_elementwise_and(self, tmp_path: Path) -> None:
        config = self._config_with_fam(
            tmp_path,
            pheno_cols=[
                ["NA", "2.0", "3.0", "4.0"],
                ["0.5", "NA", "2.5", "3.5"],
            ],
            phenotype_columns=[1, 2],
        )
        samples = load_analysed_samples(config, n_samples=4)
        assert samples.valid_mask.tolist() == [False, False, True, True]
        assert samples.basis.analyzed_sample_count == 2
        assert samples.filter_indices is not None
        assert samples.filter_indices.tolist() == [2, 3]

    def test_disjoint_masks_raises_with_per_column_counts(self, tmp_path: Path) -> None:
        config = self._config_with_fam(
            tmp_path,
            pheno_cols=[
                ["1.0", "2.0", "NA", "NA"],
                ["NA", "NA", "3.0", "4.0"],
            ],
            phenotype_columns=[1, 2],
        )
        with pytest.raises(ValueError) as excinfo:
            load_analysed_samples(config, n_samples=4)
        msg = str(excinfo.value)
        assert "No samples have valid values" in msg
        assert "1: 2" in msg
        assert "2: 2" in msg

    def test_shrink_warning_when_intersection_reduces(self, tmp_path: Path) -> None:
        """When the intersection is smaller than every column, emit a warning."""
        from loguru import logger

        records: list[str] = []
        handler_id = logger.add(lambda m: records.append(str(m)), level="WARNING")
        try:
            config = self._config_with_fam(
                tmp_path,
                pheno_cols=[
                    ["1.0", "2.0", "3.0", "NA"],
                    ["NA", "1.5", "2.5", "3.5"],
                ],
                phenotype_columns=[1, 2],
            )
            samples = load_analysed_samples(config, n_samples=4)
        finally:
            logger.remove(handler_id)

        assert samples.basis.analyzed_sample_count == 2
        assert samples.valid_mask.tolist() == [False, True, True, False]
        assert any("intersection" in r for r in records), (
            f"expected intersection shrink warning, got: {records}"
        )

    def test_missing_fam_raises_with_path(self, tmp_path: Path) -> None:
        config = PipelineConfig(bfile=tmp_path / "dummy", check_memory=False)
        with pytest.raises(ValueError, match=r"Failed to read \.fam file .*dummy\.fam"):
            load_analysed_samples(config, n_samples=4)

    def test_string_bfile_reads_fam_phenotypes(self, tmp_path: Path) -> None:
        """A str ``bfile`` from a direct API caller must still find the .fam."""
        config = self._config_with_fam(
            tmp_path, pheno_cols=[["1.0", "2.0", "3.0", "4.0"]]
        )
        config = PipelineConfig(bfile=str(config.bfile), check_memory=False)  # ty: ignore[invalid-argument-type]
        samples = load_analysed_samples(config, n_samples=4)
        assert samples.phenotypes[1].tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_covariates_narrow_the_mask(self, tmp_path: Path) -> None:
        """A NaN covariate row must be excluded from the valid mask."""
        config = self._config_with_fam(
            tmp_path,
            pheno_cols=[["1.0", "2.0", "3.0", "4.0"]],
            covariate_rows=["1 0.5", "1 1.5", "1 NA", "1 3.5"],
        )
        samples = load_analysed_samples(config, n_samples=4)
        assert samples.valid_mask.tolist() == [True, True, False, True]
        assert samples.basis.analyzed_sample_count == 3
        assert samples.n_covariates == 2

    def test_covariate_row_count_mismatch_raises(self, tmp_path: Path) -> None:
        """A covariate file that does not span every sample is named as such."""
        config = self._config_with_fam(
            tmp_path,
            pheno_cols=[["1.0", "2.0", "3.0", "4.0"]],
            covariate_rows=["1 0.5", "1 1.5", "1 2.5"],
        )
        with pytest.raises(
            ValueError, match="3 rows but the genotype data has 4 samples"
        ):
            load_analysed_samples(config, n_samples=4)

    def test_intercept_appended_when_no_column_is_constant(
        self, tmp_path: Path
    ) -> None:
        """with_intercept runs after masking, so n_covariates counts the ones column."""
        config = self._config_with_fam(
            tmp_path,
            pheno_cols=[["1.0", "2.0", "3.0", "4.0"]],
            covariate_rows=["0 1", "1 3", "2 5", "3 7"],
        )
        samples = load_analysed_samples(config, n_samples=4)
        assert samples.n_covariates == 3
        assert samples.covariates is not None
        assert np.array_equal(samples.covariates[:, 2], np.ones(4))


class TestAssociateLoco:
    """Tests for the LOCO branch of ``PipelineRunner.run``.

    Each runs the pipeline over the LOCO fixture with the LOCO body stubbed,
    and asserts on the ``PipelineResult`` the branch derives from it.
    """

    @staticmethod
    def _run(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        body: Callable[[LocoRun, Path | None], LmmRunResult],
        **overrides,
    ) -> PipelineResult:
        require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
        monkeypatch.setattr(pipeline_mod, "run_loco", body)
        return PipelineRunner(
            PipelineConfig(
                bfile=LOCO.bfile,
                loco=True,
                output_dir=tmp_path,
                no_telemetry=True,
                **overrides,
            )
        ).run()

    def test_loco_result_fields_map_to_pipeline_result(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """n_tested, associations, pve, pve_se from the LOCO run reach the result."""
        phenotypes = tmp_path / "pheno.txt"
        phenotypes.write_text("NA\n" + "1.0\n2.0\n3.0\n" * 33)
        loco = LmmRunResult(
            associations=cast("list[AssocResult]", ["snp1", "snp2", "snp3"]),
            n_tested=3,
            pve=0.42,
            pve_se=0.05,
        )

        result = self._run(
            tmp_path, monkeypatch, lambda *_: loco, phenotype_file=phenotypes
        )

        assert result.n_snps_tested == 3
        assert result.associations == ["snp1", "snp2", "snp3"]
        assert result.pve_estimate == 0.42
        assert result.pve_se == 0.05
        assert result.assoc_path == tmp_path / "result.assoc.txt"
        assert result.assoc_paths == [tmp_path / "result.assoc.txt"]
        assert result.n_samples == 99

    def test_timing_has_lmm_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """LOCO owns its kinship and load, so only lmm_s is timed here."""
        loco = LmmRunResult(associations=[], n_tested=0)

        result = self._run(tmp_path, monkeypatch, lambda *_: loco)

        assert result.timing.kinship_s == 0.0
        assert result.timing.load_s == 0.0
        assert result.timing.lmm_s >= 0.0

    def test_lmm_config_handed_to_runner_is_the_shared_projection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The LOCO branch must build its LmmConfig via PipelineConfig.lmm_config().

        Regression guard for config drift. The branch once wrote the nine
        LmmConfig fields out by hand, because LOCO needs check_memory passed
        through where the batch and streaming paths force it off.

        Asserted by dataclass equality rather than field by field: a tenth
        LmmConfig field that a re-inlined literal forgot to set would take its
        default and break equality here.
        """
        captured: list[LmmConfig] = []

        def capture(run: LocoRun, _output_path: Path | None) -> LmmRunResult:
            captured.append(run.config)
            return LmmRunResult(associations=[], n_tested=0)

        fields: dict[str, Any] = {
            "maf": 0.02,
            "miss": 0.1,
            "lmm_mode": 4,
            "show_progress": False,
            "l_min": 1e-4,
            "l_max": 1e4,
            "n_grid": 17,
            "n_refine": 23,
        }
        self._run(tmp_path, monkeypatch, capture, check_memory=True, **fields)

        config = PipelineConfig(bfile=LOCO.bfile, **fields)
        assert captured == [config.lmm_config(check_memory=True)]
        assert captured[0].check_memory

    def test_propagates_loco_runner_exception(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If the LOCO body raises, the branch must propagate it."""

        def fail(*_args) -> LmmRunResult:
            raise RuntimeError("sentinel: LOCO failed")

        with pytest.raises(RuntimeError, match="sentinel: LOCO failed"):
            self._run(tmp_path, monkeypatch, fail)
