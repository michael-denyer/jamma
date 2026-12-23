"""Tests for PipelineConfig construction and validation.

Split from test_pipeline.py: these tests build a PipelineConfig or call
validate_inputs() against paths that need not exist, and never touch real
PLINK/kinship fixture data. Component-level ``run()`` tests stay in
test_pipeline.py; kinship-loading behaviour moved to test_pipeline_kinship.py.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

from jamma.core import memory
from jamma.genotype.dataset import GenotypeEncoding
from jamma.lmm.association_plan import plan_association
from jamma.lmm.schema import MIN_N_GRID
from jamma.pipeline import (
    PipelineConfig,
    PipelineResult,
    PipelineRunner,
    requested_backend,
)
from jamma.pipeline_config import PhenotypeResult
from tests.fixture_paths import SYNTHETIC
from tests.support import preflight

BFILE = SYNTHETIC.bfile


@pytest.mark.tier0
def test_data_classes_still_importable_from_jamma_pipeline():
    """The three data classes moved to ``pipeline_config`` but the old path stays.

    ``from jamma.pipeline import PipelineConfig`` is not a courtesy re-export.
    It is what ``jamma.cli`` and ``jamma.gwas`` use, and it is also the import
    the jamma-databricks notebooks use
    (``databricks_jamma_vs_gemma_numpy.py`` builds a ``PipelineConfig`` and
    hands it to ``PipelineRunner``). That consumer lives outside this repo, so
    nothing here would fail if the re-export were dropped during a later tidy-up.

    Identity rather than importability: a second class definition with the same
    name would satisfy an import check while breaking ``isinstance``.
    """
    from jamma import pipeline, pipeline_config

    for name in ("PipelineConfig", "PipelineResult", "KinshipResult"):
        assert hasattr(pipeline, name), (
            f"jamma.pipeline.{name} disappeared; jamma-databricks imports it"
        )
        assert getattr(pipeline, name) is getattr(pipeline_config, name), (
            f"jamma.pipeline.{name} is not the same object as "
            f"jamma.pipeline_config.{name}; isinstance checks across the two "
            "import paths would silently disagree"
        )


@pytest.mark.tier0
class TestPipelineConfig:
    """Tests for PipelineConfig defaults."""

    def test_defaults(self) -> None:
        """PipelineConfig has expected default values."""
        config = PipelineConfig(bfile=Path("test"))
        assert config.kinship_file is None
        assert config.covariate_file is None
        assert config.lmm_mode == 1
        assert config.maf == 0.01
        assert config.miss == 0.05
        assert config.output_dir == Path("output")
        assert config.output_prefix == "result"
        assert config.save_kinship is False
        assert config.check_memory is True
        assert config.show_progress is True
        assert config.mem_budget is None
        assert config.legacy_text is False
        assert config.phenotype_columns == (1,)

    def test_custom_values(self) -> None:
        """PipelineConfig accepts custom values."""
        config = PipelineConfig(
            bfile=Path("data/study"),
            kinship_file=Path("k.txt"),
            lmm_mode=4,
            maf=0.05,
            miss=0.1,
            output_dir=Path("results"),
            output_prefix="my_run",
            save_kinship=True,
            check_memory=False,
            mem_budget=64.0,
        )
        assert config.bfile == Path("data/study")
        assert config.kinship_file == Path("k.txt")
        assert config.lmm_mode == 4
        assert config.maf == 0.05
        assert config.mem_budget == 64.0

    def test_prefix_with_separator_rejected(self) -> None:
        """A prefix containing a path separator is rejected at construction.

        The output-config dataclass this rule used to live on is gone; the
        message must stay identical since the CLI matches on it.
        """
        with pytest.raises(ValueError, match="must not contain path separators"):
            PipelineConfig(bfile=BFILE, output_prefix="a/b")

    def test_validated_fields_cannot_change_after_construction(self) -> None:
        """A valid config cannot later acquire an unvalidated output path."""
        config = PipelineConfig(
            bfile=BFILE,
            output_dir=Path("safe"),
            output_prefix="result",
        )

        with pytest.raises(FrozenInstanceError):
            config.output_prefix = "../escaped"  # ty: ignore[invalid-assignment]

        assert config.log_path == Path("safe/result.log.txt")

    def test_collection_inputs_are_copied_into_immutable_values(self) -> None:
        """A caller-held list cannot change validated columns after construction."""
        columns = [1, 2]
        config = PipelineConfig(bfile=BFILE, phenotype_columns=columns)

        columns.append(0)

        assert config.phenotype_columns == (1, 2)

    def test_validated_variation_constructs_a_new_config(self) -> None:
        """dataclasses.replace reruns validation instead of mutating in place."""
        config = PipelineConfig(bfile=BFILE, output_prefix="result")

        changed = replace(config, output_prefix="second")
        assert changed.output_prefix == "second"
        assert config.output_prefix == "result"

        with pytest.raises(ValueError, match="must not contain path separators"):
            replace(config, output_prefix="../escaped")


@pytest.mark.tier0
class TestValidateInputs:
    """Tests for PipelineRunner.validate_inputs."""

    def test_missing_plink_files(self, tmp_path: Path) -> None:
        """validate_inputs raises FileNotFoundError for missing PLINK files."""
        config = PipelineConfig(
            bfile=tmp_path / "nonexistent",
            check_memory=False,
        )
        runner = PipelineRunner(config)
        with pytest.raises(FileNotFoundError, match=r"PLINK .bed file"):
            runner.validate_inputs()

    def test_invalid_lmm_mode(self) -> None:
        """Construction raises ValueError for invalid lmm_mode."""
        with pytest.raises(ValueError, match="lmm_mode must be"):
            PipelineConfig(bfile=BFILE, lmm_mode=99, check_memory=False)

    def test_valid_lmm_modes(self) -> None:
        """validate_inputs accepts all valid lmm_mode values."""
        for mode in (1, 2, 3, 4):
            config = PipelineConfig(
                bfile=BFILE,
                lmm_mode=mode,
                check_memory=False,
            )
            runner = PipelineRunner(config)
            runner.validate_inputs()

    def test_missing_kinship_file(self, tmp_path: Path) -> None:
        """validate_inputs raises FileNotFoundError for missing kinship file."""
        config = PipelineConfig(
            bfile=BFILE,
            kinship_file=tmp_path / "nonexistent.cXX.txt",
            check_memory=False,
        )
        runner = PipelineRunner(config)
        with pytest.raises(FileNotFoundError, match="Kinship matrix file"):
            runner.validate_inputs()

    def test_missing_covariate_file(self, tmp_path: Path) -> None:
        """validate_inputs raises FileNotFoundError for missing covariate file."""
        config = PipelineConfig(
            bfile=BFILE,
            covariate_file=tmp_path / "nonexistent.txt",
            check_memory=False,
        )
        runner = PipelineRunner(config)
        with pytest.raises(FileNotFoundError, match="Covariate file"):
            runner.validate_inputs()


@pytest.mark.tier0
class TestCheckMemory:
    """Tests for pipeline_memory.memory_preflight."""

    def test_separate_read_must_fit_the_statistics_vectors(self, no_c_kernels) -> None:
        """Five full-width 8-byte vectors alone exceed this 200 MB budget."""
        config = PipelineConfig(bfile=BFILE, mem_budget=0.2, backend="numpy-streaming")
        plan = plan_association(
            500,
            6_000_000,
            config=config.lmm_config(),
            backend="numpy-streaming",
            genotype_encoding=GenotypeEncoding.HARD_CALLS,
        )
        with pytest.raises(MemoryError):
            preflight(config, plan)

    def test_only_auto_can_stream_when_batch_statistics_exceed_the_budget(self):
        """U plus 10k input columns fits, but not with batch statistics scratch."""
        from jamma.pipeline_memory import memory_preflight
        from jamma.pipeline_plan import StandardAnalysisPlan, resolve_analysis_plan

        budget_gb = memory.budget_needed_gb(0.3)
        config = PipelineConfig(bfile=BFILE, mem_budget=budget_gb, hwe_threshold=0.01)
        execution = plan_association(
            1_000,
            10_000,
            config=config.lmm_config(),
            backend="auto",
            max_chunk_size=1,
            genotype_encoding=GenotypeEncoding.HARD_CALLS,
            include_hwe=True,
        )
        analysis = resolve_analysis_plan(
            config, execution=execution, snps_indices=None, ksnps_indices=None
        )
        assert isinstance(analysis, StandardAnalysisPlan)
        assert execution.summary.mode == "batch"
        with pytest.raises(MemoryError):
            memory_preflight(analysis, check_memory=True)
        selected, driver = memory_preflight(
            analysis, check_memory=True, allow_streaming=True
        )
        assert selected.execution.summary.mode == "streaming"
        assert selected.execution.price(eigen=driver).total_peak_gb <= 0.3

    def test_returns_none_when_disabled(self) -> None:
        """memory_preflight returns None when check_memory=False."""
        config = PipelineConfig(
            bfile=BFILE,
            check_memory=False,
        )
        runner = PipelineRunner(config)
        result = preflight(
            runner.config,
            plan_association(
                100,
                500,
                backend="numpy-streaming",
                genotype_encoding=GenotypeEncoding.HARD_CALLS,
            ),
        )
        assert result is None

    def test_gates_and_returns_the_selected_eigen_driver(
        self, monkeypatch, no_c_kernels: None
    ) -> None:
        """Preflight returns its driver so execution preserves the resource decision.

        RAM, the vendor LAPACK flags, and the dispatch path are pinned because
        all three decide a figure asserted here. At 100 samples the in-place
        DSYEVD peak is the 0.00008 GB matrix plus a (1+6N+2N^2) float64 and
        (3+5N) int64 workspace. The peak phase moves with the dispatch path:
        the full-Uab NumPy kernel prices the association pass above the
        statistics pass, where a native workspace prices it below.
        """
        from jamma.core import memory

        monkeypatch.setattr(memory, "available_ram_gb", lambda: 64.0)
        monkeypatch.setattr("jamma.lmm.eigen.jlinalg.blas_has_dsyevd", 1)
        monkeypatch.setattr("jamma.lmm.eigen.jlinalg.blas_has_dsyevr", 1)
        monkeypatch.delenv("JLINALG_NO_VENDOR_LAPACK", raising=False)
        config = PipelineConfig(
            bfile=BFILE,
            check_memory=True,
        )
        runner = PipelineRunner(config)
        plan = plan_association(
            100,
            500,
            backend="numpy-streaming",
            genotype_encoding=GenotypeEncoding.HARD_CALLS,
        )
        result = preflight(runner.config, plan)

        assert result is not None
        assert result.driver == "DSYEVD-inplace"
        assert result.required_gb == pytest.approx(0.000248832)
        quote = plan.price(eigen=None)
        assert quote.statistics_gb == pytest.approx(0.00138 + 500 * 40 / 1e9)
        assert quote.total_peak_gb == pytest.approx(0.013741536 + 4 * 500 * 8 / 1e9)


@pytest.mark.tier0
class TestPipelineConfigSnpsFields:
    """Tests for PipelineConfig SNP filtering fields."""

    def test_snps_fields_defaults(self) -> None:
        """PipelineConfig has correct defaults for SNP filtering fields."""
        config = PipelineConfig(bfile=Path("test"))
        assert config.snps_file is None
        assert config.ksnps_file is None
        assert config.hwe_threshold == 0.0

    def test_snps_fields_custom(self) -> None:
        """PipelineConfig accepts custom SNP filtering values."""
        config = PipelineConfig(
            bfile=Path("test"),
            snps_file=Path("snps.txt"),
            ksnps_file=Path("ksnps.txt"),
            hwe_threshold=0.001,
        )
        assert config.snps_file == Path("snps.txt")
        assert config.ksnps_file == Path("ksnps.txt")
        assert config.hwe_threshold == 0.001


@pytest.mark.tier0
class TestValidateInputsSnpsFields:
    """Tests for validate_inputs SNP filtering validation."""

    def test_snps_file_not_found(self, tmp_path: Path) -> None:
        """validate_inputs raises FileNotFoundError for missing snps_file."""
        config = PipelineConfig(
            bfile=BFILE,
            snps_file=tmp_path / "nonexistent_snps.txt",
            check_memory=False,
        )
        runner = PipelineRunner(config)
        with pytest.raises(FileNotFoundError, match="SNP list file not found"):
            runner.validate_inputs()

    def test_ksnps_file_not_found(self, tmp_path: Path) -> None:
        """validate_inputs raises FileNotFoundError for missing ksnps_file."""
        config = PipelineConfig(
            bfile=BFILE,
            ksnps_file=tmp_path / "nonexistent_ksnps.txt",
            check_memory=False,
        )
        runner = PipelineRunner(config)
        with pytest.raises(FileNotFoundError, match="Kinship SNP list file not found"):
            runner.validate_inputs()

    @pytest.mark.parametrize("hwe", [-0.1, 1.5])
    def test_hwe_outside_unit_interval_fails_at_construction(self, hwe: float):
        """hwe_threshold is a p-value; anything outside [0, 1] is a config error."""
        with pytest.raises(ValueError, match="hwe_threshold must be in"):
            PipelineConfig(bfile=BFILE, hwe_threshold=hwe, check_memory=False)

    def test_hwe_with_loco_fails_at_construction(self) -> None:
        """-hwe combined with -loco is rejected before any file is read."""
        with pytest.raises(ValueError, match="not yet supported with -loco"):
            PipelineConfig(
                bfile=BFILE, hwe_threshold=0.001, loco=True, check_memory=False
            )

    def test_cat_requires_covariate_file_at_construction(self) -> None:
        with pytest.raises(ValueError, match="-cat requires -c"):
            PipelineConfig(bfile=BFILE, cat_columns=[1], check_memory=False)

    def test_cat_column_below_one_fails_at_construction(self, tmp_path: Path):
        with pytest.raises(ValueError, match=r"-cat column indices must be >= 1"):
            PipelineConfig(
                bfile=BFILE,
                covariate_file=tmp_path / "cov.txt",
                cat_columns=[0],
                check_memory=False,
            )


@pytest.mark.tier0
class TestPipelineConfigLambdaBounds:
    """Tests for PipelineConfig lambda bounds (l_min, l_max)."""

    def test_lambda_bounds_defaults(self) -> None:
        """PipelineConfig has correct defaults for lambda bounds."""
        config = PipelineConfig(bfile=Path("test"))
        assert config.l_min == 1e-5
        assert config.l_max == 1e5

    def test_lambda_bounds_custom(self) -> None:
        """PipelineConfig accepts custom lambda bounds."""
        config = PipelineConfig(
            bfile=BFILE,
            l_min=1e-3,
            l_max=1e3,
            check_memory=False,
        )
        runner = PipelineRunner(config)
        runner.validate_inputs()
        assert config.l_min == 1e-3
        assert config.l_max == 1e3

    @pytest.mark.parametrize("l_min", [0, -1e-5], ids=["zero", "negative"])
    def test_lambda_lmin_not_positive_raises(self, l_min: float) -> None:
        """Construction rejects a non-positive l_min."""
        with pytest.raises(ValueError, match="l_min must be positive"):
            PipelineConfig(bfile=BFILE, l_min=l_min, check_memory=False)

    @pytest.mark.parametrize(
        ("l_min", "l_max"), [(1e-3, 1e-4), (1.0, 1.0)], ids=["less", "equal"]
    )
    def test_lambda_lmax_not_above_lmin_raises(
        self, l_min: float, l_max: float
    ) -> None:
        """Construction rejects l_max <= l_min."""
        with pytest.raises(ValueError, match="must be greater than l_min"):
            PipelineConfig(bfile=BFILE, l_min=l_min, l_max=l_max, check_memory=False)


@pytest.mark.tier0
class TestPipelineConfigMemBudget:
    """Tests for PipelineConfig mem_budget validation."""

    @pytest.mark.parametrize("mem_budget", [0, -1.0], ids=["zero", "negative"])
    def test_non_positive_mem_budget_raises(self, mem_budget: float) -> None:
        """Construction rejects a non-positive mem_budget.

        chunk_sizing clamps a negative budget to the 100-SNP floor, so without
        this the run proceeds on a budget the caller asked for and never
        learns was discarded.
        """
        with pytest.raises(ValueError, match="mem_budget must be positive"):
            PipelineConfig(bfile=BFILE, mem_budget=mem_budget, check_memory=False)

    def test_positive_mem_budget_accepted(self) -> None:
        """Construction accepts a positive mem_budget."""
        config = PipelineConfig(bfile=BFILE, mem_budget=64.0, check_memory=False)
        assert config.mem_budget == 64.0


@pytest.mark.tier0
class TestPipelineConfigGridResolution:
    """Tests for PipelineConfig n_grid validation.

    Regression: LmmConfig rejected n_grid < 2, but the LOCO branch used to
    forward PipelineConfig.n_grid to run_lmm_loco without ever building an
    LmmConfig, so a one-point grid reached the kernel — after kinship and
    eigendecomposition on the C path, and silently as lambda = l_min on the
    NumPy path. Both branches now build one; PipelineConfig.__post_init__
    builds a throwaway too, which is what makes the failure land here at
    construction rather than mid-run.
    """

    @pytest.mark.parametrize("n_grid", [-5, 0, 1])
    @pytest.mark.parametrize("loco", [False, True], ids=["batch", "loco"])
    def test_n_grid_below_two_raises(self, n_grid: int, loco: bool) -> None:
        """Construction fails for both branches, before any compute happens."""
        with pytest.raises(ValueError, match="n_grid must be >= 2"):
            PipelineConfig(bfile=Path("test"), n_grid=n_grid, loco=loco)

    def test_minimum_grid_accepted(self) -> None:
        """n_grid == MIN_N_GRID is the smallest grid that still brackets."""
        config = PipelineConfig(bfile=Path("test"), n_grid=MIN_N_GRID)
        assert config.n_grid == 2


@pytest.mark.tier0
def test_pipeline_config_backend_validation() -> None:
    """PipelineConfig raises ValueError for invalid backend value."""
    with pytest.raises(ValueError, match="backend must be"):
        PipelineConfig(bfile=Path("dummy"), backend="invalid")  # ty: ignore[invalid-argument-type]


@pytest.mark.tier1
class TestMultiPhenotypeConfig:
    """Tests for PipelineConfig multi-phenotype support."""

    def test_phenotype_columns_default_single(self) -> None:
        """PipelineConfig() stores one default phenotype column."""
        config = PipelineConfig(bfile=Path("test"))
        assert config.phenotype_columns == (1,)

    def test_phenotype_columns_explicit(self) -> None:
        """An explicit sequence is stored immutably in the order given."""
        config = PipelineConfig(bfile=Path("test"), phenotype_columns=[1, 2, 3])
        assert config.phenotype_columns == (1, 2, 3)

    def test_empty_phenotype_columns_raises(self) -> None:
        """An empty list is a config error, not a stand-in for the default."""
        with pytest.raises(ValueError, match="must name at least one column"):
            PipelineConfig(bfile=Path("test"), phenotype_columns=[])

    def test_every_phenotype_column_is_range_checked(self) -> None:
        """A bad index is caught wherever it sits, not only at the front."""
        with pytest.raises(ValueError, match="phenotype_columns indices must be >= 1"):
            PipelineConfig(bfile=Path("test"), phenotype_columns=[1, 0])

    def test_non_int_phenotype_column_raises_value_error(self) -> None:
        """A str or float index fails as a config error, not a stray TypeError."""
        for bad in (["1", 2], [1.5]):
            with pytest.raises(
                ValueError, match="phenotype_columns indices must be integers"
            ):
                PipelineConfig(
                    bfile=Path("test"),
                    phenotype_columns=bad,  # ty: ignore[invalid-argument-type]
                )

    def test_numpy_integer_phenotype_columns_accepted(self) -> None:
        """np.int64 indices normalize to plain int rather than being rejected."""
        config = PipelineConfig(
            bfile=Path("test"),
            phenotype_columns=np.array([1, 2], dtype=np.int64),  # ty: ignore[invalid-argument-type]
        )
        assert config.phenotype_columns == (1, 2)
        assert all(type(col) is int for col in config.phenotype_columns)

    def test_loco_multi_phenotype_error(self) -> None:
        """PipelineConfig(loco=True, phenotype_columns=[1,2]) raises ValueError."""
        with pytest.raises(
            ValueError, match=r"LOCO mode.*does not support multi-phenotype"
        ):
            PipelineConfig(bfile=Path("test"), loco=True, phenotype_columns=[1, 2])

    def test_loco_single_phenotype_ok(self) -> None:
        """PipelineConfig(loco=True, phenotype_columns=[1]) is valid."""
        config = PipelineConfig(bfile=Path("test"), loco=True, phenotype_columns=[1])
        assert config.phenotype_columns == (1,)


@pytest.mark.tier0
class TestFlagInteractions:
    """Verify flag validation rules for eigen reuse."""

    def test_validate_d_without_u_raises(self, tmp_path: Path) -> None:
        """Eigenvalue file without eigenvector file raises ValueError."""
        d_path = tmp_path / "test.eigenD.txt"
        d_path.write_text("1.0\n2.0\n")

        with pytest.raises(ValueError, match=r"Both -d.*and -u.*must be provided"):
            PipelineConfig(
                bfile=BFILE,
                eigenvalue_file=d_path,
                eigenvector_file=None,
                check_memory=False,
            )

    def test_validate_u_without_d_raises(self, tmp_path: Path) -> None:
        """Eigenvector file without eigenvalue file raises ValueError."""
        u_path = tmp_path / "test.eigenU.txt"
        u_path.write_text("1.0\t0.0\n0.0\t1.0\n")

        with pytest.raises(ValueError, match=r"Both -d.*and -u.*must be provided"):
            PipelineConfig(
                bfile=BFILE,
                eigenvalue_file=None,
                eigenvector_file=u_path,
                check_memory=False,
            )

    def test_validate_eigen_with_loco_raises(self, tmp_path: Path) -> None:
        """Eigen files with -loco raises ValueError (use --eigen-dir instead)."""
        d_path = tmp_path / "test.eigenD.txt"
        u_path = tmp_path / "test.eigenU.txt"
        d_path.write_text("1.0\n")
        u_path.write_text("1.0\n")

        with pytest.raises(ValueError, match="not supported with -loco"):
            PipelineConfig(
                bfile=BFILE,
                eigenvalue_file=d_path,
                eigenvector_file=u_path,
                loco=True,
                check_memory=False,
            )

    def test_validate_eigen_files_not_found_raises(self, tmp_path: Path) -> None:
        """Nonexistent eigenvalue file raises FileNotFoundError."""
        d_path = tmp_path / "nonexistent.eigenD.txt"
        u_path = tmp_path / "test.eigenU.txt"
        u_path.write_text("1.0\n")

        config = PipelineConfig(
            bfile=BFILE,
            eigenvalue_file=d_path,
            eigenvector_file=u_path,
            check_memory=False,
        )
        with pytest.raises(FileNotFoundError, match="Eigenvalue file not found"):
            PipelineRunner(config).validate_inputs()

    def test_kinship_not_required_with_eigen_files(self, tmp_path: Path) -> None:
        """Kinship is optional when eigen files are provided."""
        d_path = tmp_path / "test.eigenD.txt"
        u_path = tmp_path / "test.eigenU.txt"
        d_path.write_text("1.0\n2.0\n")
        u_path.write_text("1.0\t0.0\n0.0\t1.0\n")

        config = PipelineConfig(
            bfile=BFILE,
            eigenvalue_file=d_path,
            eigenvector_file=u_path,
            kinship_file=None,
            check_memory=False,
        )
        PipelineRunner(config).validate_inputs()


def _phenotype(column: int, associations: list, pve: float) -> PhenotypeResult:
    return PhenotypeResult(
        column=column,
        associations=associations,
        n_snps_tested=len(associations),
        assoc_path=Path(f"out.pheno{column}.assoc.txt"),
        pve_estimate=pve,
        pve_se=pve / 10,
    )


@pytest.mark.tier0
def test_pipeline_result_aggregates_phenotypes_in_column_order():
    """Run-level fields concatenate or sum the records; PVE is single-only."""
    result = PipelineResult(
        phenotype_results=[_phenotype(1, ["a", "b"], 0.3), _phenotype(2, ["c"], 0.5)],
        n_samples=10,
    )

    assert result.associations == ["a", "b", "c"]
    assert result.n_snps_tested == 3
    assert result.assoc_paths == [
        Path("out.pheno1.assoc.txt"),
        Path("out.pheno2.assoc.txt"),
    ]
    assert result.assoc_path == Path("out.pheno2.assoc.txt")
    assert result.pve_estimate is None
    assert result.pve_se is None


@pytest.mark.tier0
def test_pipeline_result_reports_the_single_phenotype_pve():
    result = PipelineResult(
        phenotype_results=[_phenotype(1, [], 0.3)],
        n_samples=10,
    )

    assert result.pve_estimate == 0.3
    assert result.pve_se == pytest.approx(0.03)


@pytest.mark.tier0
def test_jamma_backend_env_overrides_config_backend(monkeypatch):
    monkeypatch.setenv("JAMMA_BACKEND", "numpy-streaming")

    assert requested_backend(PipelineConfig(bfile=Path("test"))) == "numpy-streaming"


@pytest.mark.tier0
def test_config_backend_applies_without_env_override(monkeypatch):
    monkeypatch.delenv("JAMMA_BACKEND", raising=False)

    config = PipelineConfig(bfile=Path("test"), backend="numpy")

    assert requested_backend(config) == "numpy"


@pytest.mark.tier0
def test_unknown_jamma_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("JAMMA_BACKEND", "gpu")

    with pytest.raises(ValueError, match="JAMMA_BACKEND must be one of"):
        requested_backend(PipelineConfig(bfile=Path("test")))
