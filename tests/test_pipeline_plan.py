"""The private pipeline plan starts after the public validation boundary."""

from pathlib import Path

import numpy as np
import pytest

from jamma import pipeline
from jamma.genotype.dataset import GenotypeDataset, GenotypeEncoding
from jamma.io import read_fam_phenotypes
from jamma.lmm import loco
from jamma.lmm.association_plan import KinshipShape, plan_association
from jamma.lmm.loco import LocoConfig, LocoRun, plan_loco_run, run_lmm_loco
from jamma.lmm.prepare_common import AnalysedPhenotype
from jamma.lmm.schema import LmmConfig, LmmRunResult
from jamma.pipeline import PipelineRunner
from jamma.pipeline_config import PipelineConfig, ProvidedEigen, ProvidedKinship
from jamma.pipeline_plan import (
    ComputedKinship,
    KinshipToEigen,
    StandardAnalysisPlan,
    resolve_analysis_plan,
    resolve_loco_config,
)
from tests.fakes.memory import use_fake_psutil
from tests.fixture_paths import LOCO
from tests.support import require_fixture

pytestmark = pytest.mark.tier0


def _execution():
    return plan_association(
        10,
        20,
        config=LmmConfig(lmm_mode=1),
        backend="numpy",
        n_cvt=1,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )


def test_computed_kinship_carries_resolved_snp_choices(tmp_path: Path) -> None:
    ksnps = np.array([1, 3, 5])
    snps = np.array([2, 4])

    plan = resolve_analysis_plan(
        PipelineConfig(bfile=tmp_path / "study"),
        execution=_execution(),
        snps_indices=snps,
        ksnps_indices=ksnps,
    )

    assert isinstance(plan, StandardAnalysisPlan)
    assert isinstance(plan.eigen_source, KinshipToEigen)
    assert isinstance(plan.eigen_source.source, ComputedKinship)
    assert plan.eigen_source.source.ksnps_indices is ksnps
    assert plan.snps_indices is snps
    assert not plan.lmm.check_memory


def test_provided_kinship_is_a_distinct_source(tmp_path: Path) -> None:
    kinship = tmp_path / "kinship.npy"
    plan = resolve_analysis_plan(
        PipelineConfig(bfile=tmp_path / "study", kinship_file=kinship),
        execution=_execution(),
        snps_indices=None,
        ksnps_indices=np.array([1]),
    )

    assert isinstance(plan, StandardAnalysisPlan)
    assert isinstance(plan.eigen_source, KinshipToEigen)
    assert plan.eigen_source.source == ProvidedKinship(kinship)


def test_eigen_source_keeps_ignored_kinship_for_warning(tmp_path: Path) -> None:
    kinship = tmp_path / "kinship.npy"
    plan = resolve_analysis_plan(
        PipelineConfig(
            bfile=tmp_path / "study",
            kinship_file=kinship,
            eigenvalue_file=tmp_path / "eigenD.npy",
            eigenvector_file=tmp_path / "eigenU.npy",
        ),
        execution=_execution(),
        snps_indices=None,
        ksnps_indices=None,
    )

    assert isinstance(plan, StandardAnalysisPlan)
    assert plan.eigen_source == ProvidedEigen(
        tmp_path / "eigenD.npy", tmp_path / "eigenU.npy", kinship
    )


def test_loco_config_carries_the_pipeline_fields(tmp_path: Path) -> None:
    resolved = resolve_loco_config(
        PipelineConfig(
            bfile=tmp_path / "study",
            loco=True,
            save_kinship=True,
            output_dir=tmp_path,
            output_prefix="study",
            cache_eigen=True,
            legacy_text=True,
        ),
        snps_indices=np.array([2]),
        ksnps_indices=np.array([3]),
    )

    assert resolved.kinship_output_dir == resolved.eigen_dir == tmp_path
    assert resolved.prefix == "study"
    assert resolved.cache_eigen
    assert resolved.legacy_text
    np.testing.assert_array_equal(resolved.snps_indices, [2])
    np.testing.assert_array_equal(resolved.ksnps_indices, [3])


def _subset_execution():
    return plan_association(
        10,
        20,
        backend="numpy",
        n_input_samples=12,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )


def test_provided_eigen_materialises_no_kinship(tmp_path: Path) -> None:
    plan = resolve_analysis_plan(
        PipelineConfig(
            bfile=tmp_path / "study",
            eigenvalue_file=tmp_path / "eigenD.npy",
            eigenvector_file=tmp_path / "eigenU.npy",
        ),
        execution=_subset_execution(),
        snps_indices=None,
        ksnps_indices=None,
    )

    assert plan.execution.kinship is None
    with pytest.raises(ValueError, match="materialises no kinship"):
        _ = plan.execution.resolved_kinship


def test_provided_kinship_is_read_at_full_size(tmp_path: Path) -> None:
    plan = resolve_analysis_plan(
        PipelineConfig(bfile=tmp_path / "study", kinship_file=tmp_path / "k.npy"),
        execution=_subset_execution(),
        snps_indices=None,
        ksnps_indices=None,
    )

    assert plan.execution.kinship == KinshipShape(n_samples=12, loaded=True)


def test_computed_kinship_accumulates_over_analysed_samples(tmp_path: Path) -> None:
    plan = resolve_analysis_plan(
        PipelineConfig(bfile=tmp_path / "study"),
        execution=_subset_execution(),
        snps_indices=None,
        ksnps_indices=None,
    )

    assert plan.execution.kinship == KinshipShape(n_samples=10, loaded=False)


def test_saved_kinship_is_computed_at_full_size(tmp_path: Path) -> None:
    plan = resolve_analysis_plan(
        PipelineConfig(
            bfile=tmp_path / "study", save_kinship=True, output_dir=tmp_path
        ),
        execution=_subset_execution(),
        snps_indices=None,
        ksnps_indices=None,
    )

    assert plan.execution.kinship == KinshipShape(n_samples=12, loaded=False)


@pytest.mark.parametrize("save", [False, True])
def test_loco_kinship_follows_the_same_rule(tmp_path: Path, save: bool) -> None:
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    phenotypes[:9] = np.nan
    run = plan_loco_run(
        dataset,
        AnalysedPhenotype.from_inputs(phenotypes, None),
        LmmConfig(),
        LocoConfig(kinship_output_dir=tmp_path if save else None),
    )

    order = dataset.n_samples if save else dataset.n_samples - 9
    assert run.execution.kinship == KinshipShape(n_samples=order, loaded=False)


@pytest.mark.parametrize(
    ("write_eigen", "save_kinship"), [(False, False), (True, False), (False, True)]
)
def test_pipeline_and_direct_api_plan_one_loco_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_eigen: bool,
    save_kinship: bool,
) -> None:
    """The memory quote and the chunk width cannot depend on the entry point."""
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    use_fake_psutil(monkeypatch, available=64e9, rss=5e5)
    planned: list[LocoRun] = []

    def record(run: LocoRun, _output_path: Path | None) -> LmmRunResult:
        planned.append(run)
        return LmmRunResult(associations=[], n_tested=0)

    monkeypatch.setattr(pipeline, "run_loco", record)
    monkeypatch.setattr(loco, "run_loco", record)
    snps = tmp_path / "snps.txt"
    snps.write_text("rs0202\nrs0350\n")
    covariates = np.column_stack([np.ones(100), np.arange(100.0) % 7])
    covariates[3, 1] = np.nan
    covariate_file = tmp_path / "covariates.txt"
    np.savetxt(covariate_file, covariates, fmt="%g")
    covariate_file.write_text(covariate_file.read_text().replace("nan", "NA"))
    PipelineRunner(
        PipelineConfig(
            bfile=LOCO.bfile,
            covariate_file=covariate_file,
            loco=True,
            output_dir=tmp_path,
            snps_file=snps,
            mem_budget=0.002,
            no_telemetry=True,
            write_eigen=write_eigen,
            save_kinship=save_kinship,
        )
    ).run()
    run_lmm_loco(
        GenotypeDataset.open_plink(LOCO.bfile),
        read_fam_phenotypes(LOCO.fam),
        covariates,
        config=LmmConfig(mem_budget=0.002),
        loco=LocoConfig(
            snps_indices=np.array([202, 350]),
            eigen_dir=tmp_path if write_eigen else None,
            write_eigen=write_eigen,
            kinship_output_dir=tmp_path if save_kinship else None,
        ),
    )

    from_pipeline, from_api = planned
    assert from_pipeline.execution == from_api.execution
    assert from_pipeline.execution.conservative_chunks.chunk_size < 500
    for field in ("phenotypes", "covariates", "valid_mask"):
        np.testing.assert_array_equal(
            getattr(from_pipeline.samples, field), getattr(from_api.samples, field)
        )
    np.testing.assert_array_equal(
        from_pipeline.samples.covariates, np.delete(covariates, 3, axis=0)
    )
