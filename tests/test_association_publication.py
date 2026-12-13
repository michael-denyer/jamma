"""Families of result files should survive a failed run intact."""

from pathlib import Path

import numpy as np
import pytest
from loguru import logger

from jamma.gwas import gwas
from jamma.io import read_fam_phenotypes
from jamma.kinship import write_loco_kinship_matrices
from tests.fixture_paths import LOCO
from tests.support import require_fixture

pytestmark = pytest.mark.tier0


def _run(folder: Path, *, empty: bool):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    values = read_fam_phenotypes(LOCO.fam)
    phenos = folder / "p.txt"
    np.savetxt(phenos, np.column_stack((values, np.roll(values, 1))))
    panel = None
    if empty:
        panel = folder / "snps.txt"
        panel.write_text("rs0004\n")
    return gwas(
        LOCO.bfile,
        phenotype_file=phenos,
        phenotype_columns=(1, 2),
        output_dir=folder,
        snps_file=panel,
        maf=0.25 if empty else 0.01,
        no_telemetry=True,
        show_progress=False,
    )


def _paths(folder):
    return [folder / f"result.pheno{i}.assoc.txt" for i in (1, 2)]


@pytest.mark.parametrize("bad", [0, 1])
@pytest.mark.parametrize("empty", [False, True])
def test_bad_destination_preserves_siblings(tmp_path, bad, empty):
    targets = _paths(tmp_path)
    targets[bad].mkdir()
    sibling = targets[1 - bad]
    sibling.write_bytes(b"previous\n")
    with pytest.raises(IsADirectoryError):
        _run(tmp_path, empty=empty)
    assert sibling.read_bytes() == b"previous\n"
    assert not list(tmp_path.glob(".*tmp*"))


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("previous", [False, True])
def test_rename_failure_rolls_back_whole_run(tmp_path, monkeypatch, empty, previous):
    paths = _paths(tmp_path)
    if previous:
        for path in paths:
            path.write_bytes(b"old")
    original = Path.replace
    published = []

    def replace(source, target):
        if target in paths and len(published) == 1:
            published.append(target)
            raise OSError("deliberate rename failure")
        result = original(source, target)
        if target in paths:
            published.append(target)
        return result

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(OSError, match="deliberate rename failure"):
        _run(tmp_path, empty=empty)
    assert len(published) >= 2
    for path in paths:
        if previous:
            assert path.read_bytes() == b"old"
        else:
            assert not path.exists()
    assert not list(tmp_path.glob(".*tmp*"))


@pytest.mark.parametrize("legacy_text", [True, False])
def test_loco_generation_aborted_midway(tmp_path, legacy_text):
    def matrices():
        yield "1", np.eye(4)
        raise ValueError("chromosome failed")

    with pytest.raises(ValueError, match="chromosome failed"):
        write_loco_kinship_matrices(matrices(), tmp_path, legacy_text=legacy_text)
    assert not list(tmp_path.iterdir())


def test_later_group_failure_preserves_earlier_output(tmp_path, monkeypatch):
    from jamma.genotype.dataset import GenotypeDataset
    from jamma.lmm.association_plan import plan_association
    from jamma.pipeline_config import PipelineConfig
    from jamma.pipeline_phenotype_loop import run_phenotype_loop
    from jamma.pipeline_plan import StandardAnalysisPlan, resolve_analysis_plan
    from jamma.pipeline_samples import load_analysed_samples

    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    ds = GenotypeDataset.open_plink(LOCO.bfile)
    values = read_fam_phenotypes(LOCO.fam)
    phenos = tmp_path / "p.txt"
    np.savetxt(phenos, np.column_stack((values, np.roll(values, 1))))
    config = PipelineConfig(
        bfile=LOCO.bfile,
        phenotype_file=phenos,
        phenotype_columns=(1, 2),
        output_dir=tmp_path,
        show_progress=False,
    )
    samples = load_analysed_samples(config, ds.n_samples)
    n = samples.basis.analyzed_sample_count
    plan = plan_association(
        n,
        ds.n_variants,
        n_input_samples=ds.n_samples,
        n_phenotypes=1,
        genotype_encoding=ds.encoding,
        backend="numpy-streaming",
    )
    analysis = resolve_analysis_plan(
        config, execution=plan, snps_indices=None, ksnps_indices=None
    )
    assert isinstance(analysis, StandardAnalysisPlan)
    for path in _paths(tmp_path):
        path.write_bytes(b"original")
    original = Path.replace

    def fail_second(source, target):
        if "pheno2" in target.name:
            raise OSError("later group")
        return original(source, target)

    monkeypatch.setattr(Path, "replace", fail_second)
    messages: list[str] = []
    sink = logger.add(messages.append, level="INFO", format="{message}")
    try:
        with pytest.raises(OSError, match="later group"):
            run_phenotype_loop(
                config,
                analysis,
                samples,
                np.linspace(0.1, 1.0, n),
                np.eye(n),
                tmp_path / "unused.txt",
                ds,
            )
    finally:
        logger.remove(sink)
    for path in _paths(tmp_path):
        assert path.read_bytes() == b"original"
    assert not list(tmp_path.glob(".*tmp*"))
    assert not [m for m in messages if "SNPs tested ->" in m]


@pytest.mark.parametrize("legacy_text", [False, True])
@pytest.mark.parametrize("entry", ["gk-loco", "lmm-loco"])
def test_short_disk_is_reported_before_a_loco_family_is_staged(
    tmp_path, monkeypatch, entry, legacy_text
):
    import shutil

    from loguru import logger

    from jamma.genotype.dataset import GenotypeDataset
    from jamma.lmm.loco import LocoConfig, run_lmm_loco
    from jamma.lmm.schema import LmmConfig
    from jamma.pipeline import PipelineConfig
    from jamma.pipeline_kinship import compute_kinship

    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: type(usage)(usage.total, usage.total, 1)
    )
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        if entry == "gk-loco":
            config = PipelineConfig(
                bfile=LOCO.bfile,
                output_dir=tmp_path,
                loco=True,
                legacy_text=legacy_text,
                check_memory=False,
                show_progress=False,
                no_telemetry=True,
            )
            compute_kinship(config, 1)
        else:
            run_lmm_loco(
                GenotypeDataset.open_plink(LOCO.bfile),
                read_fam_phenotypes(LOCO.fam),
                config=LmmConfig(check_memory=False, show_progress=False),
                loco=LocoConfig(kinship_output_dir=tmp_path, legacy_text=legacy_text),
            )
    finally:
        logger.remove(sink)
    shortfalls = [m for m in messages if "Low disk space for LOCO kinship" in m]
    assert len(shortfalls) == 1
    assert "3 matrices" in shortfalls[0]


def test_cli_names_the_only_copy_after_failed_kinship_restore(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from jamma.cli import main

    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    first, second = [tmp_path / f"result.loco.cXX.chr{i}.npy" for i in (1, 2)]
    first.write_bytes(b"previous")
    replace = Path.replace

    def fail(source, target):
        if target == second:
            raise OSError("second publication failed")
        if target == first and source.suffix != ".npy":
            raise OSError("first restore failed")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail)
    result = CliRunner().invoke(
        main, ["-gk", "1", "-loco", "-bfile", str(LOCO.bfile), "-outdir", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "second publication failed" in result.stderr
    (backup,) = tmp_path.glob(".result.loco.cXX.chr1.npy.tmp.*")
    assert backup.read_bytes() == b"previous"
    assert str(backup) in result.stderr
    assert "first restore failed" in result.stderr


def test_loco_reports_results_only_after_the_association_file_is_published(
    tmp_path, monkeypatch
):
    from jamma.genotype.dataset import GenotypeDataset
    from jamma.lmm.loco import run_lmm_loco
    from jamma.lmm.schema import LmmConfig

    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    output = tmp_path / "result.assoc.txt"
    output.write_text("old")
    replace = Path.replace

    def fail(source, target):
        if target == output:
            raise OSError("association rename failed")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail)
    messages: list[str] = []
    sink = logger.add(messages.append, level="INFO", format="{message}")
    try:
        with pytest.raises(OSError, match="association rename failed"):
            run_lmm_loco(
                GenotypeDataset.open_plink(LOCO.bfile),
                read_fam_phenotypes(LOCO.fam),
                config=LmmConfig(check_memory=False, show_progress=True),
                output_path=output,
            )
    finally:
        logger.remove(sink)
    assert output.read_text() == "old"
    assert not any("results to " in m or "Association completed" in m for m in messages)


@pytest.mark.parametrize("unreadable", [False, True])
def test_loco_preflight_interrupt_keeps_previous_partial(
    tmp_path, monkeypatch, unreadable
):
    import shutil

    from jamma.genotype.dataset import GenotypeDataset
    from jamma.lmm.loco import LocoConfig, run_lmm_loco
    from jamma.lmm.schema import LmmConfig

    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    output = tmp_path / "result.assoc.txt"
    partial = tmp_path / "result.assoc.txt.partial"
    partial.write_text("recovered rows")

    def interrupt(path):
        raise KeyboardInterrupt

    stat = Path.stat

    def fail_partial_stat(path, **kwargs):
        if path == partial:
            raise PermissionError("cannot check partial")
        return stat(path, **kwargs)

    if unreadable:
        monkeypatch.setattr(Path, "stat", fail_partial_stat)
    monkeypatch.setattr(shutil, "disk_usage", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run_lmm_loco(
            GenotypeDataset.open_plink(LOCO.bfile),
            read_fam_phenotypes(LOCO.fam),
            config=LmmConfig(check_memory=False, show_progress=False),
            loco=LocoConfig(kinship_output_dir=tmp_path),
            output_path=output,
        )
    assert partial.read_text() == "recovered rows"
    assert list(tmp_path.iterdir()) == [partial]


@pytest.mark.parametrize("short", [False, True])
def test_loco_disk_warning_counts_binary_headers(tmp_path, monkeypatch, short):
    import shutil

    from jamma.kinship.io import warn_if_loco_family_exceeds_disk
    from tests.assoc_writer_helpers import _captured_warnings

    np.save(tmp_path / "sample.npy", np.eye(4))
    needed = (tmp_path / "sample.npy").stat().st_size * 3
    usage = shutil.disk_usage(tmp_path)

    def disk_usage(path):
        if path != tmp_path:
            raise FileNotFoundError(path)
        return usage._replace(free=needed - int(short))

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    with _captured_warnings() as messages:
        warn_if_loco_family_exceeds_disk(
            tmp_path / "new" / "run", n_samples=4, n_chromosomes=3, legacy_text=False
        )
    assert any("Low disk space for LOCO" in m for m in messages) == short


def test_inaccessible_disk_probe_only_warns(tmp_path, monkeypatch):
    import shutil

    from jamma.kinship.io import warn_if_loco_family_exceeds_disk
    from tests.assoc_writer_helpers import _captured_warnings

    original = Path.stat

    def inaccessible(path, **kwargs):
        if path == tmp_path:
            raise PermissionError("stat denied")
        return original(path, **kwargs)

    monkeypatch.setattr(Path, "stat", inaccessible)
    monkeypatch.setattr(shutil, "disk_usage", inaccessible)
    with _captured_warnings() as messages:
        warn_if_loco_family_exceeds_disk(
            tmp_path, n_samples=4, n_chromosomes=3, legacy_text=False
        )
    assert any("Could not check disk space" in m for m in messages)
