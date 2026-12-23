"""Pipeline budgets include phases before association starts."""

import shutil
from pathlib import Path

import pytest

from jamma.core import memory
from jamma.genotype.dataset import GenotypeDataset, GenotypeEncoding
from jamma.lmm.association_plan import plan_association
from jamma.lmm.schema import LmmConfig
from jamma.pipeline_config import PipelineConfig
from tests.fakes.memory import use_fake_psutil
from tests.fixture_paths import SYNTHETIC, FixtureDataset
from tests.support import preflight

pytestmark = pytest.mark.tier0


def _header_only_bed(tmp_path: Path, dataset: FixtureDataset) -> GenotypeDataset:
    """Open a copy of ``dataset``, then truncate its .bed to the magic header.

    Opening validates the .bed size, so the file is cut only after the
    metadata is read: the dataset stays intact and every genotype read fails.
    """
    bfile = tmp_path / "header_only"
    for suffix in (".bed", ".bim", ".fam"):
        shutil.copy(dataset.bfile.with_suffix(suffix), bfile.with_suffix(suffix))
    opened = GenotypeDataset.open_plink(bfile)
    bfile.with_suffix(".bed").write_bytes(b"\x6c\x1b\x01")
    return opened


def test_batch_preflight_rejects_unaffordable_eigen_phase(monkeypatch):
    monkeypatch.setattr(memory, "available_ram_gb", lambda: 256.0)
    config = PipelineConfig(bfile=SYNTHETIC.bfile, mem_budget=1.2)
    plan = plan_association(
        10_000,
        100,
        config=LmmConfig(mem_budget=1.2),
        backend="numpy",
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )
    assert plan.price(eigen=None).total_peak_gb < 1.2
    with pytest.raises(MemoryError, match="exceeds"):
        preflight(config, plan)


def test_eigen_driver_selection_respects_user_ceiling():
    from jamma.lmm.eigen_plan import plan_eigen_driver

    plan = plan_eigen_driver(
        10_000,
        256.0,
        has_dsyevd=True,
        has_dsyevr=True,
        forced_numpy=False,
        inplace_blocker=None,
        budget_gb=2.0,
    )
    assert plan.driver == "DSYEVR"
    # K and U at 0.8 GB each, plus DSYEVR's 26N+10N-word MRRR workspace.
    assert plan.required_gb == pytest.approx(1.60288)


def test_standalone_eigen_rejects_budget_before_decomposition(monkeypatch):
    import numpy as np

    from jamma.lmm.eigen import eigendecompose_kinship

    monkeypatch.setattr(memory, "available_ram_gb", lambda: 256.0)
    kinship = np.eye(100)
    with pytest.raises(MemoryError, match="exceeds"):
        eigendecompose_kinship(kinship, mem_budget=0.0001)
    np.testing.assert_array_equal(kinship, np.eye(100))


def test_saved_full_sample_kinship_is_in_batch_preflight(monkeypatch):
    monkeypatch.setattr(memory, "available_ram_gb", lambda: 256.0)
    # The full saved K alone needs 0.8 GB. Only 100 SNPs exist, so the
    # preprocessing quote must not assume a full 10,000-column block.
    config = PipelineConfig(bfile=SYNTHETIC.bfile, mem_budget=0.5, save_kinship=True)
    plan = plan_association(
        100,
        100,
        config=LmmConfig(mem_budget=0.5),
        backend="numpy",
        n_input_samples=10_000,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )
    preflight(PipelineConfig(bfile=SYNTHETIC.bfile, mem_budget=0.5), plan)
    with pytest.raises(MemoryError, match="exceeds"):
        preflight(config, plan)


def test_loco_batch_selection_fits_user_budget():
    from jamma.kinship.loco import LocoRetainedSet, plan_loco_passes

    plan = plan_loco_passes(
        LocoRetainedSet(matrix_gb=0.8, chunk_buffer_gb=0.8),
        2.5,
        22,
        256.0,
        budget_gb=memory.budget_needed_gb(8.0),
        max_batch_chrs=None,
    )
    # S_full and K_loco_buf at 0.8 GB each, a 0.8 GB chunk buffer and the
    # 2.5 GB consumer are fixed at 4.9 GB, so the 8 GB ceiling buys three
    # more 0.8 GB S_chr accumulators and stops there.
    assert plan.batch_size == 3
    assert plan.single_pass is False
    assert plan.required_gb == pytest.approx(7.3)


def test_impossible_loco_budget_fails_before_genotype_statistics(tmp_path):
    """A header-only .bed makes the two orderings raise different exceptions.

    The metadata files are intact, so the run reaches its memory gate; the
    genotype bytes are absent, so the first statistics read cannot succeed.
    An impossible budget therefore has to surface as MemoryError, and the
    same call without a budget surfaces the truncated read.
    """
    from jamma.kinship import compute_loco_kinship_streaming
    from tests.fixture_paths import LOCO
    from tests.support import require_fixture

    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    header_only = _header_only_bed(tmp_path, LOCO)

    with pytest.raises(MemoryError, match="exceeds budget"):
        compute_loco_kinship_streaming(
            header_only,
            mem_budget=1e-8,
            show_progress=False,
            consumer_gb=0.0,
        )
    with pytest.raises(ValueError, match="Ill-formed BED file"):
        next(
            iter(
                compute_loco_kinship_streaming(
                    header_only,
                    show_progress=False,
                    consumer_gb=0.0,
                )
            )
        )


def test_precomputed_eigen_streaming_does_not_reserve_decomposition(monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(memory, "available_ram_gb", lambda: 256.0)
    config = PipelineConfig(
        bfile=SYNTHETIC.bfile,
        mem_budget=2.0,
        eigenvalue_file=Path("provided.eigenD.npy"),
        eigenvector_file=Path("provided.eigenU.npy"),
    )
    plan = plan_association(
        10_000,
        100,
        config=LmmConfig(mem_budget=2.0),
        backend="numpy-streaming",
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )
    assert plan.price(eigen=None).total_peak_gb <= 2.0
    assert preflight(config, plan) is None


def test_loco_rechecks_capacity_when_planning_passes(monkeypatch):
    from jamma.kinship import compute_loco_kinship_streaming
    from tests.fixture_paths import LOCO
    from tests.support import require_fixture

    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    readings = iter((256.0, 0.0))
    monkeypatch.setattr(memory, "available_ram_gb", lambda: next(readings))
    with pytest.raises(MemoryError, match="LOCO kinship"):
        stream = compute_loco_kinship_streaming(
            GenotypeDataset.open_plink(LOCO.bfile), consumer_gb=0.0, show_progress=False
        )
        next(iter(stream))


def test_impossible_kinship_budget_fails_before_genotype_read(tmp_path):
    from jamma.kinship import compute_kinship_streaming
    from tests.support import require_fixture

    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)
    header_only = _header_only_bed(tmp_path, SYNTHETIC)

    with pytest.raises(MemoryError, match="exceeds budget"):
        compute_kinship_streaming(header_only, mem_budget=1e-8, show_progress=False)
    with pytest.raises(ValueError, match="Ill-formed BED file"):
        compute_kinship_streaming(header_only, show_progress=False)


def test_gk_budget_gates_kinship_accumulation(tmp_path):
    from jamma.pipeline_kinship import compute_kinship
    from tests.support import require_fixture

    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)
    config = PipelineConfig(
        bfile=SYNTHETIC.bfile,
        output_dir=tmp_path,
        mem_budget=1e-8,
        show_progress=False,
    )
    with pytest.raises(MemoryError, match=r"kinship accumulation.*exceeds budget"):
        compute_kinship(config, mode=1)
    assert not (tmp_path / "result.cXX.npy").exists()


def test_gk_eigen_budget_gates_eigendecomposition(monkeypatch, tmp_path):
    import numpy as np
    from bed_reader import to_bed

    from jamma.kinship.memory import estimate_kinship_memory
    from jamma.lmm.eigen_plan import dsyevr_peak_gb
    from jamma.pipeline_kinship import compute_kinship

    n_samples, n_snps = 2000, 10
    values = np.random.default_rng(1).integers(0, 3, (n_samples, n_snps))
    bfile = tmp_path / "small"
    to_bed(bfile.with_suffix(".bed"), values.astype(float))
    kinship_gb = estimate_kinship_memory(
        n_input_samples=n_samples,
        n_output_samples=n_samples,
        n_snps=n_snps,
        chunk_size=10_000,
    )
    peak_gb = (kinship_gb + dsyevr_peak_gb(n_samples)) / 2
    assert kinship_gb < peak_gb < dsyevr_peak_gb(n_samples)
    use_fake_psutil(monkeypatch, available=64e9)
    config = PipelineConfig(
        bfile=bfile,
        output_dir=tmp_path,
        write_eigen=True,
        mem_budget=memory.budget_needed_gb(peak_gb),
        show_progress=False,
    )
    with pytest.raises(MemoryError, match=r"eigendecomposition.*exceeds budget"):
        compute_kinship(config, mode=1)
    assert not (tmp_path / "result.cXX.npy").exists()


def test_gk_eigen_budget_names_the_submatrix_when_it_is_the_larger_step(tmp_path):
    import numpy as np
    from bed_reader import to_bed

    from jamma.pipeline_kinship import compute_kinship

    n_samples = 400
    values = np.random.default_rng(1).integers(0, 3, (n_samples, 10))
    phenotype = ["1.5" if i < 20 else "NA" for i in range(n_samples)]
    bfile = tmp_path / "mostly_missing"
    to_bed(
        bfile.with_suffix(".bed"),
        values.astype(float),
        properties={"pheno": phenotype},
    )
    config = PipelineConfig(
        bfile=bfile,
        output_dir=tmp_path,
        write_eigen=True,
        mem_budget=1e-8,
        show_progress=False,
    )
    with pytest.raises(MemoryError, match=r"analysed kinship submatrix.*budget"):
        compute_kinship(config, mode=1)


def test_short_loco_kinship_fits_actual_read_width(monkeypatch, tmp_path):
    from jamma.pipeline_kinship import compute_kinship
    from tests.fixture_paths import LOCO
    from tests.support import require_fixture

    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    use_fake_psutil(monkeypatch, available=64e9)
    config = PipelineConfig(
        bfile=LOCO.bfile,
        loco=True,
        output_dir=tmp_path,
        mem_budget=memory.budget_needed_gb(0.020),
        show_progress=False,
    )
    assert len(compute_kinship(config, 1).kinship_paths) > 1


def test_loco_cache_hit_fits_without_solve(monkeypatch, tmp_path):
    from dataclasses import replace

    import numpy as np
    from bed_reader import to_bed

    from jamma.pipeline import PipelineRunner

    rng = np.random.default_rng(943)
    prefix = tmp_path / "study"
    to_bed(
        prefix.with_suffix(".bed"),
        rng.integers(0, 3, (1000, 6)).astype(float),
        properties={
            "chromosome": ["1"] * 3 + ["2"] * 3,
            "pheno": rng.normal(size=1000).astype(str).tolist(),
        },
    )
    config = PipelineConfig(
        bfile=prefix,
        loco=True,
        output_dir=tmp_path,
        eigen_dir=tmp_path,
        write_eigen=True,
        lmm_mode=3,
        show_progress=False,
    )
    assert PipelineRunner(config).run().n_snps_tested == 6
    use_fake_psutil(monkeypatch, available=64e9)
    budget_gb = memory.budget_needed_gb(0.014)
    reuse = replace(config, write_eigen=False, mem_budget=budget_gb)
    assert PipelineRunner(reuse).run().n_snps_tested == 6
    with pytest.raises(MemoryError):
        PipelineRunner(replace(reuse, maf=0.11)).run()
