"""compute_kinship and pipeline kinship-loading behaviour.

The first section validates compute_kinship's flag combinations before it
touches disk. The rest, moved from test_pipeline.py, exercises the pipeline
kinship path's early sample filtering, weight application, and MAF/missing
filter parity with -gk — the ~300 lines of "compute or load kinship"
tests F6 named as their own seam.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jamma.core import memory
from jamma.genotype.dataset import GenotypeDataset
from jamma.lmm.association_plan import KinshipShape
from jamma.lmm.eigen import center_kinship
from jamma.lmm.genotype_source import SampleBasis
from jamma.pipeline import PipelineConfig, PipelineRunner
from jamma.pipeline_config import ProvidedKinship
from jamma.pipeline_kinship import compute_kinship
from jamma.pipeline_plan import ComputedKinship, KinshipSource
from tests.builders import write_fam
from tests.fakes.memory import use_fake_psutil
from tests.fixture_paths import FIXTURES, LOCO, MOUSE, SYNTHETIC
from tests.support import prepared_kinship, require_fixture


def _load_kinship(
    runner: PipelineRunner,
    n_samples: int,
    valid_indices: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """The matrix run() decomposes: shared source derivation, then load."""
    kinship_file = runner.config.kinship_file
    source: KinshipSource = (
        ComputedKinship(None) if kinship_file is None else ProvidedKinship(kinship_file)
    )
    kinship = KinshipShape.resolve(
        n_samples if valid_indices is None else len(valid_indices),
        n_samples,
        loaded=isinstance(source, ProvidedKinship),
        saved=runner.config.save_kinship,
    )
    positions = np.arange(n_samples) if valid_indices is None else valid_indices
    analysed = runner._load_kinship_from_source(
        source,
        kinship,
        SampleBasis(positions, n_samples),
        runner.config.genotypes().open(),
    )
    return prepared_kinship(analysed, weights)


BFILE = SYNTHETIC.bfile
_MOUSE_BFILE = MOUSE.bfile

MISSING = Path("/nonexistent/p15/study")


@pytest.mark.tier0
def test_mode_outside_1_2_is_rejected() -> None:
    with pytest.raises(ValueError, match="invalid kinship mode 3"):
        compute_kinship(PipelineConfig(bfile=MISSING), 3)  # ty: ignore[invalid-argument-type]


@pytest.mark.tier0
def test_loco_with_write_eigen_is_rejected() -> None:
    config = PipelineConfig(bfile=MISSING, loco=True, write_eigen=True)
    with pytest.raises(ValueError, match="-eigen not supported with -gk -loco"):
        compute_kinship(config, 1)


@pytest.mark.tier0
def test_weights_with_write_eigen_are_rejected_before_writing(tmp_path: Path) -> None:
    """GEMMA weights eigen files only when it decomposes a supplied kinship."""
    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)
    weight_file = tmp_path / "weights.txt"
    np.savetxt(weight_file, np.linspace(0.5, 2.0, 100))
    config = PipelineConfig(
        bfile=BFILE,
        write_eigen=True,
        weight_file=weight_file,
        output_dir=tmp_path / "out",
        show_progress=False,
    )
    with pytest.raises(ValueError, match=r"-widv .* -gk -eigen"):
        compute_kinship(config, 1)
    assert not (tmp_path / "out").exists()


@pytest.mark.tier0
def test_weights_leave_gk_kinship_unchanged(tmp_path: Path) -> None:
    """GEMMA's -gk writes the same kinship with or without -widv."""
    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)
    weight_file = tmp_path / "weights.txt"
    np.savetxt(weight_file, np.linspace(0.5, 2.0, 100))
    paths = [
        compute_kinship(
            PipelineConfig(
                bfile=BFILE,
                weight_file=weights,
                output_dir=tmp_path / name,
                show_progress=False,
            ),
            1,
        ).kinship_paths[0]
        for name, weights in (("weighted", weight_file), ("unweighted", None))
    ]
    assert paths[0].read_bytes() == paths[1].read_bytes()


@pytest.mark.tier0
def test_loco_with_standardized_mode_is_rejected() -> None:
    config = PipelineConfig(bfile=MISSING, loco=True)
    with pytest.raises(ValueError, match=r"-gk 2 .* not supported with -loco"):
        compute_kinship(config, 2)


@pytest.mark.tier0
def test_missing_bed_is_reported_once_the_guards_pass() -> None:
    with pytest.raises(FileNotFoundError, match=r"\.bed file not found"):
        compute_kinship(PipelineConfig(bfile=MISSING), 1)


@pytest.mark.tier1
def test_gk_loco_reserves_no_eigen_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """-gk -loco only writes matrices, so its budget covers the stream alone.

    The budget sits between the stream's retained set and the retained set
    plus a DSYEVR reserve: it passes only when no eigen peak is reserved.
    """
    from jamma.kinship.loco import loco_retained_set
    from jamma.lmm.eigen_plan import dsyevr_peak_gb

    ds = GenotypeDataset.open_plink(LOCO.bfile)
    retained = loco_retained_set(
        ds.n_samples,
        ds.n_samples,
        min(10_000, ds.n_variants),
        n_snps=ds.n_variants,
        collect_stats=False,
    )
    use_fake_psutil(monkeypatch, available=64e9)
    budget_gb = memory.budget_needed_gb(
        retained.while_consuming_gb + dsyevr_peak_gb(ds.n_samples) / 2
    )

    result = compute_kinship(
        PipelineConfig(
            bfile=LOCO.bfile,
            loco=True,
            mem_budget=budget_gb,
            output_dir=tmp_path,
            show_progress=False,
        ),
        1,
    )

    assert len(result.kinship_paths) == len(set(ds.variants.chr))


@pytest.mark.tier1
def test_gk_loco_writes_a_first_chromosome_that_ksnps_leaves_out(
    tmp_path: Path,
) -> None:
    """It has no SNPs to accumulate but still takes a place in the pass plan.

    Without that place the plan is one pass and the run needs two, and ``-gk``
    keeps no SNP statistics for a second one.
    """
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    variants = GenotypeDataset.open_plink(LOCO.bfile).variants
    ksnps_file = tmp_path / "ksnps.txt"
    ksnps_file.write_text("\n".join(variants.rs[variants.chr != "1"]) + "\n")

    result = compute_kinship(
        PipelineConfig(
            bfile=LOCO.bfile,
            loco=True,
            ksnps_file=ksnps_file,
            output_dir=tmp_path / "out",
            show_progress=False,
        ),
        1,
    )

    assert len(result.kinship_paths) == len(set(variants.chr))
    assert all(path.is_file() for path in result.kinship_paths)


def _copy_plink_genotypes(dest: Path) -> Path:
    """Copy .bed and .bim from gemma_synthetic fixture to dest directory.

    Returns:
        bfile prefix (dest / "test")
    """
    for ext in (".bed", ".bim"):
        shutil.copy(SYNTHETIC.dir / f"test{ext}", dest / f"test{ext}")
    return dest / "test"


@pytest.mark.tier1
def test_weight_file_applied_to_kinship(tmp_path: Path) -> None:
    """Pipeline applies weights to kinship matrix when weight_file is set."""
    weight_file = tmp_path / "weights.txt"
    with open(weight_file, "w") as f:
        for _ in range(100):
            f.write("4.0\n")

    config_weighted = PipelineConfig(
        bfile=BFILE,
        lmm_mode=1,
        maf=0.01,
        miss=0.05,
        output_dir=tmp_path / "weighted",
        check_memory=False,
        show_progress=False,
        weight_file=weight_file,
    )

    config_unweighted = PipelineConfig(
        bfile=BFILE,
        lmm_mode=1,
        maf=0.01,
        miss=0.05,
        output_dir=tmp_path / "unweighted",
        check_memory=False,
        show_progress=False,
    )

    runner_w = PipelineRunner(config_weighted)
    runner_u = PipelineRunner(config_unweighted)

    K_weighted = _load_kinship(runner_w, 100, weights=np.full(100, 4.0))
    K_unweighted = _load_kinship(runner_u, 100)

    np.testing.assert_allclose(K_weighted, K_unweighted / 4.0, rtol=1e-10)


@pytest.mark.tier1
def test_lmm_kinship_applies_config_maf_miss() -> None:
    """-lmm internally-computed kinship applies config MAF/missing filters.

    Regression for Bug 6: the -lmm kinship path built the kinship with no MAF
    or missingness filter (thresholds defaulted to 0.0 / 1.0), while -gk
    applied them. On mouse_hs1940 the default maf=0.01 removes SNPs, so the
    filtered kinship differs from the unfiltered one, and the pipeline load
    must match the filtered computation, not the unfiltered one.
    """
    from jamma.kinship.stream import compute_kinship_streaming

    require_fixture(_MOUSE_BFILE.with_suffix(".bed"), _MOUSE_BFILE.with_suffix(".fam"))

    config = PipelineConfig(
        bfile=_MOUSE_BFILE,
        maf=0.01,
        miss=0.05,
        check_memory=False,
        show_progress=False,
    )
    K_load = _load_kinship(PipelineRunner(config), 1940)

    K_filtered = compute_kinship_streaming(
        GenotypeDataset.open_plink(_MOUSE_BFILE),
        maf_threshold=0.01,
        miss_threshold=0.05,
        check_memory=False,
        show_progress=False,
    )
    K_unfiltered = compute_kinship_streaming(
        GenotypeDataset.open_plink(_MOUSE_BFILE),
        check_memory=False,
        show_progress=False,
    )

    assert not np.allclose(K_filtered, K_unfiltered, rtol=1e-8)
    np.testing.assert_allclose(
        K_load,
        K_filtered,
        rtol=1e-12,
        atol=1e-14,
        err_msg="pipeline kinship load must apply config maf/miss like -gk does",
    )


@pytest.mark.tier1
def test_gk_cli_matches_gemma_reference_kinship(tmp_path: Path) -> None:
    """``jamma -gk 1`` reproduces ``gemma -gk 1`` on mouse_hs1940.

    GEMMA builds the matrix over every sample in the .fam but selects SNPs
    with maf 0.01 / miss 0.05 measured over the phenotyped samples only
    (1410 of 1940, 10768 of 12226 SNPs). Both halves must hold for the
    matrices to agree at kinship_rtol.
    """
    from click.testing import CliRunner

    from jamma.cli import main
    from jamma.kinship import read_kinship_matrix
    from jamma.validation.tolerances import ToleranceConfig

    reference = FIXTURES / "kinship" / "gemma_ref.cXX.txt"
    require_fixture(
        _MOUSE_BFILE.with_suffix(".bed"), _MOUSE_BFILE.with_suffix(".fam"), reference
    )

    result = CliRunner().invoke(
        main,
        [
            "-gk",
            "1",
            "-bfile",
            str(_MOUSE_BFILE),
            "-outdir",
            str(tmp_path),
            "-o",
            "jamma",
            "--no-check-memory",
        ],
    )
    assert result.exit_code == 0, result.output

    actual = read_kinship_matrix(tmp_path / "jamma.cXX.txt", n_samples=1940)
    expected = np.loadtxt(reference)
    np.testing.assert_allclose(
        actual, expected, rtol=ToleranceConfig().kinship_rtol, atol=1e-12
    )


_N_SAMPLES = 100
_NAN_INDICES = {5, 10, 15}


def _valid_indices_excluding(
    n_samples: int = _N_SAMPLES, exclude: set[int] | None = None
) -> np.ndarray:
    """Return sorted array of sample indices excluding the given set."""
    exclude = exclude or _NAN_INDICES
    return np.array([i for i in range(n_samples) if i not in exclude])


@pytest.mark.tier1
class TestEarlySampleFiltering:
    """Tests for early sample filtering before kinship computation."""

    def test_early_sample_filter_pipeline(self, tmp_path: Path) -> None:
        """Early filtering: NaN phenotypes + save_kinship=False.

        Verifies the pipeline computes valid_mask before kinship and
        passes valid_indices, producing identical eigenvalues to a
        direct valid-subset kinship computation.
        """
        from jamma.kinship.stream import compute_kinship_streaming

        bfile = _copy_plink_genotypes(tmp_path)
        write_fam(
            tmp_path / "test.fam",
            [1.0 + i * 0.1 for i in range(_N_SAMPLES)],
            missing_at=_NAN_INDICES,
        )
        valid_indices = _valid_indices_excluding()

        out = tmp_path / "output_early"
        out.mkdir()
        config = PipelineConfig(
            bfile=bfile,
            lmm_mode=1,
            output_dir=out,
            check_memory=False,
            show_progress=False,
            save_kinship=False,
            backend="numpy",
        )

        runner = PipelineRunner(config)
        K_with_vi = _load_kinship(runner, _N_SAMPLES, valid_indices=valid_indices)
        n_valid = len(valid_indices)
        assert K_with_vi.shape == (n_valid, n_valid), (
            f"Expected ({n_valid}, {n_valid}) kinship, got {K_with_vi.shape}"
        )

        K_ref = compute_kinship_streaming(
            GenotypeDataset.open_plink(bfile),
            maf_threshold=config.maf,
            miss_threshold=config.miss,
            check_memory=False,
            show_progress=False,
            valid_indices=valid_indices,
            filter_sample_indices=valid_indices,
        )
        center_kinship(K_ref)
        np.testing.assert_allclose(
            K_with_vi,
            K_ref,
            rtol=1e-12,
            err_msg="kinship load with valid_indices must match direct streaming",
        )

    def test_save_kinship_full_size(self, tmp_path: Path) -> None:
        """save_kinship=True: the file is full-size, the return is the subset."""
        bfile = _copy_plink_genotypes(tmp_path)
        write_fam(tmp_path / "test.fam", [1.0 + i * 0.1 for i in range(_N_SAMPLES)])

        out = tmp_path / "output_save"
        out.mkdir()
        config = PipelineConfig(
            bfile=bfile,
            lmm_mode=1,
            output_dir=out,
            check_memory=False,
            show_progress=False,
            save_kinship=True,
            backend="numpy",
        )

        valid_indices = np.array([0, 1, 2, 3, 4, 6, 7, 8, 9])
        K = _load_kinship(
            PipelineRunner(config),
            _N_SAMPLES,
            valid_indices=valid_indices,
        )
        assert K.shape == (len(valid_indices), len(valid_indices))

        K_saved = np.load(out / "result.cXX.npy")
        assert K_saved.shape == (_N_SAMPLES, _N_SAMPLES)
        expected = K_saved[np.ix_(valid_indices, valid_indices)]
        center_kinship(expected)
        np.testing.assert_array_equal(K, expected)

    def test_weight_file_valid_indices(self, tmp_path: Path) -> None:
        """Weights filtered to match valid_indices under early filtering."""
        bfile = _copy_plink_genotypes(tmp_path)
        write_fam(tmp_path / "test.fam", [1.0 + i * 0.1 for i in range(_N_SAMPLES)])

        weight_file = tmp_path / "weights.txt"
        np.savetxt(weight_file, np.arange(1.0, _N_SAMPLES + 1.0))

        out = tmp_path / "output_wt"
        out.mkdir()
        config = PipelineConfig(
            bfile=bfile,
            lmm_mode=1,
            output_dir=out,
            check_memory=False,
            show_progress=False,
            weight_file=weight_file,
        )

        valid_indices = _valid_indices_excluding()
        K = _load_kinship(
            PipelineRunner(config),
            _N_SAMPLES,
            valid_indices=valid_indices,
            weights=np.arange(1.0, _N_SAMPLES + 1.0)[valid_indices],
        )
        n_valid = len(valid_indices)
        assert K.shape == (n_valid, n_valid), (
            f"Expected ({n_valid}, {n_valid}) with valid_indices, got {K.shape}"
        )

    def test_precomputed_kinship_still_works(self, tmp_path: Path) -> None:
        """Pre-computed kinship from file is subsetted post-load with valid_indices."""
        from jamma.kinship.stream import compute_kinship_streaming

        bfile = _copy_plink_genotypes(tmp_path)
        write_fam(tmp_path / "test.fam", [1.0 + i * 0.1 for i in range(_N_SAMPLES)])

        K_full = compute_kinship_streaming(
            GenotypeDataset.open_plink(bfile), check_memory=False, show_progress=False
        )
        kinship_file = tmp_path / "kinship.cXX.txt"
        np.savetxt(kinship_file, K_full)

        out = tmp_path / "output_precomp"
        out.mkdir()
        config = PipelineConfig(
            bfile=bfile,
            lmm_mode=1,
            output_dir=out,
            check_memory=False,
            show_progress=False,
            kinship_file=kinship_file,
        )

        valid_indices = _valid_indices_excluding()
        K = _load_kinship(
            PipelineRunner(config), _N_SAMPLES, valid_indices=valid_indices
        )

        n_valid = len(valid_indices)
        assert K.shape == (n_valid, n_valid)
        expected = K_full[np.ix_(valid_indices, valid_indices)]
        center_kinship(expected)
        np.testing.assert_allclose(
            K,
            expected,
            rtol=1e-12,
            err_msg="Loaded kinship must match the centred submatrix",
        )

    def test_run_end_to_end_with_nan_phenotypes(self, tmp_path: Path) -> None:
        """Full run() with NaN phenotypes triggers early filtering and completes."""
        bfile = _copy_plink_genotypes(tmp_path)
        write_fam(
            tmp_path / "test.fam",
            [1.0 + i * 0.1 for i in range(_N_SAMPLES)],
            missing_at=_NAN_INDICES,
        )
        n_valid = _N_SAMPLES - len(_NAN_INDICES)

        out = tmp_path / "output_e2e"
        out.mkdir()
        config = PipelineConfig(
            bfile=bfile,
            lmm_mode=1,
            output_dir=out,
            check_memory=False,
            show_progress=False,
            save_kinship=False,
            backend="numpy",
        )

        result = PipelineRunner(config).run()

        assert result.n_samples == n_valid, (
            f"Expected {n_valid} samples after NaN filtering, got {result.n_samples}"
        )
        np.testing.assert_array_equal(
            result.analyzed_sample_indices, _valid_indices_excluding()
        )
        assert result.n_snps_tested > 0, "Should test at least some SNPs"

    def test_run_end_to_end_save_kinship_with_nan(self, tmp_path: Path) -> None:
        """Full run() with save_kinship=True and NaN phenotypes.

        Checks sample/SNP counts and the saved full-matrix shape. Numerical
        save/no-save parity is covered in test_kinship_sample_basis.py.
        """
        bfile = _copy_plink_genotypes(tmp_path)
        write_fam(
            tmp_path / "test.fam",
            [1.0 + i * 0.1 for i in range(_N_SAMPLES)],
            missing_at=_NAN_INDICES,
        )
        n_valid = _N_SAMPLES - len(_NAN_INDICES)

        common_kwargs: dict[str, Any] = {
            "bfile": bfile,
            "lmm_mode": 1,
            "check_memory": False,
            "show_progress": False,
        }

        out_no_save = tmp_path / "output_nosave"
        out_no_save.mkdir()
        result_no_save = PipelineRunner(
            PipelineConfig(
                **common_kwargs,
                backend="numpy",
                output_dir=out_no_save,
                save_kinship=False,
            )
        ).run()

        out_save = tmp_path / "output_save"
        out_save.mkdir()
        result_save = PipelineRunner(
            PipelineConfig(
                **common_kwargs,
                backend="numpy",
                output_dir=out_save,
                save_kinship=True,
            )
        ).run()

        assert result_save.n_samples == result_no_save.n_samples == n_valid
        assert result_save.n_snps_tested == result_no_save.n_snps_tested

        K_saved = np.load(out_save / "result.cXX.npy")
        assert K_saved.shape == (_N_SAMPLES, _N_SAMPLES), (
            f"save_kinship must write full ({_N_SAMPLES}, {_N_SAMPLES}) "
            f"kinship for reuse, got {K_saved.shape}"
        )


@pytest.mark.tier1
def test_gk_eigen_uses_centered_analysed_submatrix(tmp_path):
    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)
    phenotype = tmp_path / "phenotype.txt"
    np.savetxt(phenotype, np.r_[-9, np.arange(99)])
    config = PipelineConfig(
        bfile=BFILE,
        phenotype_file=phenotype,
        output_dir=tmp_path,
        write_eigen=True,
        show_progress=False,
    )
    result = compute_kinship(config, 1)
    assert result.eigen_paths is not None
    d, u = (np.load(path) for path in result.eigen_paths)
    kinship = np.load(result.kinship_paths[0])
    assert kinship.shape == (100, 100)
    expected = kinship[1:, 1:].copy()
    center_kinship(expected)
    np.testing.assert_allclose((u * d) @ u.T, expected, atol=1e-10)


@pytest.mark.tier1
@pytest.mark.parametrize(("legacy_text", "ext"), [(False, ".npy"), (True, ".txt")])
def test_gk_mode_2_writes_sxx_filename(tmp_path, legacy_text, ext):
    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)
    config = PipelineConfig(
        bfile=BFILE,
        output_dir=tmp_path,
        output_prefix="std_study",
        legacy_text=legacy_text,
        show_progress=False,
    )
    result = compute_kinship(config, 2)
    expected_path = tmp_path / f"std_study.sXX{ext}"
    assert result.kinship_paths == [expected_path]
    assert expected_path.is_file()
