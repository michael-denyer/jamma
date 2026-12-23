"""Bit-exactness digest lever for the association run path.

``fingerprint.yml`` pins the C kernels and ``kinship_digest.py`` pins
kinship and eigendecomposition; nothing pinned the path from the pipeline's
phenotype loop down to the chunk engine. This script does, self-baselined the
same way: there is no committed expected digest, because the values depend on
the BLAS backend and the CPU. ``--out`` records ``key -> sha256`` for the
current checkout, and ``--diff`` compares a base file against a head file
built on the same machine. Like ``kinship_digest.py``, it sets
``MKL_CBWR=COMPATIBLE`` before NumPy loads MKL unless the caller set it, so
MKL's eigensolver returns the same bits on every run.

Key axes:

- ``pipeline/<backend>/lmm<mode>/<covar>/<snps>``: a full ``PipelineRunner``
  run over ``gemma_synthetic`` with the fixture kinship, for both backends,
  all four ``-lmm`` modes, with and without covariates, and with and without
  a ``-snps`` list (every third SNP). The digest is the ``.assoc.txt`` bytes,
  ``n_snps_tested`` and the PVE pair, so it pins the product the user reads
  and the layer at which the SNP restriction is applied.
- ``pipeline/<backend>/multi``: the same with two phenotype columns, which
  is the branch that preloads genotypes once for the batch runner.
- ``pipeline/loco/<snps>``: the LOCO pipeline over ``gemma_loco``.
- ``pipeline/<backend>/dropped/<kinship>`` and ``pipeline/loco/dropped/<kinship>``:
  ``-lmm 4`` with every tenth phenotype missing, so the kinship matrix has to be
  restricted to the analysed samples and centred again. ``loaded`` reads it from
  a file, ``saved`` computes and saves it over every sample, ``weighted`` adds
  ``-widv`` weights to ``loaded``, and ``built`` accumulates it over the analysed
  samples alone. The digest also covers each ``.npy`` file that the run writes.
- ``api/batch/lmm<mode>/<covar>/<chunk>``: ``run_lmm_association_numpy`` on
  in-memory genotypes, with results kept in memory so the digest covers the
  raw float64 bytes of every statistic rather than the ``.6e`` text.
- ``api/streaming/lmm<mode>/<snps>/<chunk>``: the same for
  ``run_lmm_association_numpy_streaming``.
- ``api/<runner>/dropped``: each runner in mode 4 with every tenth phenotype
  missing and a kinship matrix over every sample.

Usage::

    uv run python scripts/assoc_digest.py --out /tmp/a.json
    uv run python scripts/assoc_digest.py --diff base.json head.json
"""

from __future__ import annotations

import os

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from _digest_common import (
    digest_matrix_files,
    digest_values,
    phenotypes_missing_every_tenth,
    run_cli,
)
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jamma.genotype.dataset import GenotypeDataset  # noqa: E402
from jamma.io.plink import read_fam_phenotypes  # noqa: E402
from jamma.kinship.io import read_kinship_matrix  # noqa: E402
from jamma.lmm import (  # noqa: E402
    AssocResult,
    LmmConfig,
    run_lmm_association_numpy,
    run_lmm_association_numpy_streaming,
)
from jamma.pipeline import PipelineRunner  # noqa: E402
from jamma.pipeline_config import PipelineConfig  # noqa: E402
from tests.builders import read_plink_genotypes  # noqa: E402
from tests.fixture_paths import LOCO, SYNTHETIC  # noqa: E402

BACKENDS = ("numpy", "numpy-streaming")
MODES = (1, 2, 3, 4)


def digest_results(results: list[AssocResult], n_tested: int, pve, pve_se) -> str:
    return digest_values(
        n_tested,
        pve,
        pve_se,
        *(
            field
            for r in results
            for field in (
                r.chr,
                r.rs,
                r.ps,
                r.n_miss,
                r.allele1,
                r.allele0,
                r.af,
                r.beta,
                r.se,
                r.logl_H1,
                r.l_remle,
                r.p_wald,
                r.p_score,
                r.l_mle,
                r.p_lrt,
            )
        ),
    )


def _every_third_snp_file(bfile: Path, dest: Path) -> tuple[Path, np.ndarray]:
    rs = GenotypeDataset.open_plink(bfile).variants.rs
    indices = np.arange(0, len(rs), 3, dtype=np.intp)
    path = dest / "snps.txt"
    path.write_text("".join(f"{rs[i]}\n" for i in indices))
    return path, indices


def _two_phenotype_copy(bfile: Path, dest: Path) -> Path:
    for ext in (".bed", ".bim"):
        shutil.copy(bfile.with_suffix(ext), dest / f"copy{ext}")
    rows = bfile.with_suffix(".fam").read_text().splitlines()
    rng = np.random.default_rng(20260902)
    out = []
    for row in rows:
        cols = row.split()
        second = float(cols[5]) * 0.5 + float(rng.normal())
        out.append("\t".join([*cols[:6], f"{second:.6f}"]))
    (dest / "copy.fam").write_text("\n".join(out) + "\n")
    return dest / "copy"


def _run_pipeline(config: PipelineConfig) -> str:
    result = PipelineRunner(config).run()
    payload: list[Any] = [result.n_snps_tested, result.pve_estimate, result.pve_se]
    for path in result.assoc_paths:
        payload.append(path.read_bytes())
    for matrix, digest in digest_matrix_files(config.output_dir).items():
        payload += [matrix, digest]
    return digest_values(*payload)


def _pipeline_keys(work: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    snps_file, _ = _every_third_snp_file(SYNTHETIC.bfile, work)
    for backend in BACKENDS:
        for mode in MODES:
            for covar_label, covar in (
                ("nocovar", None),
                ("covar", SYNTHETIC.covariates),
            ):
                for snps_label, snps in (("allsnps", None), ("snps3", snps_file)):
                    out = work / f"{backend}-{mode}-{covar_label}-{snps_label}"
                    digests[
                        f"pipeline/{backend}/lmm{mode}/{covar_label}/{snps_label}"
                    ] = _run_pipeline(
                        PipelineConfig(
                            bfile=SYNTHETIC.bfile,
                            kinship_file=SYNTHETIC.kinship,
                            covariate_file=covar,
                            lmm_mode=mode,
                            output_dir=out,
                            snps_file=snps,
                            backend=backend,
                            check_memory=False,
                            show_progress=False,
                            no_telemetry=True,
                        )
                    )

    multi_bfile = _two_phenotype_copy(SYNTHETIC.bfile, work)
    for backend in BACKENDS:
        digests[f"pipeline/{backend}/multi"] = _run_pipeline(
            PipelineConfig(
                bfile=multi_bfile,
                kinship_file=SYNTHETIC.kinship,
                lmm_mode=1,
                output_dir=work / f"{backend}-multi",
                snps_file=snps_file,
                backend=backend,
                phenotype_columns=(1, 2),
                check_memory=False,
                show_progress=False,
                no_telemetry=True,
            )
        )

    loco_snps, _ = _every_third_snp_file(LOCO.bfile, work / "loco")
    for snps_label, snps in (("allsnps", None), ("snps3", loco_snps)):
        digests[f"pipeline/loco/{snps_label}"] = _run_pipeline(
            PipelineConfig(
                bfile=LOCO.bfile,
                lmm_mode=1,
                output_dir=work / f"loco-{snps_label}",
                snps_file=snps,
                loco=True,
                backend="numpy",
                check_memory=False,
                show_progress=False,
                no_telemetry=True,
            )
        )
    return digests


def _dropped_sample_keys(work: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    phenotypes = phenotypes_missing_every_tenth(SYNTHETIC.fam, work)
    n_samples = len(phenotypes.read_text().splitlines())
    weights = work / "weights.txt"
    np.savetxt(weights, np.random.default_rng(20261223).uniform(0.5, 2.0, n_samples))
    runs: dict[str, dict[str, Any]] = {
        "loaded": {"kinship_file": SYNTHETIC.kinship},
        "saved": {"save_kinship": True, "write_eigen": True},
        "weighted": {
            "kinship_file": SYNTHETIC.kinship,
            "weight_file": weights,
            "write_eigen": True,
        },
    }
    for backend in BACKENDS:
        for label, options in runs.items():
            digests[f"pipeline/{backend}/dropped/{label}"] = _run_pipeline(
                PipelineConfig(
                    bfile=SYNTHETIC.bfile,
                    phenotype_file=phenotypes,
                    lmm_mode=4,
                    output_dir=work / f"{backend}-{label}",
                    backend=backend,
                    check_memory=False,
                    show_progress=False,
                    no_telemetry=True,
                    **options,
                )
            )

    loco_phenotypes = phenotypes_missing_every_tenth(LOCO.fam, work / "loco")
    for label, save_kinship in (("built", False), ("saved", True)):
        digests[f"pipeline/loco/dropped/{label}"] = _run_pipeline(
            PipelineConfig(
                bfile=LOCO.bfile,
                phenotype_file=loco_phenotypes,
                lmm_mode=4,
                output_dir=work / f"loco-{label}",
                loco=True,
                save_kinship=save_kinship,
                backend="numpy",
                check_memory=False,
                show_progress=False,
                no_telemetry=True,
            )
        )
    return digests


def _api_keys(work: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    dataset = GenotypeDataset.open_plink(SYNTHETIC.bfile)
    genotypes = read_plink_genotypes(SYNTHETIC.bfile)
    kinship = read_kinship_matrix(SYNTHETIC.kinship, dataset.n_samples)
    phenotypes = read_fam_phenotypes(SYNTHETIC.bfile.with_suffix(".fam"))
    covariates = np.loadtxt(SYNTHETIC.covariates, dtype=np.float64)
    _, snps_indices = _every_third_snp_file(SYNTHETIC.bfile, work / "api")

    for mode in MODES:
        config = LmmConfig(lmm_mode=mode, check_memory=False, show_progress=False)
        for covar_label, covar in (("nocovar", None), ("covar", covariates)):
            for chunk_label, max_chunk in (("onechunk", None), ("chunk64", 64)):
                run = run_lmm_association_numpy(
                    genotypes,
                    phenotypes,
                    kinship.copy(),
                    dataset.variants,
                    covariates=covar,
                    config=config,
                    max_chunk_size=max_chunk,
                )
                digests[f"api/batch/lmm{mode}/{covar_label}/{chunk_label}"] = (
                    digest_results(run.associations, run.n_tested, run.pve, run.pve_se)
                )
        for snps_label, snps in (("allsnps", None), ("snps3", snps_indices)):
            for chunk_label, chunk in (("default", None), ("chunk64", 64)):
                run = run_lmm_association_numpy_streaming(
                    dataset,
                    phenotypes,
                    kinship.copy(),
                    chunk_size=chunk,
                    snps_indices=snps,
                    config=config,
                )
                digests[f"api/streaming/lmm{mode}/{snps_label}/{chunk_label}"] = (
                    digest_results(run.associations, run.n_tested, run.pve, run.pve_se)
                )

    phenotypes[::10] = np.nan
    config = LmmConfig(lmm_mode=4, check_memory=False, show_progress=False)
    batch = run_lmm_association_numpy(
        genotypes, phenotypes, kinship.copy(), dataset.variants, config=config
    )
    streaming = run_lmm_association_numpy_streaming(
        dataset, phenotypes, kinship.copy(), config=config
    )
    for runner, run in (("batch", batch), ("streaming", streaming)):
        digests[f"api/{runner}/dropped"] = digest_results(
            run.associations, run.n_tested, run.pve, run.pve_se
        )
    return digests


def compute_all_digests() -> dict[str, str]:
    logger.remove()
    with tempfile.TemporaryDirectory(prefix="assoc-digest-") as tmp:
        work = Path(tmp)
        (work / "loco").mkdir()
        (work / "api").mkdir()
        digests = _pipeline_keys(work)
        digests.update(_dropped_sample_keys(work))
        digests.update(_api_keys(work))
    return digests


def main(argv: list[str] | None = None) -> int:
    return run_cli("assoc_digest", __doc__, compute_all_digests, argv)


if __name__ == "__main__":
    sys.exit(main())
