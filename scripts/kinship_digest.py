"""Bit-exactness digest lever for kinship and eigendecomposition.

``fingerprint.yml`` does not path-match ``src/jamma/kinship/stream.py`` or
``src/jamma/kinship/loco.py``, so
this script is the only bit-exactness gate a kinship change gets. It
self-baselines the same way ``scripts/run-fingerprint.sh`` does for the C
accelerator: there is no committed expected-digest file, because digests
depend on the BLAS backend and the CPU. ``--out`` records ``key -> sha256``
for the current checkout, and ``--diff`` compares two such files, one from
the base and one from the head, built on the same machine. It sets
``MKL_CBWR=COMPATIBLE`` before NumPy loads MKL unless the caller set it,
because without it MKL's eigensolver returns different last bits for one
matrix at different memory addresses, and two runs on an Intel CPU disagree
on the eigen keys.

Key axes (the committed coverage matrix):

- fixture: ``mouse_hs1940``, ``gemma_synthetic``, ``gemma_loco``
- gk mode: ``gk1`` (centered, GEMMA -gk 1), ``gk2`` (standardized, GEMMA -gk 2)
- path: ``inmemory``, ``streaming``, and for LOCO ``loco-single``/``loco-multi``
  (``loco-multi`` forces ``_max_batch_chrs=1`` so both LOCO passes get covered
  without depending on how much RAM the runner machine has)
- chunking: the default chunk, or ``-chunk64`` appended to a streaming or LOCO
  path for 64 SNPs per read. The two smaller fixtures fit one default chunk,
  so only the ``-chunk64`` keys update one accumulator several times.
- sample set: ``all`` (every sample) or ``valid`` (a deterministic subset via
  ``valid_indices``, dropping the last 10% of samples)
- filter: ``unfiltered`` or ``maf0.05``

``<fixture>/gk-eigen/dropped/<matrix>`` covers ``-gk 1 -eigen`` with every tenth
phenotype missing. The kinship file spans every sample. The eigenvalue and
eigenvector files span the analysed samples, because ``-eigen`` restricts the
matrix to them and centres it again.

LOCO keys carry one extra segment, the chromosome name, since
``compute_loco_kinship_streaming`` yields one matrix per chromosome rather than
one matrix for the whole run.

The digest is ``sha256(shape + arr.tobytes())``, so a reshape cannot collide
with a same-byte-count different-shape array.

Usage::

    uv run python scripts/kinship_digest.py --out /tmp/k.json
    uv run python scripts/kinship_digest.py --diff base.json head.json

``--diff`` refuses to compare two files whose header disagrees on BLAS
backend, platform or ``MKL_CBWR``, since that comparison would not mean
anything.
"""

from __future__ import annotations

import os

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")

import sys
import tempfile
from pathlib import Path

import numpy as np
from _digest_common import (
    digest_array,
    digest_matrix_files,
    phenotypes_missing_every_tenth,
    run_cli,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jamma import jlinalg  # noqa: E402
from jamma.genotype.dataset import GenotypeDataset  # noqa: E402
from jamma.kinship import (  # noqa: E402
    compute_kinship_streaming,
    compute_loco_kinship_streaming,
)
from jamma.pipeline_config import PipelineConfig  # noqa: E402
from jamma.pipeline_kinship import compute_kinship  # noqa: E402
from tests.builders import read_plink_genotypes  # noqa: E402
from tests.fixture_paths import LOCO, MOUSE, SYNTHETIC  # noqa: E402
from tests.reference.kinship import (  # noqa: E402
    compute_centered_kinship,
    compute_standardized_kinship,
)

FIXTURES = {
    "mouse_hs1940": MOUSE.bfile,
    "gemma_synthetic": SYNTHETIC.bfile,
    "gemma_loco": LOCO.bfile,
}
LOCO_FIXTURES = {"gemma_loco"}
FILTERS = {"unfiltered": 0.0, "maf0.05": 0.05}
CHUNK_SIZES = {"": 10_000, "-chunk64": 64}
_GK_EIGEN_MATRICES = {"cXX", "eigenD", "eigenU"}


def _valid_indices(n_samples: int) -> np.ndarray:
    n_valid = max(1, n_samples - max(1, n_samples // 10))
    return np.arange(n_valid)


def _kinship_keys(fixture: str, bfile: Path) -> dict[str, str]:
    all_genotypes = read_plink_genotypes(bfile)
    dataset = GenotypeDataset.open_plink(bfile)
    digests: dict[str, str] = {}

    for sample_label, valid_indices in (
        ("all", None),
        ("valid", _valid_indices(dataset.n_samples)),
    ):
        genotypes = (
            all_genotypes if valid_indices is None else all_genotypes[valid_indices, :]
        )
        for filter_label, maf in FILTERS.items():
            key_prefix = f"{fixture}/{sample_label}/{filter_label}"

            k_gk1_mem = compute_centered_kinship(
                genotypes.copy(), maf_threshold=maf, check_memory=False
            )
            digests[f"{key_prefix}/gk1/inmemory"] = digest_array(k_gk1_mem)

            k_gk2_mem = compute_standardized_kinship(
                genotypes.copy(), maf_threshold=maf, check_memory=False
            )
            digests[f"{key_prefix}/gk2/inmemory"] = digest_array(k_gk2_mem)

            for chunk_label, chunk_size in CHUNK_SIZES.items():
                k_gk1_stream = compute_kinship_streaming(
                    dataset,
                    chunk_size=chunk_size,
                    maf_threshold=maf,
                    check_memory=False,
                    show_progress=False,
                    valid_indices=valid_indices,
                )
                digests[f"{key_prefix}/gk1/streaming{chunk_label}"] = digest_array(
                    k_gk1_stream
                )

                k_gk2_stream = compute_kinship_streaming(
                    dataset,
                    chunk_size=chunk_size,
                    maf_threshold=maf,
                    check_memory=False,
                    show_progress=False,
                    valid_indices=valid_indices,
                    mode="standardized",
                )
                digests[f"{key_prefix}/gk2/streaming{chunk_label}"] = digest_array(
                    k_gk2_stream
                )

    return digests


def _loco_keys(fixture: str, bfile: Path) -> dict[str, str]:
    dataset = GenotypeDataset.open_plink(bfile)
    digests: dict[str, str] = {}

    for sample_label, valid_indices in (
        ("all", None),
        ("valid", _valid_indices(dataset.n_samples)),
    ):
        for filter_label, maf in FILTERS.items():
            key_prefix = f"{fixture}/{sample_label}/{filter_label}"

            for path_label, max_batch_chrs in (
                ("loco-single", None),
                ("loco-multi", 1),
            ):
                for chunk_label, chunk_size in CHUNK_SIZES.items():
                    stream = compute_loco_kinship_streaming(
                        dataset,
                        chunk_size=chunk_size,
                        maf_threshold=maf,
                        check_memory=False,
                        show_progress=False,
                        valid_indices=valid_indices,
                        _max_batch_chrs=max_batch_chrs,
                        consumer_gb=0.0,
                    )
                    for chr_name, k_loco in stream:
                        key = f"{key_prefix}/{path_label}{chunk_label}/chr{chr_name}"
                        digests[key] = digest_array(k_loco)

    return digests


def _eigen_keys(fixture: str, bfile: Path) -> dict[str, str]:
    k = compute_centered_kinship(read_plink_genotypes(bfile), check_memory=False)
    eigenvalues, eigenvectors, _ = jlinalg.eigh(k)
    return {
        f"{fixture}/eigen/eigenvalues": digest_array(eigenvalues),
        f"{fixture}/eigen/eigenvector0": digest_array(eigenvectors[:, 0]),
    }


def _gk_eigen_keys(fixture: str, bfile: Path) -> dict[str, str]:
    with tempfile.TemporaryDirectory(prefix="kinship-digest-") as tmp:
        work = Path(tmp)
        config = PipelineConfig(
            bfile=bfile,
            phenotype_file=phenotypes_missing_every_tenth(
                bfile.with_suffix(".fam"), work
            ),
            output_dir=work / "out",
            write_eigen=True,
            check_memory=False,
            show_progress=False,
            no_telemetry=True,
        )
        compute_kinship(config, 1)
        digests = digest_matrix_files(config.output_dir)
        if digests.keys() != _GK_EIGEN_MATRICES:
            raise RuntimeError(
                f"-gk 1 -eigen on {fixture} wrote {sorted(digests)}, "
                f"expected {sorted(_GK_EIGEN_MATRICES)}"
            )
        return {
            f"{fixture}/gk-eigen/dropped/{matrix}": digest
            for matrix, digest in digests.items()
        }


def compute_all_digests() -> dict[str, str]:
    digests: dict[str, str] = {}
    for fixture, bfile in FIXTURES.items():
        digests.update(_kinship_keys(fixture, bfile))
        if fixture in LOCO_FIXTURES:
            digests.update(_loco_keys(fixture, bfile))
        digests.update(_eigen_keys(fixture, bfile))
        digests.update(_gk_eigen_keys(fixture, bfile))
    return digests


def main(argv: list[str] | None = None) -> int:
    return run_cli("kinship_digest", __doc__, compute_all_digests, argv)


if __name__ == "__main__":
    sys.exit(main())
