"""The LOCO-only half of run_lmm_loco's configuration.

Its own module for the same reason ``pipeline_config`` is: this is data, and
``loco`` is behaviour. Eigen member names belong to
:class:`~jamma.lmm.eigen_io.EigenGeneration`, not to this config.

``jamma.lmm.loco`` re-exports both names, so ``from jamma.lmm.loco import
LocoConfig`` keeps working — that is the path ``jamma.pipeline`` and
``jamma.lmm.__init__`` use.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jamma.genotype.dataset import GenotypeDataset
from jamma.genotype.snp_filter import validate_snp_indices
from jamma.kinship.io import loco_kinship_path
from jamma.lmm.association_plan import ExecutableAssociationPlan
from jamma.lmm.genotype_source import SampleBasis
from jamma.lmm.prepare_common import AnalysedPhenotype
from jamma.lmm.schema import LmmConfig


@dataclass(frozen=True)
class LocoConfig:
    """LOCO-specific options for :func:`run_lmm_loco`.

    The nine numerical knobs shared with every other runner live in
    ``LmmConfig``; these are the ones only LOCO has — where kinship and eigen
    artefacts are written, which SNPs take part, and the streaming chunk width.

    SNP restrictions are immutable, owned vectors of column positions.

    Attributes:
        kinship_output_dir: Directory for K_loco files. Set it to write each
            chromosome's K_loco to disk; None writes none.
        prefix: Filename prefix shared by K_loco, eigen and manifest files.
        snps_indices: Global indices of SNPs to test. None tests all.
        ksnps_indices: Global indices of SNPs used to build kinship. None
            uses all.
        col_chunk_size: Widest SNP chunk for association. Kinship and SNP
            statistics use their own chunk width.
        write_eigen: Rebuild the complete eigen cache.
        cache_eigen: True reuses and fills missing pairs. False bypasses the
            cache. None allows read-only reuse when eigen_dir is set.
        eigen_dir: Directory for eigen files. Required for either write mode.
        legacy_text: Write kinship and eigen files as GEMMA text rather than
            .npy.
        info_threshold: Minimum imputation INFO over the analysed samples,
            for kinship and association SNPs alike. 0.0 disables the filter.
    """

    kinship_output_dir: Path | None = None
    prefix: str = "result"
    snps_indices: np.ndarray | None = None
    ksnps_indices: np.ndarray | None = None
    col_chunk_size: int = 5_000
    write_eigen: bool = False
    eigen_dir: Path | None = None
    legacy_text: bool = False
    info_threshold: float = 0.0
    cache_eigen: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "snps_indices",
            validate_snp_indices(self.snps_indices, None, "snps_indices"),
        )
        object.__setattr__(
            self,
            "ksnps_indices",
            validate_snp_indices(
                self.ksnps_indices, None, "ksnps_indices", kinship=True
            ),
        )
        if self.cache_eigen and self.write_eigen:
            raise ValueError("cache_eigen and write_eigen are mutually exclusive")
        if self.cache_eigen and self.eigen_dir is None:
            raise ValueError("cache_eigen=True requires eigen_dir to be set")
        if self.write_eigen and self.eigen_dir is None:
            raise ValueError(
                "write_eigen=True requires eigen_dir to be set. "
                "Pass eigen_dir=<directory> alongside write_eigen=True."
            )
        if self.col_chunk_size <= 0:
            raise ValueError(
                f"col_chunk_size must be positive, got {self.col_chunk_size}"
            )

    @property
    def artifact_suffix(self) -> str:
        """Extension for kinship and eigen artifacts: .txt for GEMMA, else .npy."""
        return ".txt" if self.legacy_text else ".npy"

    def kinship_path(self, chr_name: str) -> Path:
        """Path for one chromosome's LOCO kinship matrix.

        Raises:
            ValueError: If ``kinship_output_dir`` is None, ``chr_name`` is
                unsafe, or the resolved path escapes ``kinship_output_dir``.
        """
        if self.kinship_output_dir is None:
            raise ValueError(
                "kinship_path() requires kinship_output_dir, which is None"
            )
        return loco_kinship_path(
            self.kinship_output_dir,
            self.prefix,
            chr_name,
            legacy_text=self.legacy_text,
        )


DEFAULT_LOCO_CONFIG = LocoConfig()
"""The all-defaults LOCO config, shared as run_lmm_loco's default argument.

LocoConfig is frozen, so one instance is safe to share.
"""


@dataclass(frozen=True, slots=True)
class LocoRun:
    """One LOCO run, resolved once and read by every stage below it.

    Attributes:
        dataset: The genotypes, opened once; its rows are the ones
            ``samples.valid_mask`` indexes.
        samples: The phenotype and covariates over the analysed samples; its
            ``valid_mask`` indexes the dataset rows.
        config: Numerical settings shared with every other runner.
        loco: LOCO-only settings.
        execution: The association plan, with its kinship shape resolved.

    Raises:
        ValueError: If ``execution`` resolves no kinship shape or plans chunks
            wider than ``loco.col_chunk_size``, or a SNP index falls outside
            ``dataset``.
    """

    dataset: GenotypeDataset
    samples: AnalysedPhenotype
    config: LmmConfig
    loco: LocoConfig
    execution: ExecutableAssociationPlan

    def __post_init__(self) -> None:
        if self.execution.kinship is None:
            raise ValueError("LOCO needs a plan with its kinship shape resolved")
        chunk_size = self.execution.conservative_chunks.chunk_size
        if chunk_size > self.loco.col_chunk_size:
            raise ValueError(
                f"execution plans {chunk_size}-SNP chunks but "
                f"loco.col_chunk_size is {self.loco.col_chunk_size}"
            )
        n_snps = self.dataset.n_variants
        validate_snp_indices(self.loco.snps_indices, n_snps)
        validate_snp_indices(self.loco.ksnps_indices, n_snps, "-ksnps", kinship=True)

    @property
    def basis(self) -> SampleBasis:
        """The analysed samples among the dataset rows."""
        return SampleBasis.from_mask(self.samples.valid_mask)
