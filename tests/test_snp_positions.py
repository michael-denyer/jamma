"""Restrictions have one meaning at reader, runner and cache boundaries."""

import hashlib

import numpy as np
import pytest

from jamma.genotype.dataset import GenotypeDataset
from jamma.io import read_fam_phenotypes
from jamma.lmm.eigen_cache import compute_eigen_cache_key
from jamma.lmm.loco import LocoConfig, run_lmm_loco
from jamma.lmm.runner_numpy_streaming import run_lmm_association_numpy_streaming
from jamma.lmm.schema import LmmConfig
from tests.fixture_paths import LOCO
from tests.support import require_fixture

pytestmark = pytest.mark.tier0


@pytest.fixture
def dataset():
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    return GenotypeDataset.open_plink(LOCO.bfile)


def _key(dataset, columns):
    return compute_eigen_cache_key(
        dataset,
        maf_threshold=0.01,
        miss_threshold=0.05,
        valid_mask=np.ones(dataset.n_samples, dtype=bool),
        ksnps_indices=columns,
    )


@pytest.mark.parametrize(
    "raw",
    [
        np.array([2.5]),
        np.array([True, False]),
        np.array([[1]]),
        np.array([True], dtype=object),
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([2**64 - 1], dtype=np.uint64),
    ],
)
def test_all_position_boundaries_reject_lossy_conversion(dataset, raw):
    with pytest.raises(ValueError, match="integer"):
        LocoConfig(ksnps_indices=raw)
    with pytest.raises(ValueError, match="integer"):
        LocoConfig(snps_indices=raw)
    with pytest.raises(ValueError, match="integer"):
        _key(dataset, raw)
    with pytest.raises(ValueError, match="integer"):
        list(dataset.blocks(2, columns=raw))
    with pytest.raises(ValueError, match="integer"):
        run_lmm_association_numpy_streaming(
            dataset,
            read_fam_phenotypes(LOCO.fam),
            kinship=np.eye(dataset.n_samples),
            config=LmmConfig(show_progress=False),
            snps_indices=raw,
        )


@pytest.mark.parametrize("panel", [[0], [1], [0, 1]])
def test_cache_does_not_reuse_ambiguous_legacy_mask_key(dataset, panel):
    legacy = hashlib.sha256(np.array(panel, dtype=np.int64).tobytes()).hexdigest()
    key, components = _key(dataset, np.array(panel))
    assert components["ksnps"] != legacy
    assert key == _key(dataset, np.array(panel[::-1] + panel))[0]


def test_cold_and_warm_restrictions_are_owned_and_equivalent(dataset, tmp_path):
    a = np.array([2])
    panel = np.arange(0, dataset.n_variants, 2)
    loco = LocoConfig(
        snps_indices=a, ksnps_indices=panel, eigen_dir=tmp_path, write_eigen=True
    )
    panel[:] = 0
    y = read_fam_phenotypes(LOCO.fam)
    config = LmmConfig(show_progress=False)
    computed = run_lmm_loco(dataset, y, config=config, loco=loco)
    for offset in (0, 1):
        with pytest.raises(ValueError, match="integer"):
            run_lmm_loco(
                dataset,
                y,
                config=config,
                loco=LocoConfig(
                    eigen_dir=tmp_path,
                    ksnps_indices=np.arange(dataset.n_variants) % 2 == offset,
                ),
            )
    with pytest.raises(ValueError, match="out of range"):
        _key(dataset, np.array([dataset.n_variants]))
    cached = run_lmm_loco(
        dataset,
        y,
        config=config,
        loco=LocoConfig(
            eigen_dir=tmp_path,
            snps_indices=a,
            ksnps_indices=np.arange(0, dataset.n_variants, 2)[::-1],
        ),
    )
    assert cached.associations[0].p_wald == pytest.approx(
        computed.associations[0].p_wald
    )
    result = run_lmm_association_numpy_streaming(
        dataset, y, kinship=np.eye(dataset.n_samples), config=config, snps_indices=a
    )
    assert [r.rs for r in result.associations] == ["rs0002"]
    assert a.flags.writeable
    assert not np.shares_memory(a, loco.snps_indices)
