"""Observable cache I/O, work and results of restricted LOCO scans."""

import errno
import json
import re
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

from jamma import gwas
from jamma.genotype.dataset import GenotypeDataset
from jamma.io import read_fam_phenotypes
from jamma.lmm.loco import LocoConfig, run_lmm_loco
from jamma.lmm.schema import LmmConfig
from tests.fixture_paths import LOCO, MOUSE
from tests.support import require_fixture

pytestmark = pytest.mark.tier0


def test_cache_shortfall_stops_gwas_before_kinship(tmp_path, monkeypatch):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    panel = tmp_path / "panel.txt"
    panel.write_text("rs0350\n")
    cache = tmp_path / "scratch" / "cache"
    output = tmp_path / "result.assoc.txt"
    output.write_bytes(b"previous result")
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=42_000))
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    try:
        with pytest.raises(OSError) as failure:
            gwas(
                LOCO.bfile,
                loco=True,
                snps_file=panel,
                eigen_dir=cache,
                cache_eigen=True,
                output_dir=tmp_path,
                no_telemetry=True,
            )
    finally:
        logger.remove(sink)
    assert failure.value.errno == errno.ENOSPC
    message = str(failure.value)
    assert str(cache) in message
    assert "1 eigenpair" in message
    assert "bytes required" in message
    assert "42,000 bytes free" in message
    assert not any(
        "Computing LOCO Kinship" in m or "eigendecomposing..." in m for m in messages
    )
    assert output.read_bytes() == b"previous result"
    assert not list(cache.rglob("*"))


def test_cache_space_counts_only_missing_pairs_on_analysed_samples(
    tmp_path, monkeypatch
):
    """Only the miss needs space. Independent MKL solves can round differently."""
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    phenotypes[::5] = np.nan
    loco = LocoConfig(cache_eigen=True, eigen_dir=tmp_path, snps_indices=np.array([2]))
    first = run_lmm_loco(dataset, phenotypes, loco=loco)
    usage = shutil.disk_usage(tmp_path)
    free = 0
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=free))
    hit = run_lmm_loco(dataset, phenotypes, loco=loco)
    assert hit.associations == first.associations
    mixed = replace(loco, snps_indices=np.array([2, 202]))
    with pytest.raises(OSError, match="1 eigenpair"):
        run_lmm_loco(dataset, phenotypes, loco=mixed)
    read_only = run_lmm_loco(dataset, phenotypes, loco=replace(mixed, cache_eigen=None))
    assert len(list(tmp_path.glob("*.eigenU.npy"))) == 1
    free = 60_000
    filled = run_lmm_loco(dataset, phenotypes, loco=mixed)
    assert len(list(tmp_path.glob("*.eigenU.npy"))) == 2
    reused, solved = filled.associations
    previous, unsaved = read_only.associations
    assert reused == previous == first.associations[0]
    actual, expected = asdict(solved), asdict(unsaved)
    for field in ("beta", "se", "logl_H1", "l_remle", "p_wald"):
        assert actual.pop(field) == pytest.approx(
            expected.pop(field), rel=1e-12, abs=1e-14
        ), field
    assert actual == expected
    free = 0
    assert (
        run_lmm_loco(dataset, phenotypes, loco=mixed).associations
        == filled.associations
    )
    with pytest.raises(OSError, match="3 eigenpairs"):
        run_lmm_loco(
            dataset,
            phenotypes,
            loco=replace(loco, cache_eigen=False, write_eigen=True),
        )


def test_legacy_cache_needs_space_for_text_and_binary_sidecars(tmp_path, monkeypatch):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=170_000))
    with pytest.raises(OSError, match="1 eigenpair"):
        run_lmm_loco(
            GenotypeDataset.open_plink(LOCO.bfile),
            read_fam_phenotypes(LOCO.fam),
            loco=LocoConfig(
                cache_eigen=True,
                eigen_dir=tmp_path,
                legacy_text=True,
                snps_indices=np.array([2]),
            ),
        )
    assert not list(tmp_path.glob("*.eigen*"))


@pytest.mark.parametrize(
    "panel, cache_eigen", [([2], None), ([2], True), ([2, 350], None)]
)
def test_legacy_hits_do_not_replace_sidecars(tmp_path, panel, cache_eigen):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    loco = LocoConfig(
        eigen_dir=tmp_path,
        cache_eigen=True,
        legacy_text=True,
        snps_indices=np.array([2]),
    )
    original = run_lmm_loco(dataset, phenotypes, loco=loco)
    next(tmp_path.glob("*.eigenU.npy")).unlink()
    next(tmp_path.glob("*.eigenD.npy")).write_bytes(b"truncated")
    saved = {path: path.read_bytes() for path in tmp_path.iterdir()}

    result = run_lmm_loco(
        dataset,
        phenotypes,
        loco=replace(loco, cache_eigen=cache_eigen, snps_indices=np.array(panel)),
    )
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == saved
    assert result.n_tested == len(panel)
    assert result.associations[0].beta == pytest.approx(original.associations[0].beta)


def test_cache_and_saved_kinship_share_free_space_across_directories(
    tmp_path, monkeypatch
):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=280_000))
    with pytest.raises(OSError, match=r"1 eigenpair.*3 kinship matrices"):
        run_lmm_loco(
            GenotypeDataset.open_plink(LOCO.bfile),
            read_fam_phenotypes(LOCO.fam),
            loco=LocoConfig(
                cache_eigen=True,
                eigen_dir=tmp_path / "cache",
                kinship_output_dir=tmp_path / "kinship",
                snps_indices=np.array([2]),
            ),
        )
    assert not list(tmp_path.rglob("*.npy"))


@pytest.mark.parametrize("save_kinship", [False, True])
def test_legacy_space_counts_the_fallback_writer_scratch(
    tmp_path, monkeypatch, save_kinship
):
    """Without the native formatter, a text matrix is first copied to float64.

    An eigenvector copy fits in the space its sidecar takes later, but a saved
    kinship has no sidecar, so its copy needs space of its own.
    """
    require_fixture(MOUSE.bed, MOUSE.bim, MOUSE.fam)
    dataset = GenotypeDataset.open_plink(MOUSE.bfile)
    phenotypes = read_fam_phenotypes(MOUSE.fam)
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=0))
    loco = LocoConfig(
        cache_eigen=True,
        eigen_dir=tmp_path / "cache",
        kinship_output_dir=tmp_path / "kinship" if save_kinship else None,
        legacy_text=True,
        snps_indices=np.array([0]),
    )

    def required() -> int:
        with pytest.raises(OSError, match="bytes required") as failure:
            run_lmm_loco(dataset, phenotypes, loco=loco)
        found = re.search(r"about ([\d,]+) bytes required", str(failure.value))
        assert found is not None
        return int(found[1].replace(",", ""))

    monkeypatch.setattr("jamma.io.matrix_writer.native_formatter", lambda: object())
    native = required()
    monkeypatch.setattr("jamma.io.matrix_writer.native_formatter", lambda: None)
    scratch = 8 * dataset.n_samples**2 if save_kinship else 0
    assert required() == native + scratch
    assert not list(tmp_path.rglob("*.txt"))


def test_restricted_scan_can_populate_reuse_and_bypass_one_chromosome(
    tmp_path: Path,
) -> None:
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    panel = tmp_path / "panel.txt"
    panel.write_text("rs0350\n")
    cache = tmp_path / "cache"

    def scan(name: str, *, cache_eigen: bool) -> tuple[bytes, list[str]]:
        messages: list[str] = []
        sink = logger.add(messages.append, format="{message}")
        try:
            result = gwas(
                LOCO.bfile,
                loco=True,
                snps_file=panel,
                eigen_dir=cache,
                cache_eigen=cache_eigen,
                output_dir=tmp_path / name,
                no_telemetry=True,
            )
        finally:
            logger.remove(sink)
        assert result.n_snps_tested == 1
        return (tmp_path / name / "result.assoc.txt").read_bytes(), messages

    cold, work = scan("cold", cache_eigen=True)
    assert b"rs0350" in cold
    assert sum("eigendecomposing..." in msg for msg in work) == 1
    assert len(list(cache.rglob("*.eigenU.npy"))) == 1
    saved = {path: path.read_bytes() for path in cache.iterdir()}
    warm, work = scan("warm", cache_eigen=True)
    assert warm == cold
    assert any("LOCO workers: 0 (cached eigenpairs)" in msg for msg in work)
    uncached, work = scan("uncached", cache_eigen=False)
    assert uncached == cold
    assert sum("eigendecomposing..." in msg for msg in work) == 1
    assert {path: path.read_bytes() for path in cache.iterdir()} == saved


def test_cached_panel_reads_only_selected_columns_and_keeps_global_ids(
    tmp_path: Path,
) -> None:
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    phenotypes[::9] = np.nan
    config = LmmConfig(check_memory=False, show_progress=False, maf_threshold=0.2)
    panel = np.array([2, 84, 202, 350, 489])
    cold = run_lmm_loco(
        dataset,
        phenotypes,
        config=config,
        loco=LocoConfig(write_eigen=True, eigen_dir=tmp_path, snps_indices=panel),
    )
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    try:
        warm = run_lmm_loco(
            dataset,
            phenotypes,
            config=config,
            loco=LocoConfig(eigen_dir=tmp_path, snps_indices=panel),
        )
    finally:
        logger.remove(sink)
    assert [row.rs for row in warm.associations] == [
        "rs0002",
        "rs0202",
        "rs0350",
        "rs0489",
    ]
    assert warm.associations == cold.associations
    assert (warm.pve, warm.pve_se) == (cold.pve, cold.pve_se)
    assert [
        int(m.split()[1])
        for m in messages
        if m.startswith("Reading ") and " SNPs in " in m
    ] == [5, 1, 1, 2]


@pytest.mark.parametrize("existing", [[2, 350], [202]])
def test_unrestricted_run_fills_only_missing_pairs_in_order(
    tmp_path, existing, monkeypatch
):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    monkeypatch.setenv("JAMMA_LOCO_WORKERS", "2")
    expected = run_lmm_loco(dataset, phenotypes)
    run_lmm_loco(
        dataset,
        phenotypes,
        loco=LocoConfig(
            cache_eigen=True, eigen_dir=tmp_path, snps_indices=np.array(existing)
        ),
    )
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    try:
        filled = run_lmm_loco(
            dataset, phenotypes, loco=LocoConfig(cache_eigen=True, eigen_dir=tmp_path)
        )
    finally:
        logger.remove(sink)
    assert sum("eigendecomposing..." in msg for msg in messages) == 3 - len(existing)
    assert any(f"LOCO matrices: {3 - len(existing)}" in msg for msg in messages)
    assert len(list(tmp_path.glob("*.eigenU.npy"))) == 3
    assert [r.rs for r in filled.associations] == [r.rs for r in expected.associations]
    np.testing.assert_allclose(
        [r.beta for r in filled.associations],
        [r.beta for r in expected.associations],
        rtol=1e-10,
        atol=1e-14,
    )
    assert (filled.pve, filled.pve_se) == pytest.approx((expected.pve, expected.pve_se))
    warm = run_lmm_loco(dataset, phenotypes, loco=LocoConfig(eigen_dir=tmp_path))
    assert warm.associations == filled.associations


HEADER_DAMAGE = {
    "header_brace": (b"}", b" "),
    "header_key": (b" 'shape'", b"b'shape'"),
    "header_sign": (b"'shape': (", b"'shape':(-"),
    "header_dtype": (b"<f8", b",f8"),
}


@pytest.mark.parametrize(
    "damage",
    ["truncate", *HEADER_DAMAGE, "shape", "missing", "manifest", "wrong_member"],
)
def test_repair_one_bad_chromosome_keeps_its_neighbor(tmp_path, damage):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    loco = LocoConfig(
        cache_eigen=True, eigen_dir=tmp_path, snps_indices=np.array([2, 350])
    )
    expected = run_lmm_loco(dataset, phenotypes, loco=loco)
    manifest = tmp_path / "result.loco.chr3.cache_manifest.json"
    neighbor = tmp_path / "result.loco.chr1.cache_manifest.json"
    original, preserved = manifest.read_bytes(), neighbor.read_bytes()
    record = json.loads(original)
    vector = tmp_path / record["artifacts"]["3"]["eigenU"]
    if damage == "truncate":
        vector.write_bytes(vector.read_bytes()[:-8])
    elif damage in HEADER_DAMAGE:
        good, bad = HEADER_DAMAGE[damage]
        assert good in vector.read_bytes()[:128]
        vector.write_bytes(vector.read_bytes().replace(good, bad, 1))
    elif damage == "shape":
        np.save(vector, np.eye(3))
    elif damage == "missing":
        vector.unlink()
    elif damage == "manifest":
        manifest.write_text("{")
    else:
        record["artifacts"]["3"]["eigenU"] = json.loads(preserved)["artifacts"]["1"][
            "eigenU"
        ]
        manifest.write_text(json.dumps(record))
    repaired = run_lmm_loco(dataset, phenotypes, loco=loco)
    np.testing.assert_allclose(
        [r.beta for r in repaired.associations],
        [r.beta for r in expected.associations],
        rtol=1e-10,
        atol=1e-14,
    )
    assert manifest.read_bytes() != original
    assert neighbor.read_bytes() == preserved


@pytest.mark.parametrize("panel", [[2], [2, 350]], ids=["all-hits", "mixed"])
@pytest.mark.parametrize("damage", ["not finite", "too few samples"])
def test_unreadable_hit_names_its_chromosome_and_files(tmp_path, panel, damage):
    """Both damages pass the size checks a hit gets before the run reads it."""
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    loco = LocoConfig(
        cache_eigen=True,
        eigen_dir=tmp_path,
        legacy_text=damage == "too few samples",
        snps_indices=np.array([2]),
    )
    run_lmm_loco(dataset, phenotypes, loco=loco)
    record = json.loads((tmp_path / "result.loco.chr1.cache_manifest.json").read_text())
    values, vectors = (
        tmp_path / record["artifacts"]["1"][member] for member in ("eigenD", "eigenU")
    )
    if damage == "not finite":
        np.save(values, np.full(dataset.n_samples, np.nan))
    else:
        for sidecar in tmp_path.glob("*.npy"):
            sidecar.unlink()
        np.savetxt(values, np.ones(3))
        np.savetxt(vectors, np.eye(3))

    with pytest.raises(ValueError, match="chromosome 1") as failure:
        run_lmm_loco(
            dataset,
            phenotypes,
            loco=replace(loco, cache_eigen=None, snps_indices=np.array(panel)),
        )
    assert str(values) in str(failure.value)
    assert str(vectors) in str(failure.value)


@pytest.mark.parametrize("change", ["mask", "ids", "bim", "maf", "miss", "ksnps"])
def test_changed_inputs_invalidate_even_a_single_cached_chromosome(tmp_path, change):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    prefix = tmp_path / "study"
    for source in (LOCO.bed, LOCO.bim, LOCO.fam):
        shutil.copyfile(source, prefix.with_suffix(source.suffix))
    phenotypes = read_fam_phenotypes(LOCO.fam)
    config = LmmConfig(show_progress=False)
    loco = LocoConfig(
        cache_eigen=True, eigen_dir=tmp_path, snps_indices=np.array([350])
    )
    run_lmm_loco(
        GenotypeDataset.open_plink(prefix), phenotypes, config=config, loco=loco
    )
    manifest = tmp_path / "result.loco.chr3.cache_manifest.json"
    original = manifest.read_bytes()
    if change == "mask":
        phenotypes[0] = np.nan
    elif change == "ids":
        fam = prefix.with_suffix(".fam")
        fam.write_text(fam.read_text().replace("IND000", "different"))
    elif change == "bim":
        bim = prefix.with_suffix(".bim")
        bim.write_text(bim.read_text().replace("1\trs0000", "3\trs0000"))
    elif change == "maf":
        config = replace(config, maf_threshold=0.15)
    elif change == "miss":
        config = replace(config, miss_threshold=0.02)
    else:
        loco = replace(loco, ksnps_indices=np.arange(0, 500, 2))
    run_lmm_loco(
        GenotypeDataset.open_plink(prefix), phenotypes, config=config, loco=loco
    )
    assert manifest.read_bytes() != original


def test_read_only_mixed_run_and_explicit_kinship_output(tmp_path, monkeypatch):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    cache = tmp_path / "cache"
    loco = LocoConfig(cache_eigen=True, eigen_dir=cache, snps_indices=np.array([2]))
    run_lmm_loco(dataset, phenotypes, loco=loco)
    before = set(cache.iterdir())
    read_only = replace(loco, cache_eigen=None, snps_indices=np.array([3, 350]))
    mixed = run_lmm_loco(dataset, phenotypes, loco=read_only)
    assert [r.rs for r in mixed.associations] == ["rs0003", "rs0350"]
    assert set(cache.iterdir()) == before
    usage = shutil.disk_usage(tmp_path)
    free = 2 * dataset.n_samples**2 * 8
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda path: type(usage)(usage.total, usage.total - free, free),
    )
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    try:
        saved = run_lmm_loco(
            dataset,
            phenotypes,
            loco=replace(loco, kinship_output_dir=tmp_path, snps_indices=np.array([3])),
        )
    finally:
        logger.remove(sink)
    assert any("LOCO workers: 0" in msg for msg in messages)
    assert any("stage 3 matrices" in msg for msg in messages)
    assert saved.associations == mixed.associations[:1]
    assert set(cache.iterdir()) == before
    assert len(list(tmp_path.glob("*.cXX.chr*.npy"))) == 3


def test_failed_chromosome_publish_keeps_previous_pair(tmp_path):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    phenotypes = read_fam_phenotypes(LOCO.fam)
    loco = LocoConfig(cache_eigen=True, eigen_dir=tmp_path, snps_indices=np.array([2]))
    original = run_lmm_loco(dataset, phenotypes, loco=loco)
    manifest = tmp_path / "result.loco.chr1.cache_manifest.json"
    prior = manifest.read_bytes()
    (tmp_path / "result.loco.chr3.cache_manifest.json").mkdir()
    with pytest.raises(OSError):
        run_lmm_loco(
            dataset,
            phenotypes,
            loco=replace(loco, snps_indices=np.array([2, 350])),
        )
    assert manifest.read_bytes() == prior
    assert (
        run_lmm_loco(dataset, phenotypes, loco=loco).associations
        == original.associations
    )
