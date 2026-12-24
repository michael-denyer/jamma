"""Memory ceilings include the arrays alive between statistics and computation."""

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

from jamma.core import memory
from jamma.genotype.dataset import GenotypeDataset, GenotypeEncoding
from jamma.genotype.snp_stats import SnpFilterSpec, SnpStats, filter_snp_stats
from jamma.genotype.variants import SnpMeta
from jamma.kinship.loco import compute_loco_kinship_streaming
from jamma.lmm.association_plan import plan_association
from jamma.lmm.genotype_source import SampleBasis
from jamma.lmm.runner_numpy import prepare_genotypes
from jamma.lmm.schema import LmmConfig
from jamma.pipeline_config import PipelineConfig
from jamma.pipeline_memory import memory_preflight
from jamma.pipeline_plan import StandardAnalysisPlan, resolve_analysis_plan
from tests.fixture_paths import LOCO
from tests.support import require_fixture

pytestmark = pytest.mark.tier0


def _bytes(*records):
    arrays = [
        a
        for obj in records
        for f in fields(obj)
        if isinstance(a := getattr(obj, f.name), np.ndarray)
    ]
    return sum(a.nbytes for a in arrays)


@pytest.mark.parametrize("backend", ["numpy-streaming", "loco"])
def test_live_selection_fits_entire_quote(backend):
    n, m = 100, 2_000_000
    stats = SnpStats(np.ones(m), np.zeros(m, dtype=np.intp), np.full(m, 0.25), n)
    selected = filter_snp_stats(stats, SnpFilterSpec(0.01, 0.05))
    plan = plan_association(
        n,
        m,
        backend=backend,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
        config=LmmConfig(mem_budget=0.12),
        max_chunk_size=5000,
    )
    quote = plan.price(eigen="loco-cache" if backend == "loco" else None)
    assert quote.total_peak_gb * 1e9 >= _bytes(stats, selected)
    with pytest.raises(MemoryError):
        plan.require(quote, available_gb=8.0, operation="selection")


def test_explicit_batch_can_narrow_after_kinship_reuse():
    budget_gb = memory.budget_needed_gb(0.9)
    config = PipelineConfig(
        bfile=Path("dimensions-only"), backend="numpy", mem_budget=budget_gb
    )
    raw = plan_association(
        1000,
        100000,
        config=config.lmm_config(),
        backend=config.backend,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )
    analysis = resolve_analysis_plan(
        config, execution=raw, snps_indices=None, ksnps_indices=None
    )
    assert isinstance(analysis, StandardAnalysisPlan)
    best, driver = memory_preflight(analysis, check_memory=True)
    assert best.execution.summary.mode == "batch"
    assert best.execution.reuse_kinship_stats
    assert best.execution.price(eigen=driver).total_peak_gb <= 0.9


@pytest.mark.parametrize("width", [25, 73])
def test_one_bed_session_per_loco_pass(width):
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)

    def matrices(cap):
        return compute_loco_kinship_streaming(
            dataset,
            chunk_size=width,
            consumer_gb=0,
            show_progress=False,
            _max_batch_chrs=cap,
        ).materialize()

    reference = matrices(3)
    messages = []
    sink = logger.add(messages.append, format="{message}")
    try:
        actual = matrices(1)
    finally:
        logger.remove(sink)
    assert actual.keys() == reference.keys()
    for chromosome in reference:
        np.testing.assert_array_equal(actual[chromosome], reference[chromosome])
    assert sum(line.startswith("Reading ") and "SNPs" in line for line in messages) == 3


def test_single_survivor_on_unrequested_chromosome_is_still_invalid():
    require_fixture(LOCO.bed, LOCO.bim, LOCO.fam)
    dataset = GenotypeDataset.open_plink(LOCO.bfile)
    stream = compute_loco_kinship_streaming(
        dataset,
        consumer_gb=0,
        show_progress=False,
        ksnps_indices=dataset.partitions["1"],
        output_chromosomes={"2"},
    )
    with pytest.raises(ValueError, match=r"all .* filtered SNPs"):
        stream.materialize()


def test_loco_sink_exceeds_small_kinship_budget():
    from jamma.kinship.loco import loco_retained_set, plan_loco_passes

    retained = loco_retained_set(100, 100, 10000, n_snps=2_000_000)
    passes = plan_loco_passes(
        retained, 0.0, 3, 8.0, budget_gb=0.04, max_batch_chrs=None
    )
    assert retained.statistics_gb >= 0.08
    assert not memory.admits(passes.required_gb, available_gb=8.0, budget_gb=0.04)


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("reuse", [False, True])
def test_fit_selects_first_feasible_policy_and_widest_geometry(auto, reuse):
    from dataclasses import replace

    from jamma.lmm.association_plan import ExecutionPlan, fit_standard_plan

    raw = plan_association(
        25,
        31,
        backend="numpy",
        n_phenotypes=3,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
        max_chunk_size=13,
        stats_block_size=3,
        defer_sizing=True,
    )
    raw = replace(raw, reuse_kinship_stats=reuse)
    candidates = [
        replace(
            raw,
            summary=mode,
            reuse_kinship_stats=keep,
            phenotype_group_size=group,
            conservative_chunks=raw.conservative_chunks.cap_width(31, width),
        )
        for mode in (
            [raw.summary, ExecutionPlan("streaming", "test")] if auto else [raw.summary]
        )
        for keep in ([True, False] if reuse else [False])
        for width in range(raw.conservative_chunks.chunk_size, 0, -1)
        for group in (3, 2, 1)
    ]
    peaks = [p.price(eigen=None).total_peak_gb for p in candidates]
    for cap in (min(peaks) - 1e-12, min(peaks), max(peaks), *(peaks[::13])):
        expected = next(
            (p for p, peak in zip(candidates, peaks, strict=True) if peak <= cap), None
        )
        actual = fit_standard_plan(
            replace(raw, mem_budget_gb=memory.budget_needed_gb(cap)),
            eigen=None,
            available_gb=8.0,
            allow_streaming=auto,
        )
        if expected is None:
            assert actual.price(eigen=None).total_peak_gb > cap
        else:
            assert actual.summary.mode == expected.summary.mode
            assert actual.reuse_kinship_stats == expected.reuse_kinship_stats
            assert actual.conservative_chunks == expected.conservative_chunks
            assert actual.phenotype_group_size == expected.phenotype_group_size


def test_loco_quote_covers_filtering_a_real_partition_view():
    import tracemalloc

    n, m = 100, 1_000_000
    stats = SnpStats(np.ones(m), np.zeros(m, dtype=np.intp), np.full(m, 0.25), n)
    partition = np.flatnonzero(np.arange(m) % 2 == 0)
    partition.flags.writeable = False
    filters = SnpFilterSpec(0.01, 0.05, partition=partition, info_threshold=0.1)
    plan = plan_association(
        n,
        m,
        backend="loco",
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
        largest_partition=len(partition),
    )
    quote = plan.price(eigen="loco-cache")
    tracemalloc.start()
    try:
        selection = filter_snp_stats(stats, filters)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    np.testing.assert_array_equal(selection.indices, partition)
    assert _bytes(stats) + peak <= quote.selection_gb * 1e9


def test_quote_covers_reading_genotypes_for_the_covariate_r2_filter():
    """The eigenvectors come off the quote, or they would hide a shortfall."""
    import tracemalloc

    n_input, n, m = 1200, 1000, 5000
    rng = np.random.default_rng(1)
    genotypes = rng.integers(0, 3, (n_input, m)).astype(np.float32)
    genotypes[rng.random(genotypes.shape) < 0.01] = np.nan
    names = np.arange(m).astype(str)
    dataset = GenotypeDataset.from_matrix(
        genotypes,
        SnpMeta(
            chr=np.full(m, "1"),
            rs=names,
            pos=np.arange(m),
            a1=np.full(m, "A"),
            a0=np.full(m, "G"),
        ),
    )
    valid = np.arange(n_input) < n
    stats = dataset.stats(np.flatnonzero(valid))
    plan = plan_association(
        n,
        m,
        backend="numpy-streaming",
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
        n_input_samples=n_input,
        n_cvt=2,
    )
    quote = plan.price(eigen=None)
    covariates = np.column_stack([np.ones(n), rng.standard_normal(n)])
    tracemalloc.start()
    try:
        prepared = prepare_genotypes(
            dataset,
            SampleBasis.from_mask(valid),
            SnpFilterSpec(0.01, 0.05, r2_threshold=0.9999),
            covariates=covariates,
            stats=stats,
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert prepared.n_filtered == m
    assert peak > 8 * n * 1000
    assert _bytes(stats) + peak <= quote.selection_gb * 1e9 - 8 * n * n
