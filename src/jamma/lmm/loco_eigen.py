"""Where a LOCO run gets its per-chromosome eigenpairs, and what it writes.

Resolve cache hits before planning kinship. A mixed scan streams matrices
for the misses and merges reads and solves in chromosome order. A full hit
needs just the requested SNP statistics and the cached eigenpairs.

Eigen member names come from :class:`~jamma.lmm.eigen_io.EigenGeneration`, the
same model the whole-genome writer and every reader use.
"""

from __future__ import annotations

import errno
import shutil
from collections.abc import Callable, Generator, Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger

from jamma.core import memory
from jamma.core.threading import (
    get_blas_thread_count,
    get_loco_worker_count,
    get_physical_core_count,
)
from jamma.genotype.snp_stats import SnpStats
from jamma.io.matrix_writer import _estimate_text_size
from jamma.kinship import compute_loco_kinship_streaming, write_kinship_matrix
from jamma.kinship.io import (
    loco_kinship_bytes,
    output_filesystem_path,
    warn_if_loco_family_exceeds_disk,
)
from jamma.kinship.loco import LocoKinshipStream, LocoRetainedSet, loco_retained_set
from jamma.lmm.association_plan import DEFAULT_STATS_CHUNK, ExecutableAssociationPlan
from jamma.lmm.eigen import (
    center_kinship,
    eigendecompose_kinship_in_scope,
    plan_eigen_driver_for_machine,
)
from jamma.lmm.eigen_cache import (
    EigenCacheComponents,
    compute_eigen_cache_key,
    eigen_cache_manifest_is_valid,
    eigen_cache_manifest_path,
    read_eigen_cache_manifest,
    resolve_eigen_cache,
    write_eigen_cache_manifest,
)
from jamma.lmm.eigen_io import EigenGeneration, read_eigen_files
from jamma.lmm.eigen_plan import EigenDriverPlan
from jamma.lmm.eigenvectors import Eigenvectors, FactoredEigenvectors
from jamma.lmm.loco_config import LocoConfig, LocoRun
from jamma.lmm.loco_workers import plan_loco_workers, solve_eigen_pairs
from jamma.lmm.schema import LmmConfig
from jamma.utils.atomic_publish import OutputBatch

EigenPairs = Generator[tuple[str, np.ndarray, Eigenvectors], None, None]
"""``(chr_name, eigenvalues, U)`` per chromosome, in the run's chromosome order."""

FACTORED_MAX_SNPS_PER_SAMPLE = 0.5
"""Most SNPs on one chromosome, per sample, that rotate with two factors.

The planner runs before the statistics pass, so it counts SNPs before MAF and
missingness filtering: an upper bound on the SNPs association tests.

Factored eigenvectors skip one (n, n) by (n, n) product per chromosome and pay
one extra (n, n) by (n, m) product per rotation of m SNP columns, so the two
cost the same near m = n. In a matched 100,000-sample pair on MKL-ILP64 the
factored solve saved 476.0 s and the extra rotation cost 27.2 s per 4,546 SNPs,
which puts the crossover near m = 0.80 n. The cutoff leaves margin below it.
"""

FACTORED_MIN_SAMPLES = 25_000
"""Fewest analysed samples for which LOCO rotates with two factors.

The two-stage reduction behind the factors costs more than DSYEVD on small
kinships and less on large ones. Measured on MKL-ILP64: a 4,000-sample scan on
48 threads took 3.67 s against 1.42 s; at 25,000 samples on 8 threads the solve
and a narrow rotation took 213.9 s against 255.8 s; a 100,000-sample scan on
48 threads took 11.6% less wall time. The crossover between 4,000 and 25,000
samples is unmeasured.
"""


@dataclass(frozen=True)
class EigenPairSource:
    """What ``run_lmm_loco`` iterates, and the SNP statistics that came with it.

    ``snp_stats`` holds statistics over the analysed rows, for
    the per-chromosome association filter. The first kinship pass computes
    them, so they are readable once ``pairs`` has yielded; with cached
    eigenpairs one streamed pass measures just the requested panel up front.

    Attributes:
        pairs: One eigenpair per chromosome. Consume in order; each K_loco is
            dropped before the next is pulled.
    """

    pairs: EigenPairs
    _snp_stats: Callable[[], SnpStats]

    @property
    def snp_stats(self) -> SnpStats:
        return self._snp_stats()


@dataclass(frozen=True)
class CachedEigenPair:
    """One chromosome's eigenpair in a validated LOCO eigen cache."""

    chromosome: str
    eigenvalues: Path
    eigenvectors: Path
    eigen_dir: Path
    n_samples: int

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """Load the pair without writing a sidecar.

        Raises:
            ValueError: If a file is malformed, resolves outside ``eigen_dir``
                or holds another sample count.
            OSError: If a file cannot be read.
        """
        try:
            return read_eigen_files(
                self.eigenvalues,
                self.eigenvectors,
                n_samples=self.n_samples,
                allowed_root=self.eigen_dir,
                read_only=True,
            )
        except (ValueError, OSError) as e:
            error = type(e) if isinstance(e, OSError) else ValueError
            raise error(
                f"LOCO eigen cache for chromosome {self.chromosome} "
                f"({self.eigenvalues}, {self.eigenvectors}): {e}"
            ) from e


@dataclass(frozen=True)
class _EigenCacheWrite:
    """Generation and shared identity for full or incremental writes."""

    generation: EigenGeneration
    key: str
    components: EigenCacheComponents
    sample_digest: str


def plan_loco_eigen_driver(
    execution: ExecutableAssociationPlan,
    available_gb: float,
    *,
    allow_factored: bool = False,
) -> EigenDriverPlan:
    """Plan the per-chromosome eigen driver against what the retained set leaves.

    The kinship stream's retained set stays live while each chromosome
    decomposes, so the driver is chosen against the headroom and budget left
    after it. A negative remainder needs no clamp: the planner's own fit
    checks already read it as "does not fit".

    ``allow_factored`` asks for eigenvectors kept as two factors. The plan is
    factored only where the machine has the vendor routines and association
    still fits with the second matrix; otherwise it is the plan a caller that
    never asked would get.
    """
    retained_gb = loco_retained_set_for(execution).while_consuming_gb
    budget_gb = execution.mem_budget_gb

    def plan(factored: bool) -> EigenDriverPlan:
        return plan_eigen_driver_for_machine(
            execution.n_samples,
            available_gb - retained_gb,
            budget_gb=None if budget_gb is None else budget_gb - retained_gb,
            inplace_blocker=None,
            allow_factored=factored,
        )

    if allow_factored:
        chosen = plan(True)
        if chosen.factored and memory.admits(
            retained_gb + execution.price(eigen=chosen).association_gb,
            available_gb=available_gb,
            budget_gb=budget_gb,
        ):
            return chosen
    return plan(False)


def factored_rotation_pays(tested: dict[str, np.ndarray], n_samples: int) -> bool:
    """Whether two factors rotate this run faster than their product.

    The kinship needs ``FACTORED_MIN_SAMPLES`` samples, and no chromosome more
    than ``FACTORED_MAX_SNPS_PER_SAMPLE`` SNPs per sample.

    Args:
        tested: chr_name -> indices of the SNPs association may rotate there,
            before MAF and missingness filtering.
        n_samples: Analysed samples.
    """
    if n_samples < FACTORED_MIN_SAMPLES:
        return False
    largest = max((len(indices) for indices in tested.values()), default=0)
    return largest <= FACTORED_MAX_SNPS_PER_SAMPLE * n_samples


def _tested_snps(
    chromosomes: dict[str, np.ndarray],
    solved: Iterable[str],
    snps_indices: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """The SNPs association may rotate on each solved chromosome, before filtering."""
    if snps_indices is None:
        return {c: chromosomes[c] for c in solved}
    return {c: np.intersect1d(chromosomes[c], snps_indices) for c in solved}


def loco_retained_set_for(execution: ExecutableAssociationPlan) -> LocoRetainedSet:
    """The kinship stream's retained set for this run's resolved kinship shape."""
    return loco_retained_set(
        execution.resolved_kinship.n_samples,
        execution.n_input_samples,
        min(DEFAULT_STATS_CHUNK, execution.n_snps_before_filter),
        n_snps=execution.n_snps_before_filter,
    )


def _require_cache_space(directory: Path, run: LocoRun, n_pairs: int) -> None:
    """Budget new float64 pairs and 4 KiB per pair for headers and metadata.

    Legacy text also writes a binary sidecar for each member.
    """
    n = run.samples.n_samples
    per_pair = 8 * n * (n + 1) + 4096
    if run.loco.legacy_text:
        per_pair += _estimate_text_size(n, n + 1)
    needed = n_pairs * per_pair
    path = output_filesystem_path(directory)
    outputs = f"{n_pairs} eigenpair{'s' if n_pairs != 1 else ''}"
    kinship_dir = run.loco.kinship_output_dir
    if kinship_dir is not None and (
        output_filesystem_path(kinship_dir).stat().st_dev == path.stat().st_dev
    ):
        count = len(run.dataset.partitions)
        needed += loco_kinship_bytes(
            run.execution.resolved_kinship.n_samples,
            count,
            legacy_text=run.loco.legacy_text,
        )
        outputs += f" and {count} kinship matrices"
    free = shutil.disk_usage(path).free
    if free < needed:
        raise OSError(
            errno.ENOSPC,
            f"Insufficient disk space for LOCO cache in {directory} ({outputs}): "
            f"about {needed:,} bytes required ({needed / 1e9:,.2f} GB), "
            f"{free:,} bytes free ({free / 1e9:,.2f} GB). "
            "Free space or choose another --eigen-dir.",
        )


def eigen_pairs_for(
    run: LocoRun, chromosomes: dict[str, np.ndarray]
) -> EigenPairSource:
    """Choose the eigenpair source for one LOCO run.

    A SNP list narrows solves and per-chromosome accumulation. Kinship
    always includes all eligible background variants. Saving matrices and
    explicit full cache rewrites still cover every chromosome.

    Args:
        run: The resolved run.
        chromosomes: chr_name -> global SNP indices, in the order the run
            iterates them. The indices feed progress output and the width
            gate of ``factored_rotation_pays``.
    """
    loco, config = run.loco, run.config
    rows = run.analysed_rows

    if loco.snps_indices is not None and not loco.write_eigen:
        requested = set(run.dataset.variants.chr[loco.snps_indices])
        chromosomes = {c: cols for c, cols in chromosomes.items() if c in requested}

    cache_write: _EigenCacheWrite | None = None
    cache: dict[str, CachedEigenPair] = {}
    if loco.eigen_dir is not None and (
        loco.write_eigen or loco.cache_eigen is not False
    ):
        sample_digest = run.dataset.samples.basis_digest(rows)
        key, components = compute_eigen_cache_key(
            run.dataset,
            maf_threshold=config.maf_threshold,
            miss_threshold=config.miss_threshold,
            valid_mask=run.samples.valid_mask,
            ksnps_indices=loco.ksnps_indices,
            info_threshold=loco.info_threshold,
        )
        if loco.write_eigen or loco.cache_eigen:
            cache_write = _EigenCacheWrite(
                EigenGeneration(loco.eigen_dir, loco.prefix),
                key,
                components,
                sample_digest,
            )
        if not loco.write_eigen:
            cache = _validated_eigen_cache(
                loco,
                list(chromosomes),
                key,
                eigen_dir=loco.eigen_dir,
                sample_digest=sample_digest,
                n_samples=len(rows),
            )
            if len(cache) == len(chromosomes):
                return _cached_source(run, cache, chromosomes)

    missing = chromosomes.keys() - cache.keys()
    if cache_write is not None and missing:
        _require_cache_space(cache_write.generation.directory, run, len(missing))
    execution = run.execution
    available_gb = memory.available_ram_gb()
    eigen_plan = run.eigen_plan or plan_loco_eigen_driver(
        execution,
        available_gb,
        allow_factored=cache_write is None
        and factored_rotation_pays(
            _tested_snps(chromosomes, missing, loco.snps_indices), execution.n_samples
        ),
    )
    if eigen_plan.factored and cache_write is not None:
        raise ValueError(
            "writing LOCO eigenpairs stores the eigenvector matrix; a factored "
            "eigen plan leaves two factors and cannot be written"
        )
    retained = loco_retained_set_for(execution)
    quote = execution.price(eigen=eigen_plan)
    workers = plan_loco_workers(
        get_loco_worker_count(),
        n_chr=len(missing),
        cores=get_physical_core_count(),
        retained=retained,
        eigen_plan=eigen_plan,
        available_gb=available_gb,
        budget_gb=config.mem_budget,
        association_gb=max(quote.selection_gb, quote.association_gb)
        - retained.statistics_gb,
    )
    if config.check_memory:
        minimum = retained.while_consuming_gb + workers.consumer_gb
        logger.info(
            f"Memory estimate (numpy-loco): {minimum:.1f}GB minimum for the "
            f"kinship stream and {eigen_plan.driver} workers, "
            f"{available_gb:.1f}GB available"
        )
    logger.info(workers.describe())
    stream = _kinship_stream(run, rows, missing, workers.consumer_gb)
    pairs = _computed_eigen_pairs(
        stream,
        chromosomes,
        subset_rows=None if execution.resolved_kinship.n_samples == len(rows) else rows,
        config=config,
        loco=loco,
        cache_write=cache_write,
        eigen_plan=eigen_plan,
        workers=workers.workers,
        cache=cache,
    )
    return EigenPairSource(pairs, lambda: stream.snp_stats)


def _kinship_stream(
    run: LocoRun, rows: np.ndarray, missing: set[str], consumer_gb: float
) -> LocoKinshipStream:
    """Saving matrices requires all chromosomes even if some eigenpairs hit."""
    loco, config = run.loco, run.config
    all_samples_valid = len(rows) == run.dataset.n_samples
    kinship_is_analysed = run.execution.resolved_kinship.n_samples == len(rows)
    if loco.kinship_output_dir is not None:
        warn_if_loco_family_exceeds_disk(
            loco.kinship_output_dir,
            n_samples=run.execution.resolved_kinship.n_samples,
            n_chromosomes=len(run.dataset.partitions),
            legacy_text=loco.legacy_text,
        )
    return compute_loco_kinship_streaming(
        run.dataset,
        chunk_size=DEFAULT_STATS_CHUNK,
        maf_threshold=config.maf_threshold,
        miss_threshold=config.miss_threshold,
        check_memory=config.check_memory,
        show_progress=config.show_progress,
        ksnps_indices=loco.ksnps_indices,
        valid_indices=None if all_samples_valid or not kinship_is_analysed else rows,
        filter_sample_indices=None if all_samples_valid else rows,
        output_chromosomes=None if loco.kinship_output_dir is not None else missing,
        mem_budget=config.mem_budget,
        consumer_gb=consumer_gb,
        info_threshold=loco.info_threshold,
    )


def _cached_source(
    run: LocoRun,
    cache: dict[str, CachedEigenPair],
    chromosomes: dict[str, np.ndarray],
) -> EigenPairSource:
    """Read eigenpairs from a validated cache and measure the SNP statistics.

    With explicit matrix output, drain the stream before loading the first
    pair and reuse its full statistics. Otherwise read the panel alone.
    """
    loco, config = run.loco, run.config
    save = loco.kinship_output_dir is not None
    if config.check_memory:
        quote = run.execution.price(eigen=None if save else "loco-cache")
        available = memory.available_ram_gb()
        logger.info(
            f"Memory estimate (numpy-loco): {quote.total_peak_gb:.1f}GB for "
            f"cached eigenpairs and association, {available:.1f}GB available"
        )
        run.execution.require(
            quote, available_gb=available, operation="cached LOCO association"
        )
    rows = run.analysed_rows
    logger.info(
        f"Found complete LOCO eigen cache in {loco.eigen_dir} "
        f"({len(cache)} chromosomes). Skipping eigendecomposition."
    )
    logger.info("LOCO workers: 0 (cached eigenpairs)")
    pairs = _cached_eigen_pairs(cache, chromosomes, show_progress=config.show_progress)
    if save:
        stream = _kinship_stream(run, rows, set(), consumer_gb=0.0)

        def save_then_read() -> EigenPairs:
            with OutputBatch() as outputs:
                for name, matrix in stream:
                    _save_loco_kinship(
                        matrix,
                        name,
                        loco=loco,
                        show_progress=config.show_progress,
                        outputs=outputs,
                    )
                    del matrix
                yield from pairs

        return EigenPairSource(save_then_read(), lambda: stream.snp_stats)

    stats = run.dataset.stats(
        None if len(rows) == run.dataset.n_samples else rows,
        columns=loco.snps_indices,
        block_size=run.execution.stats_block_size,
        progress="LOCO: SNP statistics" if config.show_progress else None,
    )
    if stats.n_unexpected > 0:
        logger.warning(
            f"Genotype validation: {stats.n_unexpected} values outside "
            "expected range {0, 1, 2, NaN}"
        )
    return EigenPairSource(pairs, lambda: stats)


def _validated_eigen_cache(
    loco: LocoConfig,
    chr_names: list[str],
    key: str,
    *,
    eigen_dir: Path,
    sample_digest: str,
    n_samples: int,
) -> dict[str, CachedEigenPair]:
    """Snapshot usable pairs, preferring the complete generation when available.

    ``eigen_dir`` is ``loco.eigen_dir`` already narrowed by the caller.
    """

    def validated(chromosome: str | None) -> dict[str, object] | None:
        manifest = read_eigen_cache_manifest(
            eigen_dir, loco.prefix, chromosome=chromosome
        )
        if manifest is None:
            return None
        path = eigen_cache_manifest_path(eigen_dir, loco.prefix, chromosome=chromosome)
        ok, reason = eigen_cache_manifest_is_valid(manifest, path, key)
        if not ok:
            logger.warning(
                f"LOCO eigen cache in {path} is stale or unverifiable ({reason})"
            )
            return None
        if (chromosome is not None or "sample_digest" in manifest) and manifest.get(
            "sample_digest"
        ) != sample_digest:
            logger.warning(f"LOCO eigen cache in {path} has a different sample basis")
            return None
        return manifest

    full = validated(None)
    cache = {}
    for name in chr_names:
        pair = (
            resolve_eigen_cache(
                full, eigen_dir, loco.prefix, [name], n_samples=n_samples
            )
            if full
            else None
        )
        if pair is None:
            single = validated(name)
            if single is not None:
                pair = resolve_eigen_cache(
                    single, eigen_dir, loco.prefix, [name], n_samples=n_samples
                )
        if pair is not None:
            cache[name] = CachedEigenPair(name, *pair[name], eigen_dir, n_samples)
    return cache


def _save_loco_kinship(
    K_loco: np.ndarray,
    chr_name: str,
    *,
    loco: LocoConfig,
    show_progress: bool,
    outputs: OutputBatch,
) -> None:
    """Write one chromosome's LOCO kinship before it is discarded."""
    kinship_path = loco.kinship_path(chr_name)
    try:
        write_kinship_matrix(
            K_loco, outputs.stage(kinship_path), legacy_text=loco.legacy_text
        )
    except OSError as e:
        raise OSError(
            f"Failed to save LOCO kinship for chromosome {chr_name} "
            f"to {kinship_path}: {e}"
        ) from e
    if show_progress:
        logger.info(f"  Staged LOCO kinship for {kinship_path}")


def _write_loco_eigen(
    eigenvalues: np.ndarray,
    U: np.ndarray,
    chr_name: str,
    *,
    generation: EigenGeneration,
    legacy_text: bool,
) -> tuple[Path, Path]:
    """Persist one chromosome's eigenpair to the LOCO eigen cache."""
    try:
        paths = generation.write_member(
            chr_name, eigenvalues, U, legacy_text=legacy_text
        )
    except OSError as e:
        raise OSError(
            f"Failed to write LOCO eigen for chromosome {chr_name} to "
            f"{generation.directory}: {e}"
        ) from e
    logger.info(f"  Wrote LOCO eigen for chr {chr_name}")
    return paths


def _in_run_order(
    chromosomes: dict[str, np.ndarray],
    hits: dict[str, CachedEigenPair],
    *,
    show_progress: bool,
) -> Generator[str, None, None]:
    """Yield each chromosome name, first logging where its eigenpair comes from."""
    for i, (name, snp_indices) in enumerate(chromosomes.items(), 1):
        if show_progress:
            action = "loading cached eigen" if name in hits else "eigendecomposing"
            logger.info(
                f"LOCO: chromosome {name} ({i}/{len(chromosomes)}), "
                f"{len(snp_indices)} SNPs, {action}..."
            )
        yield name


def _cached_eigen_pairs(
    cache: dict[str, CachedEigenPair],
    chromosomes: dict[str, np.ndarray],
    *,
    show_progress: bool,
) -> EigenPairs:
    """Yield per-chromosome eigenpairs read from a complete eigen cache.

    No kinship is computed on this path: the cache was written by an earlier
    run and validated by the caller before the loop starts.
    """
    for chr_name in _in_run_order(chromosomes, cache, show_progress=show_progress):
        eigenvalues, U = cache[chr_name].read()
        yield chr_name, eigenvalues, U
        del eigenvalues, U


def _analysed_subset(
    K_loco: np.ndarray, subset_rows: np.ndarray | None, *, copy: bool
) -> np.ndarray:
    """K_loco over the analysed samples, owned by the caller when ``copy`` is set.

    ``subset_rows`` is None when the stream already accumulated over the
    analysed samples. Its buffer is then returned as-is when the caller
    consumes it before the next pull; ``copy`` makes an owned array of it
    instead, for a worker that outlives that pull. The np.ix_ subset is a
    fresh array either way.
    """
    if subset_rows is not None:
        return K_loco[np.ix_(subset_rows, subset_rows)]
    return K_loco.copy() if copy else K_loco


def _computed_eigen_pairs(
    loco_iter: Iterable[tuple[str, np.ndarray]],
    chromosomes: dict[str, np.ndarray],
    *,
    subset_rows: np.ndarray | None,
    config: LmmConfig,
    loco: LocoConfig,
    cache_write: _EigenCacheWrite | None,
    eigen_plan: EigenDriverPlan,
    workers: int = 1,
    cache: dict[str, CachedEigenPair] | None = None,
    solve: Callable[
        ..., tuple[np.ndarray, Eigenvectors]
    ] = eigendecompose_kinship_in_scope,
) -> EigenPairs:
    """Yield per-chromosome eigenpairs by eigendecomposing streamed LOCO kinship.

    Each K_loco is optionally saved, subset to ``subset_rows`` unless the
    streamer already accumulated over the analysed samples, and
    eigendecomposed. Cache artifacts are written as the consumer advances.

    Concurrent workers receive owned copies of the stream's reusable buffer
    and pairs come out in chromosome order with at most ``workers`` solves in
    flight. ``solve_eigen_pairs`` owns scheduling, the process-wide BLAS
    scope, and worker cleanup. Where MKL limits are per-thread, each solve
    sets its own.

    Incremental writes commit one chromosome at a time. A full rewrite
    commits only after the consumer drains every chromosome.
    """
    show_progress = config.show_progress
    members: dict[str, tuple[Path, Path]] = {}
    if cache_write is not None:
        eigen_dir = cache_write.generation.directory
        try:
            eigen_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise OSError(
                f"Cannot create eigen cache directory {eigen_dir}: {e}"
            ) from e

    n_threads = get_blas_thread_count()

    hits = cache or {}

    def load_or_solve(
        K: np.ndarray | CachedEigenPair,
    ) -> tuple[np.ndarray, Eigenvectors]:
        if isinstance(K, CachedEigenPair):
            return K.read()
        center_kinship(K)
        return solve(
            K,
            check_memory=config.check_memory,
            mem_budget=config.mem_budget,
            eigen_plan=eigen_plan,
            show_progress=show_progress and workers == 1,
            n_threads=n_threads,
        )

    def inputs() -> Generator[tuple[str, np.ndarray | CachedEigenPair], None, None]:
        """Start kinship before leading hits so pass-one stats are ready.

        Cached reads occupy a worker slot just like a solve, bounding live
        pairs even across a long run of hits.
        """
        pending = _in_run_order(chromosomes, hits, show_progress=show_progress)
        for chr_name, K_loco in loco_iter:
            if loco.kinship_output_dir is not None:
                _save_loco_kinship(
                    K_loco,
                    chr_name,
                    loco=loco,
                    show_progress=show_progress,
                    outputs=outputs,
                )
            if chr_name not in chromosomes:
                continue
            for name in pending:
                if name in hits:
                    yield name, hits[name]
                else:
                    if name != chr_name:
                        raise RuntimeError(f"Missing LOCO matrix for chromosome {name}")
                    yield name, _analysed_subset(K_loco, subset_rows, copy=workers > 1)
                if name == chr_name:
                    break
            del K_loco
        for name in pending:
            yield name, hits[name]

    with (
        OutputBatch() as outputs,
        closing(
            solve_eigen_pairs(
                inputs(), load_or_solve, workers=workers, n_threads=n_threads
            )
        ) as pairs,
    ):
        for chr_name, eigenvalues, U in pairs:
            if cache_write is not None and chr_name not in hits:
                if isinstance(U, FactoredEigenvectors):
                    raise TypeError(
                        "the LOCO eigen cache stores the eigenvector matrix, "
                        f"got two factors for chromosome {chr_name}"
                    )
                pair = _write_loco_eigen(
                    eigenvalues,
                    U,
                    chr_name,
                    generation=cache_write.generation,
                    legacy_text=loco.legacy_text,
                )
                if loco.cache_eigen:
                    write_eigen_cache_manifest(
                        cache_write.generation,
                        cache_write.key,
                        components=cache_write.components,
                        members={chr_name: pair},
                        chromosome=chr_name,
                        sample_digest=cache_write.sample_digest,
                    )
                else:
                    members[chr_name] = pair
            yield chr_name, eigenvalues, U
            del eigenvalues, U

    if cache_write is not None and loco.write_eigen:
        write_eigen_cache_manifest(
            cache_write.generation,
            cache_write.key,
            components=cache_write.components,
            members=members,
            sample_digest=cache_write.sample_digest,
        )
        logger.info(
            f"Wrote LOCO eigen cache manifest to {cache_write.generation.directory}"
        )
