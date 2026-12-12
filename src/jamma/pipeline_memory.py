"""Memory preflight for an already-selected association plan."""

from __future__ import annotations

from dataclasses import replace

from loguru import logger

from jamma.core import memory
from jamma.lmm.association_plan import ExecutionPlan
from jamma.lmm.eigen import plan_eigen_driver_for_machine
from jamma.lmm.eigen_plan import EigenDriverPlan
from jamma.pipeline_config import ProvidedEigen
from jamma.pipeline_plan import StandardAnalysisPlan

__all__ = ["memory_preflight"]


def _eigen_driver(
    analysis: StandardAnalysisPlan, available_gb: float
) -> EigenDriverPlan | None:
    """Plan the decomposition the run will execute; None when eigenpairs are read."""
    execution = analysis.execution
    if isinstance(analysis.eigen_source, ProvidedEigen):
        return None
    return plan_eigen_driver_for_machine(
        execution.n_samples,
        available_gb,
        budget_gb=execution.mem_budget_gb,
        inplace_blocker=None,
    )


def memory_preflight(
    analysis: StandardAnalysisPlan, *, check_memory: bool, allow_streaming: bool = False
) -> tuple[StandardAnalysisPlan, EigenDriverPlan | None]:
    """Select and gate the statistics strategy and eigen driver together.

    Prefer the original driver and a separate statistics read if retaining
    the vectors through decomposition would exceed either memory ceiling.
    Automatic mode may stream that pass if also holding the materialized
    genotypes would exceed the budget. Explicit batch requests stay batch.
    """
    execution = analysis.execution
    if not check_memory:
        logger.info(
            f"Memory preflight skipped ({execution.summary.runner_name}): "
            "check_memory=False"
        )
        return analysis, None
    available_gb = memory.available_ram_gb()

    def fits(required_gb: float) -> bool:
        return memory.admits(
            required_gb,
            available_gb=available_gb,
            budget_gb=execution.mem_budget_gb,
            resident_gb=execution.resident_gb,
        )

    eigen = _eigen_driver(analysis, available_gb)
    quote = execution.price(eigen=eigen)
    if execution.reuse_kinship_stats and not fits(quote.total_peak_gb):
        logger.info("Reading SNP statistics separately to fit the memory budget")
        execution = replace(execution, reuse_kinship_stats=False)
        quote = execution.price(eigen=eigen)
    if (
        allow_streaming
        and execution.summary.mode == "batch"
        and not fits(quote.statistics_gb)
    ):
        execution = replace(
            execution,
            summary=ExecutionPlan("streaming", "Batch statistics exceed the budget"),
        )
        quote = execution.price(eigen=eigen)
    runner_name = execution.summary.runner_name
    driver_note = f", eigen driver {eigen.driver}" if eigen else ""
    logger.info(
        f"Memory estimate ({runner_name}): {quote.total_peak_gb:.1f}GB required, "
        f"{available_gb:.1f}GB available"
        f" (pre-filter compute chunk {quote.compute_chunk_size}{driver_note})"
    )
    execution.require(quote, available_gb=available_gb, operation=runner_name)
    return replace(analysis, execution=execution), eigen
