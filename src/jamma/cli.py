"""JAMMA command-line interface.

This module provides a Click-based CLI matching GEMMA's flat flag interface,
including -bfile, -bgen, -p, -gk, -lmm, -k, -o, -outdir flags for data
loading, mode selection, and output configuration.
"""

import sys
import time
from pathlib import Path
from typing import Any, Literal, NoReturn

import click
from click.core import ParameterSource
from loguru import logger

import jamma
from jamma.gemma_log import write_gemma_log
from jamma.io.bgen import BgenDependencyError
from jamma.lmm.association_plan import VALID_BACKENDS
from jamma.lmm.schema import (
    DEFAULT_L_MAX,
    DEFAULT_L_MIN,
    DEFAULT_MAF,
    DEFAULT_MISS,
    DEFAULT_R2,
)
from jamma.pipeline import PipelineConfig, PipelineRunner
from jamma.pipeline_kinship import compute_kinship
from jamma.utils import setup_logging

_LMM_ONLY_OPTIONS: dict[str, str] = {
    "k": "kinship_file",
    "d": "eigenvalue_file",
    "u": "eigenvector_file",
    "eigen_dir": "eigen_dir",
    "cache_eigen": "cache_eigen",
    "hwe": "hwe_threshold",
    "r2": "r2",
    "lmin": "l_min",
    "lmax": "l_max",
    "snps": "snps_file",
    "widv": "weight_file",
    "backend": "backend",
}
"""Click parameter name to PipelineConfig field for each option -gk drops.

-gk deletes these fields before compute_kinship, load_analysed_samples and
write_gemma_log see the config.
"""


def _cli_error(message: str | Exception) -> NoReturn:
    """Print error to stderr and exit with code 1."""
    click.echo(f"Error: {message}", err=True)
    for note in getattr(message, "__notes__", ()):
        click.echo(note, err=True)
    sys.exit(1)


def _command_line() -> str:
    """Return the invocation for the run log, naming the program ``jamma``.

    ``sys.argv[0]`` is the resolved path of the entry script, or of
    ``__main__.py`` under ``python -m jamma``: an install location, not
    something the user typed.
    """
    return " ".join(["jamma", *sys.argv[1:]])


def _int_list(value: str, flag: str) -> list[int]:
    """Parse a space- or comma-separated list of integers from a CLI flag."""
    try:
        columns = [int(x) for x in value.replace(",", " ").split()]
    except ValueError as e:
        raise click.UsageError(
            f"{flag} must be integer column indices, got '{value}'"
        ) from e
    if not columns:
        raise click.UsageError(f"{flag} requires at least one column index")
    return columns


def print_version(ctx: click.Context, param: click.Parameter, value: bool) -> None:
    """Print version and backend info, then exit."""
    if not value or ctx.resilient_parsing:
        return
    click.echo(f"JAMMA version {jamma.__version__} ({jamma.__release_date__})")
    click.echo("Backend: numpy")
    ctx.exit()


@click.command()
@click.option(
    "-bfile",
    type=click.Path(path_type=Path),
    default=None,
    help="PLINK binary file prefix. Exactly one of -bfile or -bgen is required.",
)
@click.option(
    "-bgen",
    type=click.Path(path_type=Path),
    default=None,
    help="BGEN v1.2 file of genotype probabilities. Needs -p.",
)
@click.option(
    "-sample",
    type=click.Path(path_type=Path),
    default=None,
    help="Oxford .sample file for -bgen (default: the -bgen path as .sample)",
)
@click.option(
    "-bgi",
    type=click.Path(path_type=Path),
    default=None,
    help="bgenix index for -bgen (default: <bgen>.bgi)",
)
@click.option(
    "-p",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Phenotype file (whitespace-delimited, no header, one row per "
        "sample in genotype order; NA and -9 are missing)"
    ),
)
@click.option(
    "-gk",
    type=click.IntRange(1, 2),
    default=None,
    help="Kinship mode (1=centered, 2=standardized)",
)
@click.option(
    "-lmm", type=int, default=None, help="LMM mode (1=Wald, 2=LRT, 3=Score, 4=All)"
)
@click.option(
    "-k",
    type=click.Path(path_type=Path),
    default=None,
    help="Pre-computed kinship matrix file",
)
@click.option(
    "-c",
    type=click.Path(path_type=Path),
    default=None,
    help="Covariate file (whitespace-delimited, no header)",
)
@click.option("-o", type=str, default="result", help="Output file prefix")
@click.option(
    "-outdir",
    type=click.Path(path_type=Path),
    default="output",
    help="Output directory path",
)
@click.option(
    "-maf", type=float, default=DEFAULT_MAF, help="MAF threshold for SNP filtering"
)
@click.option("-miss", type=float, default=DEFAULT_MISS, help="Missing rate threshold")
@click.option(
    "-r2",
    type=float,
    default=DEFAULT_R2,
    help=(
        "Leave out SNPs that the covariates explain beyond this share "
        "(default: 0.9999; 1 turns the filter off)"
    ),
)
@click.option(
    "-info",
    type=float,
    default=0.0,
    help=(
        "Minimum imputation INFO (GCTA --info over the analysed samples); "
        "-bgen only. JAMMA-specific."
    ),
)
@click.option(
    "-loco",
    is_flag=True,
    default=False,
    help="Enable leave-one-chromosome-out analysis",
)
@click.option(
    "-eigen", is_flag=True, default=False, help="Write eigendecomposition files"
)
@click.option(
    "--cache-eigen/--no-cache-eigen",
    default=None,
    help="Reuse LOCO eigenpairs and save missing ones, or bypass the cache. "
    "With neither flag, --eigen-dir enables read-only reuse.",
)
@click.option(
    "--eigen-dir",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Directory for LOCO eigenpairs. --cache-eigen and -eigen use -outdir "
        "if omitted. Use -eigen alone to rebuild every chromosome."
    ),
)
@click.option(
    "-n",
    type=str,
    default="1",
    help=(
        "Phenotype column(s) in the -p file, or else the .fam file, 1-based. "
        "Single value or space/comma-separated: "
        "-n 1 or -n '1 2 3' or -n '1,2,3'"
    ),
)
@click.option(
    "-d",
    type=click.Path(path_type=Path),
    default=None,
    help="Eigenvalue file (.eigenD.npy or .txt)",
)
@click.option(
    "-u",
    type=click.Path(path_type=Path),
    default=None,
    help="Eigenvector file (.eigenU.npy or .txt)",
)
@click.option("-hwe", type=float, default=0.0, help="HWE p-value threshold")
@click.option(
    "-lmin",
    type=float,
    default=DEFAULT_L_MIN,
    help="Minimum lambda for optimization (default: 1e-5)",
)
@click.option(
    "-lmax",
    type=float,
    default=DEFAULT_L_MAX,
    help="Maximum lambda for optimization (default: 1e5)",
)
@click.option(
    "-snps",
    type=click.Path(path_type=Path),
    default=None,
    help="SNP list for association testing",
)
@click.option(
    "-ksnps",
    type=click.Path(path_type=Path),
    default=None,
    help="SNP list for kinship computation",
)
@click.option("-v", "--verbose", is_flag=True, default=False, help="Verbose output")
@click.option(
    "--check-memory/--no-check-memory",
    default=True,
    help="Enable/disable pre-flight memory check",
)
@click.option(
    "--mem-budget",
    type=float,
    default=None,
    help="Memory in GB that the run is planned to fit, for the whole process",
)
@click.option(
    "--version",
    is_flag=True,
    callback=print_version,
    expose_value=False,
    is_eager=True,
    help="Show version and exit",
)
@click.option(
    "--backend",
    type=click.Choice(VALID_BACKENDS, case_sensitive=False),
    default="auto",
    help="Compute backend: auto, numpy, or numpy-streaming.",
)
@click.option(
    "--no-telemetry",
    is_flag=True,
    default=False,
    help="Disable benchmark telemetry for this run.",
)
@click.option(
    "--legacy-text",
    is_flag=True,
    default=False,
    help="Write kinship/eigen files in GEMMA text format instead of binary .npy",
)
@click.option(
    "-cat",
    type=str,
    default=None,
    help=(
        "Categorical covariate columns, 1-indexed. Single value or "
        "space/comma-separated: -cat '1 3' or -cat '1,3'. JAMMA-specific."
    ),
)
@click.option(
    "-widv",
    type=click.Path(path_type=Path),
    default=None,
    help="Individual weight file (one weight per line)",
)
def main(
    bfile,
    bgen,
    sample,
    bgi,
    p,
    gk,
    lmm,
    k,
    c,
    o,
    outdir,
    maf,
    miss,
    r2,
    info,
    loco,
    eigen,
    cache_eigen,
    eigen_dir,
    n,
    d,
    u,
    hwe,
    lmin,
    lmax,
    snps,
    ksnps,
    verbose,
    check_memory,
    mem_budget,
    backend,
    no_telemetry,
    legacy_text,
    cat,
    widv,
):
    """JAMMA: Highly-Accelerated Multi-method Mixed-Model Association.

    A modern Python and C reimplementation of GEMMA for large-scale GWAS.
    """
    setup_logging(verbose=verbose)

    # CLI policy: rules about flags PipelineConfig has no field for. Every
    # rule about a knob the config does carry lives in its __post_init__ (or
    # LmmConfig's) and surfaces below as a usage error when the config is built.
    if gk is not None and lmm is not None:
        raise click.UsageError("-gk and -lmm are mutually exclusive")
    # Not chained to `gk is lmm is None` (FURB124, silenced in pyproject):
    # the line above is its mirror image, and the pair should look alike.
    if gk is None and lmm is None:
        raise click.UsageError("One of -gk or -lmm is required")

    phenotype_columns = _int_list(n, "-n")
    cat_columns = _int_list(cat, "-cat") if cat is not None else None

    config_kwargs: dict[str, Any] = {
        "bfile": bfile,
        "bgen": bgen,
        "sample": sample,
        "bgi": bgi,
        "phenotype_file": p,
        "info_threshold": info,
        "kinship_file": k,
        "covariate_file": c,
        "lmm_mode": 1 if lmm is None else lmm,
        "maf": maf,
        "miss": miss,
        "r2": r2,
        "output_dir": outdir,
        "output_prefix": o,
        "check_memory": check_memory,
        "show_progress": True,
        "mem_budget": mem_budget,
        "loco": loco,
        "eigenvalue_file": d,
        "eigenvector_file": u,
        "write_eigen": eigen,
        "cache_eigen": cache_eigen,
        "eigen_dir": eigen_dir,
        "phenotype_columns": phenotype_columns,
        "snps_file": snps,
        "ksnps_file": ksnps,
        "hwe_threshold": hwe,
        "l_min": lmin,
        "l_max": lmax,
        "weight_file": widv,
        "cat_columns": cat_columns,
        "backend": backend,
        "legacy_text": legacy_text,
        "no_telemetry": no_telemetry,
    }
    if gk is not None:
        ctx = click.get_current_context()
        by_name = {param.name: param for param in ctx.command.params}
        ignored = [
            by_name[name].secondary_opts[0]
            if by_name[name].secondary_opts and ctx.params[name] is False
            else by_name[name].opts[0]
            for name in _LMM_ONLY_OPTIONS
            if ctx.get_parameter_source(name) is ParameterSource.COMMANDLINE
        ]
        if ignored:
            logger.warning(
                "-gk ignores -lmm-only options set on the command line: "
                + ", ".join(ignored)
            )
        for field in _LMM_ONLY_OPTIONS.values():
            del config_kwargs[field]

    try:
        pipeline_config = PipelineConfig(**config_kwargs)
    except ValueError as e:
        raise click.UsageError(str(e)) from e

    if gk is not None:
        _run_gk(pipeline_config, gk)
        return

    # The CLI requires a kinship source up front; the Python API computes one
    # when none is given.
    if k is None and not loco and d is None:
        _cli_error(
            "-k (kinship matrix) is required for -lmm "
            "(or use -d/-u for pre-computed eigen)"
        )

    _run_lmm(pipeline_config)


def _run_gk(config: PipelineConfig, mode: Literal[1, 2]) -> None:
    """Run kinship matrix computation (thin shell over compute_kinship)."""
    start_time = time.perf_counter()
    config.ensure_outdir()
    command_line = _command_line()

    try:
        result = compute_kinship(config, mode)
    except (
        FileNotFoundError,
        ValueError,
        MemoryError,
        OSError,
        BgenDependencyError,
    ) as e:
        logger.debug("Kinship computation failed with traceback:", exc_info=True)
        _cli_error(e)

    if result.is_loco:
        click.echo(f"Wrote {len(result.kinship_paths)} LOCO kinship matrices")
        for p in result.kinship_paths:
            click.echo(f"  {p}")
    else:
        click.echo(f"Kinship matrix written to {result.kinship_paths[0]}")
        if result.eigen_paths is not None:
            click.echo(f"Eigenvalues written to {result.eigen_paths[0]}")
            click.echo(f"Eigenvectors written to {result.eigen_paths[1]}")

    elapsed = time.perf_counter() - start_time
    if result.is_loco:
        params = {
            "kinship_mode": "loco",
            "n_chromosomes": len(result.kinship_paths),
            "maf_threshold": config.maf,
            "miss_threshold": config.miss,
        }
    else:
        params = {
            "n_samples": result.n_samples,
            "n_snps": result.n_snps,
            "kinship_mode": mode,
            "kinship_file": str(result.kinship_paths[0]),
            "maf_threshold": config.maf,
            "miss_threshold": config.miss,
        }
    timing = {"total": elapsed, "kinship": result.kinship_s}
    log_path = write_gemma_log(config, params, timing, command_line)
    click.echo(f"Log written to {log_path}")


def _run_lmm(config: PipelineConfig) -> None:
    """Run LMM association testing (thin shell over PipelineRunner)."""
    try:
        if config.check_memory:
            click.echo("Checking memory requirements...")
        result = PipelineRunner(config).run()
    except (
        FileNotFoundError,
        ValueError,
        MemoryError,
        OSError,
        BgenDependencyError,
    ) as e:
        logger.debug("Pipeline failed with traceback:", exc_info=True)
        _cli_error(e)

    command_line = _command_line()
    params = {
        "n_samples": result.n_samples,
        "n_snps": result.n_snps_tested,
        "lmm_mode": config.lmm_mode,
        "kinship_file": str(config.kinship_file),
        "covariate_file": str(config.covariate_file) if config.covariate_file else None,
        "n_covariates": result.n_covariates,
        "output_file": str(result.assoc_path),
        "maf_threshold": config.maf,
        "miss_threshold": config.miss,
        "check_memory": config.check_memory,
        "mem_budget": config.mem_budget,
    }
    timing = {
        "total": result.timing.total_s,
        "load": result.timing.load_s,
        "lmm": result.timing.lmm_s,
    }

    config.ensure_outdir()
    log_path = write_gemma_log(config, params, timing, command_line)
    click.echo(f"Log written to {log_path}")

    click.echo(
        f"\nAnalyzed {result.n_snps_tested} SNPs in {result.timing.total_s:.2f} seconds"
    )


if __name__ == "__main__":
    main()
