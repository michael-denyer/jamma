#!/usr/bin/env python3
"""Interleaved A/B timing for the large-N numerical stages.

Each revision runs in a separate worker. For every stage, each ABBA/BAAB block
gets a fresh pair of workers and reverses their creation order. This controls
both time-on-machine drift and allocation or process-layout bias. Each stage
owns representative prebuilt inputs, so unrelated setup work never
contaminates its timing. The workers hash numerical results and stop when the
revisions disagree.

The kinship, eigen, and rotation stages time one jlinalg call each. The
association stage times ``run_lmm_association_numpy`` end to end on a
prebuilt eigenbasis, so it covers the chunk plan, the rotation GEMM, the C
kernel, and whatever overlap the pipeline achieves between them. It uses
JAMMA's own thread policy; ``--threads`` does not reach it.

The lmm, loco, runner and gk-eigen stages time a whole run from a kinship
matrix to its eigenpairs and results, input and output files included. Every
twentieth phenotype is missing, so each run restricts a kinship matrix over
every sample to the analysed ones. They run only when ``--stages`` names them,
because each run writes files: loco writes three N x N matrices. They use
JAMMA's own thread policy too.

Every worker also reports the peak memory of its warm-up, which is one run in a
fresh process. ``peak_traced_bytes`` counts the arrays that the run allocates but
no LAPACK or C workspace, and repeats to within a few kilobytes.
``peak_rss_bytes`` counts everything the process held and varies more. When it
equals ``inputs_rss_bytes``, building the inputs set the peak and the run's own
peak is unknown.

Examples:
    uv run python scripts/bench_large_n_stages.py \
        --a-root /path/to/base --b-root /path/to/candidate
    uv run python scripts/bench_large_n_stages.py \
        --a-root . --b-root . --samples 256 --snps 128 --blocks 1
    uv run python scripts/bench_large_n_stages.py \
        --a-root /path/to/base --b-root /path/to/candidate \
        --stages lmm,loco,runner,gk-eigen --blocks 5

The default is intentionally substantial but not a 100k-sample claim. Pick a
sample count that fits the target machine and measure at least two block sizes
before treating a result as a performance conclusion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from _bench_common import (
    balanced_schedule,
    git_revision,
    percent_change,
    summarize_ab,
    traced_peak,
)
from loguru import logger

_STAGES = ("kinship", "eigen", "rotation", "association")
_RUN_STAGES = ("lmm", "loco", "runner", "gk-eigen")
_MISSING_EVERY = 20


def _digest(value: object) -> str:
    """Return a shape- and dtype-sensitive digest for numerical results."""
    digest = hashlib.sha256()

    def update(item: object) -> None:
        if isinstance(item, np.ndarray):
            array = np.ascontiguousarray(item)
            digest.update(b"array\0")
            digest.update(array.dtype.str.encode())
            digest.update(repr(array.shape).encode())
            digest.update(array.tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict\0")
            for key in sorted(item):
                digest.update(key.encode())
                update(item[key])
        elif isinstance(item, tuple):
            digest.update(b"tuple\0")
            for child in item:
                update(child)
        else:
            raise TypeError(
                f"cannot hash benchmark result of type {type(item).__name__}"
            )

    update(value)
    return digest.hexdigest()


def _build_inputs(n_samples: int, n_snps: int) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic {0, 1, 2} dosages and phenotypes.

    Dosages rather than Gaussian values, because the association stage runs
    the real runner, whose MAF and missingness filters would drop every
    Gaussian column and time an empty run.
    """
    rng = np.random.default_rng(20260801)
    maf = rng.uniform(0.1, 0.5, n_snps)
    genotypes = rng.binomial(2, maf, size=(n_samples, n_snps)).astype(np.float64)
    genotypes = np.ascontiguousarray(genotypes)
    phenotypes = rng.standard_normal(n_samples)
    return genotypes, phenotypes


def _householder_basis(n_samples: int) -> np.ndarray:
    """A dense orthogonal matrix built in O(n^2), standing in for eigenvectors.

    The association stage needs an orthonormal basis so the rotation GEMM and
    the kernel see realistic dense inputs, not a timed eigendecomposition. A
    Householder reflector I - 2 v v^T is exactly orthogonal and costs one
    outer product to build, where a real eigendecomposition would dominate
    worker start-up at large N.
    """
    v = np.random.default_rng(20260804).standard_normal(n_samples)
    v /= np.linalg.norm(v)
    basis = np.eye(n_samples)
    # Row blocks keep the outer-product temporary at block x n rather than
    # n x n, so building the basis never doubles the worker's footprint.
    block = 1024
    for start in range(0, n_samples, block):
        rows = v[start : start + block]
        basis[start : start + block] -= 2.0 * np.outer(rows, v)
    return basis


def _snp_info(n_snps: int) -> list[dict[str, str | int]]:
    return [
        {"chr": "1", "rs": f"rs{i}", "pos": i + 1, "a1": "A", "a0": "T"}
        for i in range(n_snps)
    ]


def _require_every_snp(stage: str, n_tested: int, n_snps: int) -> None:
    if n_tested != n_snps:
        raise RuntimeError(
            f"{stage} stage tested {n_tested} of {n_snps} SNPs; the inputs must "
            "pass every runner filter for the timing to mean anything"
        )


class _Study:
    """A study on disk with missing phenotypes, and the whole runs over it."""

    def __init__(self, genotypes: np.ndarray, phenotypes: np.ndarray) -> None:
        from bed_reader import to_bed

        self._folder = tempfile.TemporaryDirectory(prefix="bench-large-n-")
        folder = Path(self._folder.name)
        self._genotypes = genotypes
        self._phenotypes = phenotypes.copy()
        self._phenotypes[::_MISSING_EVERY] = np.nan
        self._n_analysed = int(np.count_nonzero(~np.isnan(self._phenotypes)))
        self._kinship_file = folder / "kinship.npy"
        self._output = folder / "output"
        self.clear_output()

        n_snps = genotypes.shape[1]
        to_bed(
            folder / "study.bed",
            genotypes,
            properties={
                "chromosome": [str(1 + 3 * i // n_snps) for i in range(n_snps)],
                "sid": [f"rs{i}" for i in range(n_snps)],
                "bp_position": list(range(1, n_snps + 1)),
            },
        )
        np.savetxt(folder / "phenotypes.txt", np.nan_to_num(self._phenotypes, nan=-9))
        kinship = genotypes @ genotypes.T
        kinship /= n_snps
        np.save(self._kinship_file, kinship)
        self._config: dict[str, Any] = {
            "bfile": folder / "study",
            "phenotype_file": folder / "phenotypes.txt",
            "output_dir": self._output,
            "lmm_mode": 4,
            "show_progress": False,
            "no_telemetry": True,
        }

    def clear_output(self) -> None:
        """Give the next run an empty directory, so that it cannot reuse a file."""
        shutil.rmtree(self._output, ignore_errors=True)
        self._output.mkdir()

    def run(self, stage: str) -> dict[str, np.ndarray]:
        if stage == "lmm":
            return self._pipeline(stage, kinship_file=self._kinship_file)
        if stage == "loco":
            return self._pipeline(stage, loco=True, save_kinship=True)
        if stage == "runner":
            return self._runner()
        if stage == "gk-eigen":
            return self._gk_eigen()
        raise ValueError(f"unknown whole-run stage: {stage}")

    def _pipeline(self, stage: str, **options: Any) -> dict[str, np.ndarray]:
        from jamma.pipeline import PipelineRunner
        from jamma.pipeline_config import PipelineConfig

        result = PipelineRunner(PipelineConfig(**self._config, **options)).run()
        _require_every_snp(stage, result.n_snps_tested, self._genotypes.shape[1])
        self._require_analysed(stage, len(result.analyzed_sample_indices))
        (path,) = result.assoc_paths
        return {
            "assoc": np.fromfile(path, dtype=np.uint8),
            "pve": np.array([result.pve_estimate, result.pve_se], dtype=np.float64),
        }

    def _runner(self) -> dict[str, np.ndarray]:
        from jamma.lmm.runner_numpy import run_lmm_association_numpy
        from jamma.lmm.schema import LmmConfig

        n_snps = self._genotypes.shape[1]
        rows = run_lmm_association_numpy(
            genotypes=self._genotypes,
            phenotypes=self._phenotypes,
            kinship=np.load(self._kinship_file),
            snp_info=_snp_info(n_snps),
            config=LmmConfig(lmm_mode=4, show_progress=False),
        ).associations
        _require_every_snp("runner", len(rows), n_snps)
        return {
            field: np.array([getattr(row, field) for row in rows], dtype=np.float64)
            for field in ("beta", "se", "logl_H1", "p_wald", "p_score", "p_lrt")
        }

    def _gk_eigen(self) -> dict[str, np.ndarray]:
        from jamma.pipeline_config import PipelineConfig
        from jamma.pipeline_kinship import compute_kinship

        result = compute_kinship(PipelineConfig(**self._config, write_eigen=True), 1)
        assert result.eigen_paths is not None
        eigenvalues, eigenvectors = (
            np.load(path, mmap_mode="r") for path in result.eigen_paths
        )
        self._require_analysed("gk-eigen", len(eigenvalues))
        return {"eigenvalues": eigenvalues, "eigenvectors": eigenvectors}

    def _require_analysed(self, stage: str, n_analysed: int) -> None:
        if n_analysed != self._n_analysed:
            raise RuntimeError(
                f"{stage} stage analysed {n_analysed} samples, not {self._n_analysed}"
            )


class _StageRunner:
    """Own stage inputs and reusable output buffers inside one worker."""

    def __init__(
        self,
        n_samples: int,
        n_snps: int,
        n_threads: int,
        stages: tuple[str, ...],
    ) -> None:
        from jamma import jlinalg

        self._jlinalg = jlinalg
        self._n_threads = n_threads
        self._genotypes, self._phenotypes = _build_inputs(n_samples, n_snps)

        self._kinship_out: np.ndarray | None = None
        self._kinship_seed: np.ndarray | None = None
        self._eigen_work: np.ndarray | None = None
        self._eigenvectors: np.ndarray | None = None
        self._rotation_out: np.ndarray | None = None
        self._association: Callable[[], dict[str, np.ndarray]] | None = None

        if "kinship" in stages or "eigen" in stages:
            self._kinship_out = np.empty((n_samples, n_samples), dtype=np.float64)
            self._jlinalg.dsyrk(self._genotypes, out=self._kinship_out, beta=0.0)

        if "eigen" in stages:
            assert self._kinship_out is not None
            self._kinship_seed = self._kinship_out.copy()
            self._kinship_seed /= n_snps
            self._kinship_seed.flat[:: n_samples + 1] += 1e-6
            self._eigen_work = np.empty_like(self._kinship_seed)

        if "rotation" in stages:
            # Rotation needs a dense eigenvector-like matrix, not a timed
            # eigendecomposition. Generating it directly isolates DGEMM.
            rotation_rng = np.random.default_rng(20260802)
            self._eigenvectors = np.ascontiguousarray(
                rotation_rng.standard_normal((n_samples, n_samples))
            )
            self._rotation_out = np.empty((n_snps, n_samples), dtype=np.float64)

        if "association" in stages:
            self._association = self._bind_association(n_samples, n_snps)

        self._study: _Study | None = None
        if set(stages) & set(_RUN_STAGES):
            self._study = _Study(self._genotypes, self._phenotypes)

    def clear_output(self) -> None:
        """Delete the files of the last run, outside its timing."""
        if self._study is not None:
            self._study.clear_output()

    def run(self, stage: str) -> object:
        if stage in _RUN_STAGES:
            assert self._study is not None
            return self._study.run(stage)
        if stage == "kinship":
            return self._run_kinship()
        if stage == "eigen":
            return self._run_eigen()
        if stage == "rotation":
            return self._run_rotation()
        if stage == "association":
            assert self._association is not None
            return self._association()
        raise ValueError(f"unknown benchmark stage: {stage}")

    def _bind_association(
        self, n_samples: int, n_snps: int
    ) -> Callable[[], dict[str, np.ndarray]]:
        from jamma.lmm.runner_numpy import run_lmm_association_numpy
        from jamma.lmm.schema import LmmConfig

        eigenvalues = np.sort(
            np.random.default_rng(20260803).uniform(0.1, 2.0, n_samples)
        )
        eigenvectors = _householder_basis(n_samples)
        snp_info = _snp_info(n_snps)
        config = LmmConfig(lmm_mode=1, show_progress=False, check_memory=False)
        fields = ("beta", "se", "p_wald", "logl_H1", "l_remle")

        def run() -> dict[str, np.ndarray]:
            result = run_lmm_association_numpy(
                genotypes=self._genotypes,
                phenotypes=self._phenotypes,
                kinship=None,
                snp_info=snp_info,
                eigenvalues=eigenvalues,
                eigenvectors=eigenvectors,
                config=config,
            )
            rows = result.associations
            _require_every_snp("association", len(rows), n_snps)
            return {
                field: np.array([getattr(row, field) for row in rows], dtype=np.float64)
                for field in fields
            }

        return run

    def _run_kinship(self) -> np.ndarray:
        assert self._kinship_out is not None
        self._jlinalg.dsyrk(self._genotypes, out=self._kinship_out, beta=0.0)
        return self._kinship_out

    def _run_eigen(self) -> tuple[np.ndarray, np.ndarray]:
        assert self._kinship_seed is not None
        assert self._eigen_work is not None
        np.copyto(self._eigen_work, self._kinship_seed)
        eigenvalues, eigenvectors, _status = self._jlinalg.eigh(
            self._eigen_work, inplace=True
        )
        return eigenvalues, eigenvectors

    def _run_rotation(self) -> np.ndarray:
        assert self._eigenvectors is not None
        assert self._rotation_out is not None
        return self._jlinalg.dgemm(
            self._genotypes,
            self._eigenvectors,
            transa="T",
            out=self._rotation_out,
        )


def _peak_rss_bytes() -> int:
    """Largest resident size so far. macOS reports bytes and Linux kilobytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _worker(
    source_root: Path,
    n_samples: int,
    n_snps: int,
    n_threads: int,
    stages: tuple[str, ...],
) -> None:
    """Serve warmed stage timings over a line-oriented protocol.

    The log is off because nobody reads this worker's stderr until it fails, so
    the log of a whole run could fill the pipe and block it.
    """
    sys.path.insert(0, str(source_root / "src"))
    logger.remove()
    runner = _StageRunner(n_samples, n_snps, n_threads, stages)

    inputs_rss = _peak_rss_bytes()
    _, _, traced = traced_peak(lambda: [runner.run(stage) for stage in stages])
    memory = {
        "peak_traced_bytes": traced,
        "peak_rss_bytes": _peak_rss_bytes(),
        "inputs_rss_bytes": inputs_rss,
    }
    runner.clear_output()
    print(json.dumps(memory), flush=True)

    for command in sys.stdin:
        stage = command.strip()
        if stage == "stop":
            return
        if stage not in stages:
            raise ValueError(f"unknown worker command: {stage}")
        started = time.perf_counter()
        result = runner.run(stage)
        elapsed = time.perf_counter() - started
        print(json.dumps({"seconds": elapsed, "sha256": _digest(result)}), flush=True)
        runner.clear_output()


class _WorkerProcess:
    """One persistent worker, isolated to one source tree."""

    def __init__(
        self,
        source_root: Path,
        n_samples: int,
        n_snps: int,
        n_threads: int,
        stages: tuple[str, ...],
    ) -> None:
        self._source_root = source_root
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--source-root",
            str(source_root),
            "--samples",
            str(n_samples),
            "--snps",
            str(n_snps),
            "--threads",
            str(n_threads),
            "--stages",
            ",".join(stages),
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("benchmark worker pipes were not created")
        self.stdin = self.process.stdin
        self.stdout = self.process.stdout
        readings = self.stdout.readline()
        if not readings:
            error = self._read_error()
            self.close()
            raise RuntimeError(
                f"benchmark worker {source_root} failed to start: {error}"
            )
        self.memory: dict[str, int] = json.loads(readings)

    def measure(self, stage: str) -> tuple[float, str]:
        self.stdin.write(f"{stage}\n")
        self.stdin.flush()
        line = self.stdout.readline()
        if not line:
            raise RuntimeError(
                f"benchmark worker {self._source_root} exited while timing {stage}: "
                f"{self._read_error()}"
            )
        payload = json.loads(line)
        return float(payload["seconds"]), str(payload["sha256"])

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                self.stdin.write("stop\n")
                self.stdin.flush()
            except BrokenPipeError:
                pass
        self.process.wait(timeout=30)

    def _read_error(self) -> str:
        if self.process.stderr is None:
            return "no stderr available"
        return self.process.stderr.read().strip() or "no worker error output"


def _worker_start_order(block_index: int) -> tuple[str, str]:
    """Reverse worker creation order with each timing block."""
    return ("A", "B") if block_index % 2 == 0 else ("B", "A")


def _summarize_stage(
    stage: str,
    a_root: Path,
    b_root: Path,
    n_samples: int,
    n_snps: int,
    n_threads: int,
    schedule: list[list[str]],
    tolerate_output_mismatch: bool = False,
) -> dict[str, object]:
    timings: dict[str, list[float]] = {"A": [], "B": []}
    digests: dict[str, set[str]] = {"A": set(), "B": set()}
    memory: dict[str, list[dict[str, int]]] = {"A": [], "B": []}
    deltas: list[float] = []
    block_medians: list[float] = []

    roots = {"A": a_root, "B": b_root}
    for block_index, order in enumerate(schedule):
        worker_start_order = _worker_start_order(block_index)
        workers: dict[str, _WorkerProcess] = {}
        by_revision: dict[str, list[float]] = {"A": [], "B": []}
        chronological: list[float] = []
        try:
            for revision in worker_start_order:
                workers[revision] = _WorkerProcess(
                    roots[revision],
                    n_samples,
                    n_snps,
                    n_threads,
                    (stage,),
                )
                memory[revision].append(workers[revision].memory)
            for revision in order:
                seconds, digest = workers[revision].measure(stage)
                timings[revision].append(seconds)
                by_revision[revision].append(seconds)
                chronological.append(seconds)
                digests[revision].add(digest)
        finally:
            for worker in workers.values():
                worker.close()
        deltas.append(
            percent_change(
                statistics.median(by_revision["B"]),
                statistics.median(by_revision["A"]),
            )
        )
        block_medians.append(statistics.median(chronological))

    if len(digests["A"]) != 1 or len(digests["B"]) != 1:
        raise RuntimeError(
            f"{stage} output is not deterministic within a revision: "
            f"A={digests['A']} B={digests['B']}"
        )
    outputs_match = digests["A"] == digests["B"]
    if not outputs_match and not tolerate_output_mismatch:
        raise RuntimeError(
            f"{stage} output mismatch: A={digests['A']} B={digests['B']}. "
            "Pass --tolerate-output-mismatch to time revisions that differ "
            "in the last bits on purpose."
        )

    return {
        "outputs_match": outputs_match,
        "a_output_sha256": next(iter(digests["A"])),
        "b_output_sha256": next(iter(digests["B"])),
        **{
            f"{revision.lower()}_{reading}": [worker[reading] for worker in readings]
            for revision, readings in memory.items()
            for reading in readings[0]
        },
        **summarize_ab(timings, deltas, block_medians),
    }


def compare(
    a_root: Path,
    b_root: Path,
    n_samples: int,
    n_snps: int,
    n_threads: int,
    blocks: int,
    stages: tuple[str, ...],
    tolerate_output_mismatch: bool = False,
) -> dict[str, object]:
    """Compare every requested stage with balanced, correctness-checked A/B runs."""
    schedule = balanced_schedule(blocks)
    stage_results = {
        stage: _summarize_stage(
            stage,
            a_root,
            b_root,
            n_samples,
            n_snps,
            n_threads,
            schedule,
            tolerate_output_mismatch=tolerate_output_mismatch,
        )
        for stage in stages
    }

    return {
        "a_root": str(a_root),
        "b_root": str(b_root),
        "a_revision": git_revision(a_root),
        "b_revision": git_revision(b_root),
        "samples": n_samples,
        "snps": n_snps,
        "threads": n_threads,
        "blocks": blocks,
        "measurements_per_revision_per_stage": 2 * blocks,
        "stages": stage_results,
    }


def _parse_stages(value: str) -> tuple[str, ...]:
    stages = tuple(stage.strip() for stage in value.split(",") if stage.strip())
    invalid = sorted(set(stages) - set(_STAGES + _RUN_STAGES))
    if invalid:
        raise argparse.ArgumentTypeError(f"unknown stages: {', '.join(invalid)}")
    if not stages:
        raise argparse.ArgumentTypeError("at least one stage is required")
    if len(set(stages)) != len(stages):
        raise argparse.ArgumentTypeError("stages must not contain duplicates")
    return stages


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-root", type=Path)
    parser.add_argument("--b-root", type=Path)
    parser.add_argument("--samples", type=int, default=5_000)
    parser.add_argument("--snps", type=int, default=1_000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--stages", type=_parse_stages, default=_STAGES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--tolerate-output-mismatch",
        action="store_true",
        help="Report rather than abort when A and B outputs differ, for "
        "revisions that change the last bits on purpose. Each revision must "
        "still be deterministic with itself.",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--source-root", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.samples < 2:
        raise SystemExit("--samples must be >= 2")
    if args.snps < 1:
        raise SystemExit("--snps must be >= 1")
    if args.threads < 1:
        raise SystemExit("--threads must be >= 1")
    if args.worker:
        if args.source_root is None:
            raise SystemExit("--worker requires --source-root")
        _worker(
            args.source_root.resolve(),
            args.samples,
            args.snps,
            args.threads,
            args.stages,
        )
        return

    schedule = balanced_schedule(args.blocks)
    if args.dry_run:
        for stage in args.stages:
            for index, order in enumerate(schedule, start=1):
                print(f"stage={stage} block={index} order={','.join(order)}")
        return
    if args.a_root is None or args.b_root is None:
        raise SystemExit("comparison requires --a-root and --b-root")

    result = compare(
        args.a_root.resolve(),
        args.b_root.resolve(),
        args.samples,
        args.snps,
        args.threads,
        args.blocks,
        args.stages,
        tolerate_output_mismatch=args.tolerate_output_mismatch,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
