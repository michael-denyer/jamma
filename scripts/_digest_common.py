from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from jamma import jlinalg

REPO_ROOT = Path(__file__).resolve().parent.parent


def _feed(h: Any, value: Any) -> None:
    if value is None:
        h.update(b"N|")
    elif isinstance(value, bool):
        h.update(b"b|" + repr(value).encode())
    elif isinstance(value, int):
        h.update(b"i|" + repr(value).encode())
    elif isinstance(value, float):
        h.update(b"f|" + struct.pack("<d", value))
    elif isinstance(value, str):
        h.update(b"s|" + value.encode() + b"|")
    elif isinstance(value, bytes):
        h.update(b"B|" + value)
    else:
        raise TypeError(f"cannot digest {type(value).__name__}")


def digest_values(*values: Any) -> str:
    h = hashlib.sha256()
    for value in values:
        _feed(h, value)
    return h.hexdigest()


def digest_array(arr: np.ndarray) -> str:
    arr = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(repr(arr.shape).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def digest_matrix_files(folder: Path) -> dict[str, str]:
    """Digest each ``.npy`` file in ``folder``, keyed by the matrix that it holds.

    The key is the last part of the name, such as ``cXX``, ``chr1`` or ``eigenU``,
    because the full name of an eigen file holds an id that is random in each run.
    """
    return {
        path.stem.rpartition(".")[2]: digest_array(np.load(path))
        for path in sorted(folder.glob("*.npy"))
    }


def phenotypes_missing_every_tenth(fam: Path, dest: Path) -> Path:
    """Write a ``-p`` file over ``fam`` with samples 1, 11, 21 and so on missing.

    The first sample is missing, so keeping the wrong rows of a full kinship
    matrix changes every digest that depends on it.
    """
    values = [row.split()[5] for row in fam.read_text().splitlines()]
    values[::10] = ["NA"] * len(values[::10])
    path = dest / "every_tenth_missing.txt"
    path.write_text("\n".join(values) + "\n")
    return path


def _header() -> dict[str, Any]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        sha = None
    return {
        "blas_backend": jlinalg.blas_backend,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "mkl_cbwr": os.environ.get("MKL_CBWR"),
        "sha": sha,
    }


def _load(path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    payload = json.loads(path.read_text())
    return payload["header"], payload["digests"]


def _diff(path_a: Path, path_b: Path) -> int:
    header_a, digests_a = _load(path_a)
    header_b, digests_b = _load(path_b)

    for field in ("blas_backend", "platform", "mkl_cbwr"):
        if header_a.get(field) != header_b.get(field):
            print(
                f"ERROR: {field} differs between runs "
                f"({header_a.get(field)!r} vs {header_b.get(field)!r}); "
                f"a digest comparison across {field} values is meaningless.",
                file=sys.stderr,
            )
            return 2

    keys_a, keys_b = set(digests_a), set(digests_b)
    shared = keys_a & keys_b
    if not shared:
        print(
            f"ERROR: no shared keys ({len(keys_a)} in A, {len(keys_b)} in B); "
            "this comparison proves nothing.",
            file=sys.stderr,
        )
        return 2

    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)
    differing = sorted(k for k in shared if digests_a[k] != digests_b[k])

    for label, keys in (("only in A", only_a), ("only in B", only_b)):
        if keys:
            print(f"{len(keys)} key(s) {label} (coverage change, not compared):")
            for key in keys:
                print(f"  {key}")

    if differing:
        print(f"{len(differing)} keys differ:", file=sys.stderr)
        for key in differing:
            print(f"  {key}  A={digests_a[key]}  B={digests_b[key]}", file=sys.stderr)
        return 1

    print(f"0 keys differ ({len(shared)} shared, {len(shared)} identical)")
    return 0


def run_cli(
    name: str,
    description: str | None,
    compute_all: Callable[[], dict[str, str]],
    argv: list[str] | None,
) -> int:
    parser = argparse.ArgumentParser(description=description)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, metavar="FILE", help="write digests to FILE")
    group.add_argument(
        "--diff",
        nargs=2,
        type=Path,
        metavar=("A", "B"),
        help="compare two digest files",
    )
    args = parser.parse_args(argv)

    if args.diff is not None:
        return _diff(*args.diff)
    payload = {"header": _header(), "digests": compute_all()}
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"{name}: {len(payload['digests'])} keys -> {args.out}")
    return 0
