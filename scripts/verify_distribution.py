"""Verify JAMMA release archives and installed native files without implicit repair."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import importlib.util
import shutil
import sys
import sysconfig
import tarfile
import tempfile
import zipfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
SUPPORT = SRC / "jamma" / "_build_support"


def _build_inputs() -> tuple[set[str], list[str]]:
    """Read the checkout's build specifications without initializing JAMMA."""
    spec = importlib.util.spec_from_file_location(
        "_distribution_models", SUPPORT / "build_models.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load build models")
    models = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = models
    spec.loader.exec_module(models)
    paths = set(SUPPORT.glob("*.py"))
    stems = []
    for target in (models.LMM_ACCEL_SPEC, models.JLINALG_SPEC, models.MATRIX_TEXT_SPEC):
        package = SRC.joinpath("jamma", *target.package_parts)
        sources = package.joinpath(*target.source_parts)
        paths.update(sources / name for name in target.sources)
        for folder in (
            sources,
            *(package.joinpath(*parts) for parts in target.include_parts),
        ):
            paths.update(folder.glob("*.h"))
        stems.append(target.sys_module_key.replace(".", "/"))
    return {p.relative_to(SRC).as_posix() for p in paths}, stems


def _suffix(wheel: Path) -> str:
    """Translate a supported release tag to the CPython extension suffix."""
    _, python, abi, platform = wheel.stem.rsplit("-", 3)
    if python != abi or not abi.startswith("cp") or not abi[2:].isdigit():
        raise ValueError(f"Expected a native CPython wheel, got {wheel.name}")
    if platform.startswith("macosx_"):
        target = "darwin"
    elif platform.startswith(("manylinux", "linux_")) and platform.endswith("_x86_64"):
        target = "x86_64-linux-gnu"
    else:
        raise ValueError(f"Unsupported release platform {platform}")
    return f".cpython-{abi[2:]}-{target}.so"


def verify_archive(path: Path) -> None:
    """Check the exact member paths before any installer or import can run."""
    sources, stems = _build_inputs()
    errors = []
    if path.suffix == ".whl":
        suffix = _suffix(path)
        with zipfile.ZipFile(path) as archive:
            files = [p.filename for p in archive.infolist() if p.file_size]
        missing = sources.difference(files)
        for stem in stems:
            matches = [
                p
                for p in files
                if p.startswith(stem + ".") and p.endswith((".so", ".pyd"))
            ]
            if matches != [stem + suffix]:
                errors.append(f"Expected exactly {stem + suffix}, found {matches}")
    elif path.name.endswith(".tar.gz"):
        root = path.name.removesuffix(".tar.gz")
        with tarfile.open(path, "r:gz") as tar:
            members = {p.name for p in tar if p.isfile() and p.size}
        required = {f"{root}/src/{p}" for p in sources}
        required.update({f"{root}/hatch_build.py", f"{root}/pyproject.toml"})
        missing = required - members
    else:
        raise ValueError(f"Unsupported distribution {path}")
    if missing:
        errors.append(f"Missing build inputs: {sorted(missing)}")
    if errors:
        raise ValueError(f"{path.name}: " + " | ".join(errors))


def verify_install(*, load: bool, wheel: Path | None = None) -> None:
    """Compare files with wheel RECORD hashes and optionally the archive itself."""
    dist = importlib.metadata.distribution("jamma")
    files = {p.as_posix(): p for p in dist.files or ()}
    _, stems = _build_inputs()
    for stem in stems:
        name = stem + sysconfig.get_config_var("EXT_SUFFIX")
        entry = files.get(name)
        if entry is None or entry.hash is None:
            raise ValueError(f"Missing installed RECORD hash for {name}")
        path = Path(str(dist.locate_file(name)))
        if load:
            loaded = importlib.import_module(stem.replace("/", "."))
            if not loaded.__file__ or not path.samefile(loaded.__file__):
                raise ValueError(
                    f"Unexpected loaded extension {loaded.__file__}, expected {path}"
                )
        data = path.read_bytes()
        digest = hashlib.new(entry.hash.mode, data).digest()
        if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != entry.hash.value:
            raise ValueError(f"Installed bytes differ from RECORD for {name}")
        if wheel is not None:
            with zipfile.ZipFile(wheel) as archive:
                if data != archive.read(name):
                    raise ValueError(
                        f"Installed bytes differ from {wheel.name} for {name}"
                    )


def verify_repair() -> None:
    """Exercise missing-library recovery separately, in a disposable installation."""
    dist = importlib.metadata.distribution("jamma")
    _, stems = _build_inputs()
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        shutil.copytree(
            str(dist.locate_file("jamma")),
            root / "jamma",
            ignore=shutil.ignore_patterns("*.so", "__pycache__"),
        )
        sys.path.insert(0, directory)
        try:
            importlib.import_module("jamma.io._native_matrix_writer").native_formatter()
            for stem in stems:
                path = root / (stem + suffix)
                loaded = importlib.import_module(stem.replace("/", "."))
                if (
                    not loaded.__file__
                    or not path.is_file()
                    or not path.samefile(loaded.__file__)
                ):
                    raise ValueError(f"Missing rebuilt extension {path}")
        finally:
            sys.path.pop(0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="*")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--installed", action="store_true")
    mode.add_argument("--loaded", action="store_true")
    mode.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    if args.repair:
        verify_repair()
    elif args.installed or args.loaded:
        verify_install(load=args.loaded, wheel=next(iter(args.archives), None))
    elif args.archives:
        for archive in args.archives:
            verify_archive(archive)
    else:
        parser.error("provide an archive or an installation check")
    print("Distribution verification passed")


if __name__ == "__main__":
    main()
