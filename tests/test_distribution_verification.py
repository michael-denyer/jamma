"""Native release packaging must be checkable without importing JAMMA."""

import io
import tarfile
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.tier0
SRC = Path(__file__).resolve().parents[1] / "src"
NATIVE = ("lmm/_lmm_accel", "jlinalg/_jlinalg", "io/_matrix_text")
SUFFIX = ".cpython-312-x86_64-linux-gnu.so"


def _sources():
    package = SRC / "jamma"
    return {
        p.relative_to(SRC).as_posix()
        for glob in ("_build_support/*.py", "**/*.c", "**/*.h", "**/*.cpp")
        for p in package.glob(glob)
    }


@pytest.mark.parametrize(
    "missing",
    [
        None,
        *NATIVE,
        "_build_support/build_execution.py",
        "lmm/_lmm_support.h",
        "io/_matrix_text.cpp",
        "jlinalg/src/eigh.c",
    ],
)
def test_native_wheel_members(tmp_path, missing):
    from scripts.verify_distribution import verify_archive

    wheel = tmp_path / "jamma-1.0-cp312-cp312-manylinux_2_28_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for source in _sources() - {f"jamma/{missing}"}:
            archive.writestr(source, b"source")
        for stem in NATIVE:
            suffix = SUFFIX if stem != missing else SUFFIX.replace("312", "313")
            archive.writestr(f"jamma/{stem}{suffix}", b"native")
    if missing:
        with pytest.raises(ValueError, match=missing):
            verify_archive(wheel)
    else:
        verify_archive(wheel)
        with zipfile.ZipFile(wheel, "a") as archive:
            archive.writestr("jamma/io/_matrix_text.so", b"duplicate")
        with pytest.raises(ValueError, match="_matrix_text"):
            verify_archive(wheel)


@pytest.mark.parametrize(
    "missing",
    [None, "jamma/_build_support/load_proof.py", "jamma/jlinalg/include/jlinalg.h"],
)
def test_versioned_sdist_members(tmp_path, missing):
    from scripts.verify_distribution import verify_archive

    path = tmp_path / "jamma-1.0.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for source in _sources() - {missing}:
            info = tarfile.TarInfo(f"jamma-1.0/src/{source}")
            info.size = 1
            archive.addfile(info, io.BytesIO(b"x"))
        for name in ("hatch_build.py", "pyproject.toml"):
            info = tarfile.TarInfo(f"jamma-1.0/{name}")
            info.size = 1
            archive.addfile(info, io.BytesIO(b"x"))
    if missing:
        with pytest.raises(ValueError, match=missing):
            verify_archive(path)
    else:
        verify_archive(path)
