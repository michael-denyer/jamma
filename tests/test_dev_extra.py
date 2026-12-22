"""Tests that the ``dev`` extra mirrors ``[dependency-groups].dev``.

``uv sync`` installs the group and ``pip install -e '.[dev]'`` installs the
extra, so an entry missing from the extra breaks only the contributors who do
not use uv.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.tier0

_PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_dev_extra_is_the_dev_group_without_scipy():
    """The extra omits scipy, which would replace an ILP64 NumPy with LP64."""
    metadata = tomllib.loads(_PYPROJECT.read_text())
    extra = metadata["project"]["optional-dependencies"]["dev"]
    group = metadata["dependency-groups"]["dev"]
    scipy = [entry for entry in group if entry.startswith("scipy")]
    assert len(scipy) == 1
    assert sorted([*extra, *scipy]) == sorted(group)
