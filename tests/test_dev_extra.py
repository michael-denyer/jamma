"""Tests that the ``dev`` extra mirrors ``[dependency-groups].dev``.

``uv sync`` installs the group and ``pip install -e '.[dev]'`` installs the
extra, so an entry missing from the extra breaks only the contributors who do
not use uv.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.tier0

_PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_dev_extra_is_the_dev_group_without_scipy():
    """The extra leaves scipy out: its LP64 NumPy replaces an ILP64 one."""
    metadata = tomllib.loads(_PYPROJECT.read_text())
    extra = metadata["project"]["optional-dependencies"]["dev"]
    group = metadata["dependency-groups"]["dev"]
    without_scipy = [entry for entry in group if not re.match(r"scipy\b", entry)]
    assert len(without_scipy) == len(group) - 1
    assert sorted(extra) == sorted(without_scipy)
