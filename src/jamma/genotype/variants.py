"""Per-variant metadata shared by every genotype consumer.

``SnpMeta`` lives in ``jamma.genotype`` rather than ``jamma.lmm`` so that
genotype readers can build it without importing the LMM package.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np

SnpInfoRecord: TypeAlias = Mapping[str, str | int | float]
"""Caller-supplied SNP metadata row accepted by ``SnpMeta.from_dicts``.

The public batch runner accepts dictionaries with additional fields such as
MAF. A read-only mapping admits them while naming the value types consumed by
``SnpMeta``.
"""


@dataclass(frozen=True, slots=True)
class SnpMeta:
    """SNP metadata as one array per column in its paired source coordinate.

    Writers and result builders slice these arrays directly; nothing
    materialises a per-SNP dict. ``pos`` is normalised to int64 and ``chr``
    to str at construction, so downstream formatting needs no coercion. A full
    BED source uses file-global positions; a pre-sliced matrix may use local
    positions. The source paired with this value defines the identity.

    Attributes:
        chr: Chromosome identifier per SNP (str).
        rs: SNP identifier / rsID per SNP (str).
        pos: Base-pair position per SNP (int64).
        a1: Minor allele per SNP (str).
        a0: Major allele per SNP (str).
    """

    chr: np.ndarray
    rs: np.ndarray
    pos: np.ndarray
    a1: np.ndarray
    a0: np.ndarray

    def __post_init__(self) -> None:
        raw_pos = np.asarray(self.pos)
        if raw_pos.ndim != 1:
            raise ValueError(f"SnpMeta.pos must be 1-D, got ndim={raw_pos.ndim}")
        if raw_pos.size > 0 and raw_pos.dtype.kind == "b":
            raise ValueError("SnpMeta.pos must contain integer positions, got bool")
        pos_arr = raw_pos.astype(np.int64, copy=False)
        if raw_pos.dtype.kind == "f" and (
            not np.all(np.isfinite(raw_pos)) or not np.array_equal(raw_pos, pos_arr)
        ):
            raise ValueError("SnpMeta.pos must contain exact integer positions")

        str_cols: dict[str, np.ndarray] = {}
        for name in ("chr", "rs", "a1", "a0"):
            col = getattr(self, name)
            arr = (
                col
                if isinstance(col, np.ndarray) and col.dtype.kind == "U"
                else np.asarray(col, dtype=str)
            )
            if arr.ndim != 1:
                raise ValueError(f"SnpMeta.{name} must be 1-D, got ndim={arr.ndim}")
            str_cols[name] = arr

        n = len(str_cols["rs"])
        for name, arr in (
            ("chr", str_cols["chr"]),
            ("pos", pos_arr),
            ("a1", str_cols["a1"]),
            ("a0", str_cols["a0"]),
        ):
            if len(arr) != n:
                raise ValueError(
                    f"SnpMeta columns must share one length; "
                    f"{name} has {len(arr)}, rs has {n}"
                )

        object.__setattr__(self, "chr", str_cols["chr"])
        object.__setattr__(self, "rs", str_cols["rs"])
        object.__setattr__(self, "pos", pos_arr)
        object.__setattr__(self, "a1", str_cols["a1"])
        object.__setattr__(self, "a0", str_cols["a0"])

    def __len__(self) -> int:
        return len(self.rs)

    @classmethod
    def from_dicts(cls, snp_info: Sequence[SnpInfoRecord]) -> SnpMeta:
        """Parse a caller-supplied list of per-SNP dicts.

        The boundary for the public batch API. Requires the canonical keys
        chr/rs/pos/a1/a0 on every dict; raises KeyError on the first miss.
        """
        return cls(
            chr=np.array([str(s["chr"]) for s in snp_info], dtype=str),
            rs=np.array([str(s["rs"]) for s in snp_info], dtype=str),
            pos=np.array([int(s["pos"]) for s in snp_info], dtype=np.int64),
            a1=np.array([str(s["a1"]) for s in snp_info], dtype=str),
            a0=np.array([str(s["a0"]) for s in snp_info], dtype=str),
        )
