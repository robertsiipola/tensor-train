"""Tensor Train (TT) / Matrix Product State (MPS) utilities and algorithms.

This project implements the Tensor Train Multiplication (TTM) algorithm from
`static/2410.19747v2.pdf` using `quimb`.
"""

from __future__ import annotations

from .conventional import conventional_multiply
from .metrics import MultiplyStats, max_bond_dim, mps_nbytes, relative_overlap_error
from .ttm import ttm_multiply

__all__ = [
    "MultiplyStats",
    "conventional_multiply",
    "max_bond_dim",
    "mps_nbytes",
    "relative_overlap_error",
    "ttm_multiply",
]
