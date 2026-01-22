from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import quimb.tensor as qtn


@dataclass(frozen=True, slots=True)
class MultiplyStats:
    swaps: int
    peak_bytes: int
    peak_bond: int


def mps_nbytes(mps: qtn.MatrixProductState) -> int:
    return int(sum(a.nbytes for a in mps.arrays))


def _as_3d_site_tensor(
    array: np.ndarray,
    *,
    is_left_boundary: bool,
    is_right_boundary: bool,
) -> np.ndarray:
    if array.ndim == 3:
        return array
    if array.ndim == 2:
        if is_left_boundary and not is_right_boundary:
            r, d = array.shape
            return array.reshape(1, r, d)
        if is_right_boundary and not is_left_boundary:
            left_bond, d = array.shape
            return array.reshape(left_bond, 1, d)
        raise ValueError("Unexpected 2D tensor that is not a boundary tensor.")
    if array.ndim == 1:
        (d,) = array.shape
        return array.reshape(1, 1, d)
    raise ValueError(f"Unsupported site tensor ndim={array.ndim}.")


def max_bond_dim(mps: qtn.MatrixProductState) -> int:
    arrays = list(mps.arrays)
    if not arrays:
        return 0
    if len(arrays) == 1:
        return 1

    arrays3 = [
        _as_3d_site_tensor(
            a,
            is_left_boundary=(i == 0),
            is_right_boundary=(i == len(arrays) - 1),
        )
        for i, a in enumerate(arrays)
    ]

    max_dim = 1
    for i in range(len(arrays3) - 1):
        r = int(arrays3[i].shape[1])
        l_next = int(arrays3[i + 1].shape[0])
        if r != l_next:
            raise ValueError(
                "Invalid MPS: adjacent bond dimensions don't match "
                f"(site {i} right={r}, site {i + 1} left={l_next})."
            )
        max_dim = max(max_dim, r)
    return max_dim


def relative_overlap_error(
    omega: qtn.MatrixProductState,
    rho: qtn.MatrixProductState,
) -> float:
    """Return Γ = 1 - |<ω|ρ>|^2 / (||ω||^2 ||ρ||^2).

    This is the paper's error metric (Eq. 12) generalized to complex states by
    taking the absolute value of the overlap.
    """

    inner = omega.overlap(rho)
    num = float(abs(inner) ** 2)
    den = float(omega.norm() ** 2) * float(rho.norm() ** 2)
    if den == 0.0:
        raise ZeroDivisionError("Cannot compute overlap error with zero-norm state.")
    return float(1.0 - num / den)
