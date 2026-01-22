from __future__ import annotations

from typing import Literal, overload

import numpy as np
import quimb.tensor as qtn

from .metrics import MultiplyStats, max_bond_dim, mps_nbytes
from .mps import _as_3d, _squeeze_boundary, assert_compatible


@overload
def conventional_multiply(
    phi: qtn.MatrixProductState,
    psi: qtn.MatrixProductState,
    *,
    eps: float = 1e-14,
    max_bond: int | None = None,
    return_stats: Literal[False] = False,
) -> qtn.MatrixProductState: ...


@overload
def conventional_multiply(
    phi: qtn.MatrixProductState,
    psi: qtn.MatrixProductState,
    *,
    eps: float = 1e-14,
    max_bond: int | None = None,
    return_stats: Literal[True],
) -> tuple[qtn.MatrixProductState, MultiplyStats]: ...


def conventional_multiply(
    phi: qtn.MatrixProductState,
    psi: qtn.MatrixProductState,
    *,
    eps: float = 1e-14,
    max_bond: int | None = None,
    return_stats: bool = False,
) -> qtn.MatrixProductState | tuple[qtn.MatrixProductState, MultiplyStats]:
    """Element-wise multiply two MPS via the conventional Kronecker-bond product.

    This constructs the exact (uncompressed) TT cores:
        Π_i[s] = K_i[s] ⊗ M_i[s]
    and then optionally compresses the resulting MPS.
    """

    assert_compatible(phi, psi)
    arrays_phi = list(phi.arrays)
    arrays_psi = list(psi.arrays)

    if len(arrays_phi) == 0:
        raise ValueError("Empty MPS is not supported.")

    product_arrays: list[np.ndarray] = []
    n = len(arrays_phi)

    for i, (a_raw, b_raw) in enumerate(zip(arrays_phi, arrays_psi, strict=True)):
        a = _as_3d(a_raw, is_left_boundary=(i == 0), is_right_boundary=(i == n - 1))
        b = _as_3d(b_raw, is_left_boundary=(i == 0), is_right_boundary=(i == n - 1))

        if a.shape[2] != b.shape[2]:
            raise ValueError("Physical dimension mismatch.")

        la, ra, d = a.shape
        lb, rb, _ = b.shape

        # For each physical index s, take the Kronecker product of the two
        # corresponding matrices.
        # tmp has axes (la, lb, ra, rb, d) = (left_phi, left_psi, right_phi, right_psi, phys)
        tmp = np.einsum("acp,bdp->abcdp", a, b, optimize=True).reshape(
            la * lb, ra * rb, d
        )
        product_arrays.append(
            _squeeze_boundary(
                tmp,
                is_left_boundary=(i == 0),
                is_right_boundary=(i == n - 1),
            )
        )

    mps = qtn.MatrixProductState(product_arrays, shape="lrp")
    peak_bytes = mps_nbytes(mps)
    peak_bond = max_bond_dim(mps)

    if eps > 0.0 or (max_bond is not None):
        mps.compress_all_1d_(
            max_bond=max_bond,
            cutoff=eps,
            cutoff_mode="rsum2",
        )

    if return_stats:
        return mps, MultiplyStats(swaps=0, peak_bytes=peak_bytes, peak_bond=peak_bond)
    return mps
