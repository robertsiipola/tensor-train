"""Tensor Train Multiplication (TTM).

This module implements the element-wise multiplication algorithm described in
Section II.B of `static/2410.19747v2.pdf` using `quimb` MPS primitives:

- Build the concatenated MPS (Eq. 8).
- Perform SWAP operations with truncation (Eq. 10) via `swap_site_to_`.
- Merge adjacent sites via the COPY-tensor contraction (Eq. 9).
"""

from __future__ import annotations

from typing import Literal, overload

import quimb.tensor as qtn

from .metrics import MultiplyStats, max_bond_dim, mps_nbytes
from .mps import (
    assert_compatible,
    concatenate_with_rank1_bond,
    copy_contract_adjacent,
    reversed_mps_arrays,
)


@overload
def ttm_multiply(
    phi: qtn.MatrixProductState,
    psi: qtn.MatrixProductState,
    *,
    eps: float = 1e-14,
    max_bond: int | None = None,
    return_stats: Literal[False] = False,
) -> qtn.MatrixProductState: ...


@overload
def ttm_multiply(
    phi: qtn.MatrixProductState,
    psi: qtn.MatrixProductState,
    *,
    eps: float = 1e-14,
    max_bond: int | None = None,
    return_stats: Literal[True],
) -> tuple[qtn.MatrixProductState, MultiplyStats]: ...


def ttm_multiply(
    phi: qtn.MatrixProductState,
    psi: qtn.MatrixProductState,
    *,
    eps: float = 1e-14,
    max_bond: int | None = None,
    return_stats: bool = False,
) -> qtn.MatrixProductState | tuple[qtn.MatrixProductState, MultiplyStats]:
    """Element-wise multiply two TT/MPS states using the TTM algorithm.

    The output represents the element-wise product ``omega = phi ⊙ psi``.

    This follows Section II.B of `static/2410.19747v2.pdf`:

    1) Reverse the core order of ``psi`` (Eq. 8).
    2) Concatenate ``phi`` and the reversed ``psi`` with a rank-1 bond.
    3) For ``i = n-1 .. 0``:
       - SWAP the next reversed-``psi`` site left to position ``i+1``, applying
         SVD truncation using the paper's relative-sum-of-squares rule (Eq. 10).
       - Merge sites ``(i, i+1)`` using a local COPY-tensor contraction (Eq. 9).

    Args:
        phi: Left input TT/MPS as a `quimb.tensor.MatrixProductState`.
        psi: Right input TT/MPS as a `quimb.tensor.MatrixProductState`.
        eps: Relative truncation threshold for each SWAP SVD. This is passed to
            `quimb` using ``cutoff_mode="rsum2"`` and corresponds to Eq. (10) in
            the paper. Use ``0.0`` to disable truncation.
        max_bond: Optional cap on the intermediate bond dimension during SWAP
            truncations. Set to `None` for no explicit cap.
        return_stats: If `True`, also return `MultiplyStats` with diagnostics.

    Returns:
        The product TT/MPS as a `quimb.tensor.MatrixProductState`. If
        ``return_stats=True``, returns ``(mps, stats)``.

    Raises:
        ValueError: If the inputs have different length or physical dimensions.
    """

    assert_compatible(phi, psi)
    n = phi.nsites

    # Paper Eq. (8) uses ψ cores in reversed order to reduce SWAP steps.
    psi_rev_arrays = reversed_mps_arrays(psi)
    arrays = concatenate_with_rank1_bond(list(phi.arrays), psi_rev_arrays)
    mps = qtn.MatrixProductState(arrays, shape="lrp")

    swaps = 0
    peak_bytes = mps_nbytes(mps)
    peak_bond = max_bond_dim(mps)

    for i in range(n - 1, -1, -1):
        # Invariant of the construction: the next site from the reversed ψ
        # chain sits at position `n` and must be moved left to `i + 1`.
        src = n
        dst = i + 1
        if src != dst:
            info: dict[str, object] = {"cur_orthog": "calc"}
            mps.swap_site_to_(
                src,
                dst,
                info=info,
                cutoff=eps,
                cutoff_mode="rsum2",
                max_bond=max_bond,
                absorb="right",
            )
            swaps += src - dst
            peak_bytes = max(peak_bytes, mps_nbytes(mps))
            peak_bond = max(peak_bond, max_bond_dim(mps))

        arrays = list(mps.arrays)
        merged = copy_contract_adjacent(
            arrays[i],
            arrays[i + 1],
            left_is_left_boundary=(i == 0),
            right_is_right_boundary=(i + 1 == len(arrays) - 1),
        )

        arrays = [*arrays[:i], merged, *arrays[i + 2 :]]
        mps = qtn.MatrixProductState(arrays, shape="lrp")

        peak_bytes = max(peak_bytes, mps_nbytes(mps))
        peak_bond = max(peak_bond, max_bond_dim(mps))

    if return_stats:
        return mps, MultiplyStats(
            swaps=swaps, peak_bytes=peak_bytes, peak_bond=peak_bond
        )
    return mps
