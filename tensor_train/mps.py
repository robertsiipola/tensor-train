from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import quimb.tensor as qtn


def physical_dims(mps: qtn.MatrixProductState) -> list[int]:
    dims: list[int] = []
    for a in mps.arrays:
        if a.ndim == 1:
            dims.append(int(a.shape[0]))
        else:
            dims.append(int(a.shape[-1]))
    return dims


def assert_compatible(phi: qtn.MatrixProductState, psi: qtn.MatrixProductState) -> None:
    if phi.nsites != psi.nsites:
        raise ValueError(f"Length mismatch: {phi.nsites} != {psi.nsites}.")
    if physical_dims(phi) != physical_dims(psi):
        raise ValueError("Physical dimensions mismatch between the two MPS inputs.")


def _as_3d(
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


def _squeeze_boundary(
    array3: np.ndarray,
    *,
    is_left_boundary: bool,
    is_right_boundary: bool,
) -> np.ndarray:
    if array3.ndim != 3:
        raise ValueError("Expected a 3D site tensor.")
    if is_left_boundary and is_right_boundary:
        if array3.shape[0] != 1 or array3.shape[1] != 1:
            raise ValueError("Invalid single-site boundary tensor shape.")
        return array3.reshape(array3.shape[2])
    if is_left_boundary:
        if array3.shape[0] != 1:
            raise ValueError("Invalid left boundary tensor shape.")
        return array3.reshape(array3.shape[1], array3.shape[2])
    if is_right_boundary:
        if array3.shape[1] != 1:
            raise ValueError("Invalid right boundary tensor shape.")
        return array3.reshape(array3.shape[0], array3.shape[2])
    return array3


def copy_contract_adjacent(
    left: np.ndarray,
    right: np.ndarray,
    *,
    left_is_left_boundary: bool,
    right_is_right_boundary: bool,
) -> np.ndarray:
    """Contract two adjacent sites with matching physical dims using a COPY tensor.

    Equivalent to (paper Eq. 9): for each physical index s,
        C[:, :, s] = left[:, :, s] @ right[:, :, s]
    """

    a = _as_3d(left, is_left_boundary=left_is_left_boundary, is_right_boundary=False)
    b = _as_3d(right, is_left_boundary=False, is_right_boundary=right_is_right_boundary)

    if a.shape[2] != b.shape[2]:
        raise ValueError("Physical dimension mismatch during COPY-contract.")
    if a.shape[1] != b.shape[0]:
        raise ValueError("Bond dimension mismatch during COPY-contract.")

    c = np.einsum("lmp,mrp->lrp", a, b, optimize=True)
    return _squeeze_boundary(
        c,
        is_left_boundary=left_is_left_boundary,
        is_right_boundary=right_is_right_boundary,
    )


def concatenate_with_rank1_bond(
    left_arrays: Sequence[np.ndarray],
    right_arrays: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Concatenate two MPS chains by inserting a rank-1 bond between them."""

    if not left_arrays or not right_arrays:
        raise ValueError("Both MPS chains must be non-empty.")

    if len(left_arrays) == 1:
        # Convert single-site (d,) or (1,1,d) to left boundary (1,d).
        a = _as_3d(left_arrays[0], is_left_boundary=True, is_right_boundary=True)
        left_last = a.reshape(1, a.shape[2])
        left_prefix: list[np.ndarray] = []
    else:
        left_prefix = list(left_arrays[:-1])
        a_last = _as_3d(
            left_arrays[-1],
            is_left_boundary=False,
            is_right_boundary=True,
        )
        left_last = a_last  # (l,1,d) already: internal once connected

    if len(right_arrays) == 1:
        b = _as_3d(right_arrays[0], is_left_boundary=True, is_right_boundary=True)
        right_first = b.reshape(1, b.shape[2])
        right_suffix: list[np.ndarray] = []
    else:
        right_suffix = list(right_arrays[1:])
        b_first = _as_3d(
            right_arrays[0],
            is_left_boundary=True,
            is_right_boundary=False,
        )
        right_first = b_first  # (1,r,d) already: internal once connected

    # Ensure the connecting bond has dimension 1.
    if left_last.ndim == 3:
        left_right_bond = int(left_last.shape[1])
    elif left_last.ndim == 2:
        left_right_bond = int(left_last.shape[0])
    else:
        raise ValueError("Left chain last tensor must be 2D or 3D for concatenation.")
    if left_right_bond != 1:
        raise ValueError("Left chain does not have a rank-1 right boundary.")
    if right_first.ndim == 3:
        right_left_bond = int(right_first.shape[0])
    elif right_first.ndim == 2:
        right_left_bond = int(right_first.shape[0])
    else:
        raise ValueError("Right chain first tensor must be 2D or 3D for concatenation.")
    if right_left_bond != 1:
        raise ValueError("Right chain does not have a rank-1 left boundary.")

    return [
        *left_prefix,
        left_last,
        right_first,
        *right_suffix,
    ]


def reversed_mps_arrays(mps: qtn.MatrixProductState) -> list[np.ndarray]:
    """Return raw arrays representing the MPS with reversed site order.

    Note: `quimb`'s `MatrixProductState.flip()` is implemented by relabeling
    indices/tags, which doesn't change the raw arrays. For algorithms that need
    the explicit reversed core order (like TTM concatenation), we construct the
    reversed arrays directly by reversing the array list and swapping the bond
    axes of 3D tensors.
    """

    arrays = list(mps.arrays)
    out: list[np.ndarray] = []
    for a in arrays[::-1]:
        if a.ndim == 3:
            out.append(a.transpose(1, 0, 2))
        else:
            out.append(a)
    return out
