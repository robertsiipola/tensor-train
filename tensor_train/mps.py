"""Helpers for working with `quimb` MatrixProductState arrays.

`quimb.tensor.MatrixProductState` stores each site tensor as a raw NumPy array.
Depending on boundary position, `quimb` may use different ranks:

- Single-site chain: `(d,)`
- Left boundary: `(r, d)` representing `(right_bond, physical)`
- Right boundary: `(l, d)` representing `(left_bond, physical)`
- Internal: `(l, r, d)` representing `(left_bond, right_bond, physical)`

This module normalizes those cases to a consistent 3D `(l, r, d)` view when
needed, and implements small tensor-network operations required by TTM.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import quimb.tensor as qtn


def physical_dims(mps: qtn.MatrixProductState) -> list[int]:
    """Return the physical dimension per site.

    Args:
        mps: The MPS to inspect.

    Returns:
        A list of length ``mps.nsites`` containing each site's physical
        dimension.
    """

    dims: list[int] = []
    for a in mps.arrays:
        if a.ndim == 1:
            dims.append(int(a.shape[0]))
        else:
            dims.append(int(a.shape[-1]))
    return dims


def assert_compatible(phi: qtn.MatrixProductState, psi: qtn.MatrixProductState) -> None:
    """Validate that two MPS have the same length and physical dimensions.

    Args:
        phi: First MPS.
        psi: Second MPS.

    Raises:
        ValueError: If the chain lengths or physical dimensions do not match.
    """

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
    """View a site tensor as a 3D array with axes ``(left, right, physical)``.

    Args:
        array: Raw site tensor array from `quimb`.
        is_left_boundary: Whether this site is the first site in the chain.
        is_right_boundary: Whether this site is the last site in the chain.

    Returns:
        A 3D array of shape ``(l, r, d)``.

    Raises:
        ValueError: If the input has an unsupported rank or an unexpected 2D
            shape for the provided boundary flags.
    """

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
    """Convert a 3D `(l, r, d)` site tensor back into `quimb`'s boundary shapes.

    Args:
        array3: The 3D site tensor of shape ``(l, r, d)``.
        is_left_boundary: Whether this site is the first site in the chain.
        is_right_boundary: Whether this site is the last site in the chain.

    Returns:
        A tensor with rank 1, 2, or 3, following the same boundary conventions
        as `quimb.tensor.MatrixProductState.arrays`.

    Raises:
        ValueError: If `array3` is not 3D or has incompatible boundary shapes.
    """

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
    """Merge two adjacent sites using a local COPY-tensor contraction.

    This is equivalent to paper Eq. (9): for each physical index ``s``,

        ``C[:, :, s] = left[:, :, s] @ right[:, :, s]``.

    Args:
        left: Left site tensor. Shape depends on boundary position.
        right: Right site tensor. Shape depends on boundary position.
        left_is_left_boundary: Whether ``left`` is the first site in the chain.
        right_is_right_boundary: Whether ``right`` is the last site in the chain.

    Returns:
        A single merged site tensor with the same physical dimension as the
        inputs, with boundary rank reduced if it becomes a boundary tensor.

    Raises:
        ValueError: If the physical dimensions do not match, or if the bond
            dimensions are not compatible for matrix multiplication.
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
    """Concatenate two MPS chains by inserting a rank-1 bond between them.

    This function expects the right boundary of the left chain and the left
    boundary of the right chain to be rank-1 (bond dimension 1), which is the
    standard boundary condition for MPS representing a vector.

    Args:
        left_arrays: Raw arrays of the left chain (in site order).
        right_arrays: Raw arrays of the right chain (in site order).

    Returns:
        A new list of arrays representing the concatenated chain.

    Raises:
        ValueError: If either chain is empty or if the connecting boundary bond
            dimensions are not 1.
    """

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

    Args:
        mps: The input MPS.

    Returns:
        A list of site tensors in reversed order, with bond axes swapped for
        3D tensors so that the returned arrays form a valid reversed MPS when
        passed to `quimb.tensor.MatrixProductState(..., shape="lrp")`.
    """

    arrays = list(mps.arrays)
    out: list[np.ndarray] = []
    for a in arrays[::-1]:
        if a.ndim == 3:
            out.append(a.transpose(1, 0, 2))
        else:
            out.append(a)
    return out
