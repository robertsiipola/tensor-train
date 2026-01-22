from __future__ import annotations

import numpy as np
import quimb.tensor as qtn

from tensor_train.conventional import conventional_multiply
from tensor_train.metrics import MultiplyStats, relative_overlap_error
from tensor_train.mps import reversed_mps_arrays
from tensor_train.ttm import ttm_multiply


def test_reversed_mps_arrays_matches_quimb_flip() -> None:
    psi = qtn.MPS_rand_state(6, bond_dim=5, phys_dim=2, seed=3)
    psi_flip = psi.flip(inplace=False)
    psi_manual = qtn.MatrixProductState(reversed_mps_arrays(psi), shape="lrp")

    v_flip = np.asarray(psi_flip.to_dense()).reshape(-1)
    v_manual = np.asarray(psi_manual.to_dense()).reshape(-1)
    assert np.allclose(v_manual, v_flip)


def test_exactness_eps0_matches_dense() -> None:
    for n in (1, 2, 5):
        phi = qtn.MPS_rand_state(n, bond_dim=3, phys_dim=2, seed=1)
        psi = qtn.MPS_rand_state(n, bond_dim=4, phys_dim=2, seed=2)

        ref = np.asarray(phi.to_dense()).reshape(-1) * np.asarray(
            psi.to_dense()
        ).reshape(-1)

        omega_conv = conventional_multiply(phi, psi, eps=0.0)
        omega_ttm = ttm_multiply(phi, psi, eps=0.0)

        out_conv = np.asarray(omega_conv.to_dense()).reshape(-1)
        out_ttm = np.asarray(omega_ttm.to_dense()).reshape(-1)

        assert np.allclose(out_conv, ref)
        assert np.allclose(out_ttm, ref)


def test_ttm_matches_conventional_with_truncation() -> None:
    n = 8
    phi = qtn.MPS_rand_state(n, bond_dim=8, phys_dim=2, seed=10)
    psi = qtn.MPS_rand_state(n, bond_dim=8, phys_dim=2, seed=11)

    omega_conv = conventional_multiply(phi, psi, eps=1e-10, max_bond=64)
    omega_ttm = ttm_multiply(phi, psi, eps=1e-10, max_bond=64)

    # They don't have to be identical (different compression paths), but the
    # overlap error should be very small for a tight truncation.
    gamma = relative_overlap_error(omega_ttm, omega_conv)
    assert gamma < 1e-8


def test_ttm_stats_swaps_count() -> None:
    n = 7
    phi = qtn.MPS_rand_state(n, bond_dim=4, phys_dim=2, seed=20)
    psi = qtn.MPS_rand_state(n, bond_dim=4, phys_dim=2, seed=21)

    _, stats = ttm_multiply(phi, psi, eps=0.0, return_stats=True)
    assert isinstance(stats, MultiplyStats)
    assert stats.swaps == n * (n - 1) // 2
