"""Quick micro-benchmark for TT element-wise multiplication.

This script compares:

- `tensor_train.ttm.ttm_multiply` (TTM algorithm)
- `tensor_train.conventional.conventional_multiply` (baseline)

It generates random MPS inputs using `quimb` and reports runtime along with a
few coarse diagnostics (peak bytes, peak bond, swap count).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

import quimb.tensor as qtn

from tensor_train.conventional import conventional_multiply
from tensor_train.ttm import ttm_multiply


def _run_once(
    *,
    method: str,
    phi: qtn.MatrixProductState,
    psi: qtn.MatrixProductState,
    eps: float,
    max_bond: int | None,
) -> dict:
    """Run one multiplication and return timing + diagnostic data.

    Args:
        method: Either `"ttm"` or `"conventional"`.
        phi: Left input MPS.
        psi: Right input MPS.
        eps: Truncation threshold.
        max_bond: Optional maximum bond dimension.

    Returns:
        A dictionary with keys: `"method"`, `"time_s"`, `"swaps"`, `"peak_bytes"`,
        and `"peak_bond"`.

    Raises:
        ValueError: If `method` is not recognized.
    """

    t0 = time.perf_counter()
    if method == "ttm":
        _, stats = ttm_multiply(phi, psi, eps=eps, max_bond=max_bond, return_stats=True)
    elif method == "conventional":
        _, stats = conventional_multiply(
            phi, psi, eps=eps, max_bond=max_bond, return_stats=True
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    t1 = time.perf_counter()
    return {"method": method, "time_s": t1 - t0, **asdict(stats)}


def main() -> None:
    """CLI entrypoint."""

    p = argparse.ArgumentParser(
        description="Benchmark TT element-wise multiplication (TTM vs conventional)."
    )
    p.add_argument("--n", type=int, default=28, help="Number of sites (TT length).")
    p.add_argument("--chi-phi", type=int, default=64, help="Bond dimension for φ.")
    p.add_argument("--chi-psi", type=int, default=64, help="Bond dimension for ψ.")
    p.add_argument(
        "--phys-dim", type=int, default=2, help="Physical dimension per site."
    )
    p.add_argument(
        "--eps",
        type=float,
        default=1e-14,
        help="Relative SVD truncation threshold (rsum2).",
    )
    p.add_argument(
        "--max-bond", type=int, default=0, help="Optional max bond; 0 disables."
    )
    p.add_argument("--seed", type=int, default=1, help="RNG seed.")
    p.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of repeats per method (report best time).",
    )
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = p.parse_args()

    max_bond = None if args.max_bond == 0 else args.max_bond

    phi = qtn.MPS_rand_state(
        args.n, bond_dim=args.chi_phi, phys_dim=args.phys_dim, seed=args.seed
    )
    psi = qtn.MPS_rand_state(
        args.n, bond_dim=args.chi_psi, phys_dim=args.phys_dim, seed=args.seed + 1
    )

    results: list[dict] = []
    for method in ("ttm", "conventional"):
        runs = [
            _run_once(method=method, phi=phi, psi=psi, eps=args.eps, max_bond=max_bond)
            for _ in range(args.repeats)
        ]
        best = min(runs, key=lambda r: r["time_s"])
        results.append(best)

    if args.json:
        print(
            json.dumps(
                {"params": vars(args), "results": results}, indent=2, sort_keys=True
            )
        )
        return

    print(
        f"n={args.n} phys_dim={args.phys_dim} chi_phi={args.chi_phi} chi_psi={args.chi_psi} eps={args.eps} max_bond={max_bond}"
    )
    for r in results:
        peak_mib = r["peak_bytes"] / (1024 * 1024)
        print(
            f"{r['method']:12s} time={r['time_s']:.4f}s  peak={peak_mib:9.3f} MiB  peak_bond={r['peak_bond']:4d}  swaps={r['swaps']:6d}"
        )


if __name__ == "__main__":
    main()
