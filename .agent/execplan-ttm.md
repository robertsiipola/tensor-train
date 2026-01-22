# Implement Tensor Train Multiplication (TTM) from `static/2410.19747v2.pdf`

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` must be kept up to date as work proceeds.

This repository includes an ExecPlan spec at `.agent/PLANS.md`. This document must be maintained in accordance with that file.

## Purpose / Big Picture

Implement the “Tensor Train Multiplication (TTM)” algorithm described in `static/2410.19747v2.pdf` (Michailidis, Fenton, Kiffner; arXiv:2410.19747v2, Oct 29 2024). After this change, a user can multiply two tensor trains (tensor networks in matrix-product-state / “TT” form) element-wise with memory scaling that is quadratic in bond dimension and runtime scaling that is cubic in bond dimension (subject to truncation), rather than the conventional approach whose dominant scaling is worse in bond dimension.

The main “it works” demonstrations are:

1) For small tensors, `ttm_multiply(a, b, eps=0)` produces an exact element-wise product that matches dense multiplication.
2) For moderate sizes, `ttm_multiply(a, b, eps)` agrees with a conventional baseline (build the Kronecker-bond product then compress) within a controllable truncation error.
3) A benchmark script reproduces the qualitative results of Fig. 3 in the paper: much lower peak memory than conventional multiplication, and runtime scaling that improves relative to conventional at higher bond dimensions and/or lower precision.

## Progress

- [ ] Add core dependencies (quimb, tests, lint/typecheck) via `uv`.
- [ ] Define a TT/MPS representation and utilities (dense conversion for small cases, norms, error metrics).
- [ ] Implement a conventional element-wise multiplication baseline (Kronecker-bond product + compression).
- [ ] Implement TTM (concatenate + SWAP-with-truncation + COPY-contract) and validate correctness.
- [ ] Implement benchmark data generation (Appendix B turbulence, or a smaller proxy) and benchmark scripts (memory/runtime scaling).
- [ ] Add tests, docs, and developer workflow commands (`ruff`, `ty`).

## Surprises & Discoveries

- The paper’s SWAP truncation rule is “discard a set of smallest singular values whose squared-sum is less than `eps` times the total squared-sum” (Eq. 10). In `quimb`, this corresponds to `cutoff_mode='rsum2'` with `cutoff=eps` in `quimb.tensor.tensor_split`.
- `quimb.tensor.MatrixProductState` has helpers to reverse site order (`flip`) and to swap sites with compression (`swap_sites_with_compress`, `swap_site_to`), which can be used to implement the paper’s repeated SWAP steps.

## Decision Log

- Decision: Represent TT states using `quimb.tensor.MatrixProductState` as the primary in-memory format, and implement TTM in terms of MPS site swaps and a custom “COPY-contract” merge of two adjacent sites into one.
  Rationale: This keeps the implementation close to the paper’s TT/MPS description while leveraging quimb’s well-tested SVD truncation and canonicalization machinery.
  Date/Author: 2026-01-22 / GPT-5.2

## Outcomes & Retrospective

(To be filled in during and after implementation.)

## Context and Orientation

The repository currently has minimal code (`main.py`) and configuration (`pyproject.toml`, `uv.lock`). The paper to implement is stored locally at `static/2410.19747v2.pdf`.

Key terms used in this ExecPlan:

- **Tensor Train (TT)** / **Matrix Product State (MPS)**: A representation of an order-`N` tensor as a chain of “cores”. In MPS form, each site `i` has a tensor `A[i]` with indices `(bond_left, bond_right, physical)` (with boundary bonds equal to 1). The “bond dimensions” control the internal ranks and dominate memory/runtime.
- **Element-wise multiplication**: For two tensors `ψ` and `ϕ` with the same shape, the product `Ω` is `Ω[η] = ψ[η] * ϕ[η]` for every multi-index `η`.
- **Local COPY tensor**: The 3-index tensor `δ_{σ, ω, η}` that is `1` when `σ = ω = η` and `0` otherwise. Contracting two physical indices with this tensor enforces equality and yields a single output physical index (this is how the paper implements element-wise multiplication locally).
- **SWAP operation (paper Fig. 1C)**: Contract two neighboring sites, swap the order of their physical indices, reshape into a matrix, then split with an SVD. Apply truncation (Eq. 10) to control bond growth. Absorb singular values to the right tensor to move the “gauge center” (orthogonality center) rightwards.
- **Truncation error `eps` (paper Eq. 10)**: Discard the smallest singular values until `(sum discarded s^2) / (sum all s^2) < eps`. This is “relative sum of squares” truncation.

Important facts from the paper that drive the implementation:

- Conventional element-wise multiplication promotes one TT to an MPO and then contracts + compresses, with dominant scaling ~`χ^4` runtime and ~`χ^3` memory (assuming comparable bond dimensions and a compression step).
- TTM avoids MPO formation. It concatenates the two TTs into a length `2N` TT, then repeatedly SWAPs a site from the second TT leftwards until it sits next to the corresponding site from the first TT, then COPY-contracts that adjacent pair. The per-SWAP and per-contract costs are cubic in bond dimension, and the memory needed for the local steps is quadratic in bond dimension (but intermediate bond dimensions may temporarily grow depending on correlations; Appendix A).

## Plan of Work

### 1) Project setup and dependencies

Use `uv` for all dependency changes. Add:

- Runtime: `quimb` (required by repository guidelines and used for MPS/tensor decompositions), plus whatever `quimb` pulls in (typically `numpy`, `scipy`, and others).
- Dev: `ruff` (format+lint), `ty` (type checking), and `pytest` (tests). Add `matplotlib` only if plots are part of the acceptance criteria; otherwise write benchmarks to CSV/JSON for later plotting.

Also decide on a package layout. A minimal layout is a Python package `tensor_train/` with:

    tensor_train/__init__.py
    tensor_train/ttm.py
    tensor_train/conventional.py
    tensor_train/metrics.py
    tensor_train/quantics.py
    tensor_train/turbulence.py
    tensor_train/benchmarks/ttm_bench.py

### 2) Define the TT representation and utilities

Implement all public operations in terms of `quimb.tensor.MatrixProductState` (MPS). Provide lightweight wrappers/utilities rather than a new TT class unless necessary. At minimum, implement:

- `assert_compatible(a, b)`: same number of sites, same physical dimensions per site.
- `to_dense(mps)`: only for small `N` in tests (e.g., `N <= 20`), returning a 1D vector or shaped tensor.
- `inner(mps1, mps2)` and `norm(mps)`: use quimb’s existing contraction helpers.
- `relative_overlap_error(omega, rho)`: implement the paper’s metric (Eq. 12): `Γ = 1 - ( (ω·ρ)^2 / (||ω||^2 ||ρ||^2) )`.
- `mps_memory_bytes(mps)`: compute memory as the sum of `array.nbytes` for all site arrays, matching the paper’s “exact memory requirements” spirit.

### 3) Implement the conventional baseline multiplication

Implement a baseline that mirrors the standard TT approach:

- Build an “uncompressed product TT” whose site tensors have Kronecker-product bond spaces:
  - If `A[i]` has bonds `(lA, rA)` and `B[i]` has `(lB, rB)`, the combined tensor has bonds `(lA*lB, rA*rB)`.
  - For each physical index `s`, the combined slice is `kron(A[i][:,:,s], B[i][:,:,s])` (with the obvious reshaping for boundary tensors).
- Then compress the result with `quimb` using a global compression pass (e.g., `compress_all`) or a left-to-right sweep, using the same truncation convention as TTM (`cutoff_mode='rsum2'`, `cutoff=eps`) and an optional `max_bond`.

The baseline must be correct (exact for small sizes without truncation) and serve as a numerical reference for TTM when truncation is enabled.

### 4) Implement TTM (paper Section II.B)

Expose a function with a stable, testable interface:

    def ttm_multiply(
        phi: qtn.MatrixProductState,
        psi: qtn.MatrixProductState,
        *,
        eps: float = 1e-14,
        max_bond: int | None = None,
    ) -> qtn.MatrixProductState:
        \"\"\"Return an MPS approximating element-wise product phi ⊙ psi.\"\"\"

Algorithm (mirrors Eq. 8–10 and the text):

1) Let both inputs have length `N`. Reverse the site order of `psi` using `psi.flip()` (this matches the paper’s choice to reduce permutations; it ensures the first pair to contract is the rightmost pair).
2) Concatenate the two MPS chains into a length `2N` chain (this is possible because the boundary bonds are dimension 1).
3) For `i` from `N-1` down to `0`:
   - The “next” `psi` site to bring left is always located at site index `N` in the current chain (empirically true for this construction and is easy to assert in tests on small `N`).
   - Move that site from position `N` to position `i+1` by repeated SWAP operations, truncating each SWAP according to Eq. 10:
     - In `quimb`, use `swap_site_to_` or repeated `swap_sites_with_compress_`.
     - Pass `cutoff=eps` and `cutoff_mode='rsum2'` (Eq. 10), and `max_bond=max_bond`.
     - Ensure singular values are absorbed to the right tensor (`absorb='right'`) so the gauge center is kept at the rightmost site of each SWAP pair (paper Fig. 1C).
   - Once the moved site is adjacent, perform the paper’s `Contract` step (Eq. 9) with the local COPY tensor. Concretely, if the adjacent site tensors (after standardizing boundary shapes) are:
     - `A` with shape `(rL, rM, d)` and physical index `σ`
     - `B` with shape `(rM, rR, d)` and physical index `ω`
     then the contracted tensor `C` has shape `(rL, rR, d)` and is:
     - `C[:, :, s] = A[:, :, s] @ B[:, :, s]` for each `s in {0..d-1}` (equivalent to contracting over `rM` and enforcing `σ=ω=s` via the COPY tensor).
   - Replace the two adjacent tensors with this single tensor, reducing the chain length by 1. Rebuild the `MatrixProductState` from the updated list of arrays.
   - After each merge, re-canonicalize locally around the merge point (or set quimb’s `info['cur_orthog'] = 'calc'` for the next SWAP) so that subsequent truncations remain well-behaved. The paper notes that gauge movement can be done with QR decompositions, which are faster than SVDs.
4) After the loop, the chain has length `N` and is the element-wise product TT `Ω`.

Record and optionally return diagnostic data (for benchmarks): number of SWAPs performed, peak bond dimension observed, peak memory observed, and accumulated truncation error estimates (if available).

### 5) Benchmarks and data generation (paper Section III, Appendix A/B)

Implement at least one benchmark path:

- **Fast, always-on benchmark (proxy)**: generate random MPS instances with controlled bond dimensions and measure runtime + peak memory of conventional vs TTM across `χ`. This won’t reproduce CFD-specific structure but validates scaling behavior and catches algorithmic regressions.
- **Paper-like benchmark (preferred)**: implement the Appendix B “Artificial Turbulence generator” and the quantics encoding described in Section III:
  - Generate a 2D velocity field `u(x,y)` on a `2^L x 2^L` grid (paper uses `L=14`, `N=2L=28`) by defining a magnitude in momentum space `ũ(k) = c k^{-2} σ(k)` with a sigmoid cutoff `σ(k) = 1/(1+exp(β(k-k')))`, add random phases with the conjugate-pair constraint, then perform a discrete Fourier transform to real space.
  - Encode the 2D grid into a TT using the quantics mapping (Eq. 11) that places the largest length scales adjacent (reverse the bit order for `y` relative to `x`).
  - Square the TT (`u ⊙ u`) with both algorithms and measure:
    - Error `Γ` vs a reference (paper Eq. 12), where the reference is computed by dense squaring then TT-encoding with matching bond dimension for smallish `L` (use smaller `L` in CI/tests; keep `L=14` for an optional “full” benchmark).
    - Peak memory (sum of tensor `nbytes` during the algorithm).
    - Runtime scaling and crossover points as a function of `eps`.
    - Peak intermediate bond dimension (`χ_peak`) during TTM (paper Fig. 3C/3D) and its dependence on `eps`.
  - Also implement the Appendix A toy model (swap-induced bond growth) as a targeted unit test / diagnostic for the “intermediate bond dimension can increase” phenomenon.

### 6) Tests, docs, and developer workflow

Add `pytest` tests that cover:

- Exactness for small `N` without truncation: compare `ttm_multiply` vs dense element-wise multiplication.
- Agreement between TTM and conventional for small/moderate `N` with truncation: `Γ` below a chosen tolerance consistent with `eps`.
- Input validation: mismatched lengths, mismatched physical dimensions, non-boundary bond dimensions, etc.
- A small-scale “quantics encoding + multiply” integration test (use small `L`, e.g. `L=6`).

Update `README.md` with:

- What TTM is, what is implemented, and how to run a quick demo and a benchmark.
- Commands for formatting, linting, type-checking, and tests.

## Concrete Steps

Run all commands from the repository root (`/Users/robertsiipola/tensor-train`).

1) Install dependencies:

    uv add quimb
    uv add --dev ruff ty pytest

2) Create the package structure and implement the modules listed in “Plan of Work”.

3) Run code quality:

    uv run ruff format .
    uv run ruff check .
    uv run ty check .

4) Run tests:

    uv run pytest -q

5) Run a benchmark (example):

    uv run python -m tensor_train.benchmarks.ttm_bench --help

Expected outputs (high level):

- Tests should pass with at least: small exactness tests and basic benchmark smoke tests.
- Benchmark script should print a small table or write a CSV/JSON with columns like `chi`, `eps`, `method`, `time_s`, `peak_bytes`, `chi_peak`.

## Validation and Acceptance

The implementation is accepted when all of the following are true:

- `ttm_multiply` returns an MPS of the same length as the inputs and the same physical dimension per site.
- For small `N` (e.g., `N <= 12`) and `eps=0` (or an effectively exact setting), `to_dense(ttm_multiply(a,b))` matches `to_dense(a) * to_dense(b)` elementwise (within numerical floating point tolerance).
- For moderate `N` with truncation, TTM’s output matches the conventional baseline within a tolerance consistent with the requested `eps` (use the paper’s `Γ` metric as one acceptance measure).
- A benchmark script can be run end-to-end and reports lower peak memory for TTM than the conventional method for sufficiently large bond dimensions, consistent with the paper’s qualitative claims.

## Idempotence and Recovery

All `uv` commands are repeatable. If dependency resolution fails, delete `.venv` and re-run `uv sync`. If a benchmark is too slow for local hardware, reduce `L` (grid size) or the bond dimension range, and keep the full-size benchmark as an optional command.

## Artifacts and Notes

(During implementation, record short command transcripts and any performance plots/tables here, keeping this section concise.)

## Interfaces and Dependencies

Required third-party library:

- `quimb`: provides MPS (`MatrixProductState`) and tensor decompositions (`tensor_split`) with truncation modes. Use `cutoff_mode='rsum2'` to implement the paper’s Eq. 10 truncation criterion.

Primary public API to implement in `tensor_train/ttm.py`:

    ttm_multiply(phi, psi, *, eps=1e-14, max_bond=None) -> MatrixProductState

Baseline API to implement in `tensor_train/conventional.py`:

    conventional_multiply(phi, psi, *, eps=1e-14, max_bond=None) -> MatrixProductState

