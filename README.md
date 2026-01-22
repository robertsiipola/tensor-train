## tensor-train

Python implementation of **Tensor Train Multiplication (TTM)** (Michailidis,
Fenton, Kiffner; arXiv:2410.19747v2) from `static/2410.19747v2.pdf`, built on
top of `quimb`.

This repo focuses on **element-wise multiplication** of two tensors represented
in **TT/MPS form** (vectors stored as `quimb.tensor.MatrixProductState`).

### What’s implemented

- `tensor_train.ttm.ttm_multiply`: the paper’s TTM algorithm (Section II.B):
  - concatenation with reversed-`ψ` cores (paper Eq. 8),
  - repeated SWAPs with SVD truncation using the paper’s relative-sum-of-squares
    rule (Eq. 10) via `quimb`’s `cutoff_mode="rsum2"`,
  - local COPY-tensor merge (Eq. 9) implemented as per-physical-index matrix
    multiplication.
- `tensor_train.conventional.conventional_multiply`: a baseline that constructs
  the exact Kronecker-bond product cores and then optionally compresses via
  `quimb`.
- `tensor_train.metrics.relative_overlap_error`: overlap-based error metric
  (paper Eq. 12).
- Unit tests validating exactness (`eps=0`), agreement with the baseline under
  tight truncation, and expected SWAP counts.
- A small benchmark CLI that compares TTM vs conventional on random MPS inputs.

### What’s not implemented (yet)

- The paper’s *quantics encoding* and the Appendix B *artificial turbulence*
  generator used for CFD-style benchmarks (the current benchmark uses random
  MPS states).
- A paper-faithful peak-memory model (current `peak_bytes` is based on the sum
  of stored site arrays after each step, not on all intermediates inside each
  SWAP/SVD).

### Quickstart

From the repo root:

    uv sync

Run tests:

    uv run pytest -q

Run a small benchmark (TTM vs conventional):

    uv run python -m tensor_train.benchmarks.ttm_bench --n 16 --chi-phi 32 --chi-psi 32 --eps 1e-12

### API

- `tensor_train.ttm.ttm_multiply(phi, psi, eps=..., max_bond=...)`
- `tensor_train.conventional.conventional_multiply(phi, psi, eps=..., max_bond=...)`

Both inputs are `quimb.tensor.MatrixProductState` objects representing vectors
in TT/MPS form. Use `return_stats=True` to also get `MultiplyStats` with coarse
diagnostics (`swaps`, `peak_bytes`, `peak_bond`).

Minimal example:

    import quimb.tensor as qtn
    from tensor_train.ttm import ttm_multiply

    phi = qtn.MPS_rand_state(12, bond_dim=16, phys_dim=2, seed=1)
    psi = qtn.MPS_rand_state(12, bond_dim=16, phys_dim=2, seed=2)
    omega, stats = ttm_multiply(phi, psi, eps=1e-12, max_bond=128, return_stats=True)

### Developer workflow

Format + lint:

    uv run ruff format .
    uv run ruff check .

Type check:

    uv run ty check .
