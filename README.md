## tensor-train

Python implementation of the Tensor Train Multiplication (TTM) algorithm from `static/2410.19747v2.pdf`, built on top of `quimb`.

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

Both inputs are `quimb.tensor.MatrixProductState` objects representing vectors in TT/MPS form.
