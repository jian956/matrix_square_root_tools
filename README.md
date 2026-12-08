# matrix_square_root_tools

Computes the principal matrix square root of a small dense real matrix using
the Denman-Beavers iteration.

## Usage

```python
from matrix_square_root_tools import principal_sqrt

m = [[5.0, 4.0], [4.0, 5.0]]
root = principal_sqrt(m)
# root @ root is approximately m
```

The module exports three names:

- `principal_sqrt(m, *, tol=1e-12, max_iter=100)` — returns a new list of lists.
- `is_positive_stable(m)` — a conservative helper that returns `True` when a
  symmetric positive-definite matrix is detected.
- `MatrixError` — raised for malformed input, singular pivots, and
  non-convergence.

## Why this library exists

The standard library has no linear algebra, and adding NumPy is not always
possible. For small matrices the Denman-Beavers iteration is easy to write
with pure Python: it needs only matrix multiplication and a linear solve.
The trade-off is that it converges to the *principal* square root only when
the eigenvalues of the input lie in the open right half-plane. Matrices with
eigenvalues on the closed negative real axis, such as `-I`, have no real
square root and the iteration correctly fails with `MatrixError`.

## The awkward edge

`is_positive_stable` is not an eigenvalue test. It returns `True` only for
symmetric positive-definite matrices, detected via a Cholesky attempt. A
non-symmetric matrix with eigenvalues in the right half-plane will return
`False` from this helper even though `principal_sqrt` may still converge on
it. Treat the helper as a sufficient condition, not a necessary one.
