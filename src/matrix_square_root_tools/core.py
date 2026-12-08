"""Denman-Beavers iteration for the principal matrix square root.

The iteration is chosen because it needs only matrix multiplication and
solving a linear system, both of which are easy to implement with the
standard library for small dense matrices.  It converges quadratically
when the matrix has no eigenvalues on the closed negative real axis.

We deliberately do not implement a general eigenvalue decomposition:
the standard library has no complex arithmetic and writing one would
balloon the code far beyond the scope of a focused library.
"""

from __future__ import annotations

import math
from typing import List, Sequence


class MatrixError(ValueError):
    """Raised when the input matrix is malformed or the iteration fails."""


Matrix = List[List[float]]


def _shape(m: Sequence[Sequence[float]]) -> int:
    n = len(m)
    for row in m:
        if len(row) != n:
            raise MatrixError("matrix must be square")
    return n


def _identity(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _matmul(a: Matrix, b: Matrix) -> Matrix:
    n = len(a)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for k in range(n):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(n):
                oi[j] += aik * bk[j]
    return out


def _matadd(a: Matrix, b: Matrix) -> Matrix:
    n = len(a)
    return [[a[i][j] + b[i][j] for j in range(n)] for i in range(n)]


def _scale(a: Matrix, s: float) -> Matrix:
    n = len(a)
    return [[a[i][j] * s for j in range(n)] for i in range(n)]


def _solve(a: Matrix, b: Matrix) -> Matrix:
    """Solve A X = B with partial pivoting.

    Gaussian elimination is sufficient here because the matrices are small;
    a more sophisticated factorisation would not change the asymptotic
    behaviour of the surrounding iteration for the sizes this library is
    intended for.
    """
    n = len(a)
    aug = [a[i][:] + b[i][:] for i in range(n)]
    for col in range(n):
        pivot = col
        pivot_val = abs(aug[col][col])
        for r in range(col + 1, n):
            v = abs(aug[r][col])
            if v > pivot_val:
                pivot = r
                pivot_val = v
        if pivot_val == 0.0:
            raise MatrixError("singular matrix in Denman-Beavers iteration")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv = aug[col][col]
        for r in range(col + 1, n):
            factor = aug[r][col] / piv
            if factor == 0.0:
                continue
            row_r = aug[r]
            row_c = aug[col]
            for c in range(col, 2 * n):
                row_r[c] -= factor * row_c[c]
    x = [[0.0] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        row = aug[i]
        for j in range(n):
            s = row[n + j]
            for k in range(i + 1, n):
                s -= row[k] * x[k][j]
            x[i][j] = s / row[i]
    return x


def _norm_inf(a: Matrix) -> float:
    n = len(a)
    best = 0.0
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += abs(a[i][j])
        if s > best:
            best = s
    return best


def is_positive_stable(m: Sequence[Sequence[float]]) -> bool:
    """Return True when every eigenvalue is expected to lie in the open
    right half-plane.

    We cannot compute eigenvalues with the standard library, so we use a
    sufficient condition: a symmetric positive-definite matrix, detected
    via a Cholesky attempt, is positive stable.  For non-symmetric matrices
    the caller should know that the iteration may still converge; this
    function is a conservative helper, not a decision procedure.
    """
    n = _shape(m)
    if n == 0:
        return True
    for i in range(n):
        for j in range(i + 1, n):
            if m[i][j] != m[j][i]:
                return False
    # Cholesky attempt on a copy.
    a = [[float(m[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j]
            for k in range(j):
                s -= a[i][k] * a[j][k]
            if i == j:
                if s <= 0.0:
                    return False
                a[i][j] = math.sqrt(s)
            else:
                a[i][j] = s / a[j][j]
    return True


def principal_sqrt(
    m: Sequence[Sequence[float]],
    *,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> Matrix:
    """Compute the principal square root of *m* using Denman-Beavers.

    The iteration is

        Y_{k+1} = (Y_k + Z_k^{-1}) / 2
        Z_{k+1} = (Z_k + Y_k^{-1}) / 2

    starting from Y_0 = m and Z_0 = I.  It converges quadratically to the
    principal square root when the eigenvalues of *m* lie in the open right
    half-plane.  We stop when the infinity norm of Y_{k+1} - Y_k drops below
    *tol*, or raise MatrixError after *max_iter* iterations.

    The function returns a fresh list of lists; the input is never mutated.
    """
    if tol <= 0.0:
        raise MatrixError("tol must be positive")
    if max_iter <= 0:
        raise MatrixError("max_iter must be positive")
    n = _shape(m)
    if n == 0:
        return []
    y = [[float(m[i][j]) for j in range(n)] for i in range(n)]
    z = _identity(n)
    prev = y
    for _ in range(max_iter):
        y_inv = _solve(y, _identity(n))
        z_inv = _solve(z, _identity(n))
        y_next = _scale(_matadd(y, z_inv), 0.5)
        z_next = _scale(_matadd(z, y_inv), 0.5)
        diff = _matadd(y_next, _scale(prev, -1.0))
        if _norm_inf(diff) < tol:
            return y_next
        y, z = y_next, z_next
        prev = y
    raise MatrixError(
        "Denman-Beavers iteration did not converge in %d iterations" % max_iter
    )
