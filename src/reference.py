"""High-precision reference solutions.

The reference solves the system EXACTLY AS GIVEN. Converting a float to
an mpmath number is exact, so if you pass float32-rounded data
(A.astype(np.float32).astype(np.float64)), it solves that rounded problem.
"""
from fractions import Fraction
import numpy as np
import mpmath as mp


def _dps_for(n, dps):
    # Extra digits for larger n, since the reference itself loses digits to growth.
    return max(dps, n)


def reference_solve(A, b, dps=50):
    """Solve Ax = b in mpmath at max(dps, n) digits. Returns an object array of mpf."""
    n = A.shape[0]
    with mp.workdps(_dps_for(n, dps)):
        M = mp.matrix(A.tolist())
        v = mp.matrix(b.tolist())
        x = mp.lu_solve(M, v)
        return np.array([x[i] for i in range(n)], dtype=object)


def reference_solve_exact(A, b):
    """Exact rational solution (Fractions). Slow; use for n <= ~60 as a cross-check."""
    n = A.shape[0]
    M = [[Fraction(float(A[i, j])) for j in range(n)] + [Fraction(float(b[i]))]
         for i in range(n)]
    for k in range(n):
        p = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[p] = M[p], M[k]
        for i in range(k + 1, n):
            f = M[i][k] / M[k][k]
            if f != 0:
                M[i] = [a - f * c for a, c in zip(M[i], M[k])]
    x = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        s = sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (M[i][n] - s) / M[i][i]
    return np.array(x, dtype=object)


def to_float64(x):
    """Convert a reference solution to a float64 array."""
    return np.array([float(v) for v in x], dtype=np.float64)