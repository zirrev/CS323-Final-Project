"""Error metrics. All norms are the infinity norm, everywhere.

Residual and forward error are computed in high precision, because a
float64 residual can't measure errors near 1e-16 honestly.
"""
from fractions import Fraction
import numpy as np
import mpmath as mp

DPS = 50


def _to_mp(v):
    if isinstance(v, mp.mpf):
        return v
    if isinstance(v, Fraction):  # exact rational -> mpf without going through float
        return mp.mpf(v.numerator) / v.denominator
    return mp.mpf(float(v))


def _mp_vec(x):
    return [_to_mp(v) for v in x]


def _vec_inf(v):
    return max(abs(t) for t in v)


def matrix_inf_norm(A):
    """Max absolute row sum."""
    return float(np.max(np.sum(np.abs(A), axis=1)))


def cond_inf(A):
    """Condition number in the infinity norm (computed in float64)."""
    return float(np.linalg.cond(A, np.inf))


def residual(A, x, b):
    """Normwise relative residual ||b - A x|| / (||A|| ||x||), infinity norm."""
    n = A.shape[0]
    with mp.workdps(DPS):
        xv = _mp_vec(x)
        r = []
        for i in range(n):
            s = mp.mpf(float(b[i]))
            for j in range(n):
                s -= mp.mpf(float(A[i, j])) * xv[j]
            r.append(s)
        denom = matrix_inf_norm(A) * _vec_inf(xv)
        if denom == 0:
            return float("nan")
        return float(_vec_inf(r) / denom)


def forward_error(x, x_true):
    """Relative forward error ||x - x_true|| / ||x_true||, infinity norm."""
    with mp.workdps(DPS):
        xv = _mp_vec(x)
        tv = _mp_vec(x_true)
        diff = [a - c for a, c in zip(xv, tv)]
        denom = _vec_inf(tv)
        if denom == 0:
            return float("nan")
        return float(_vec_inf(diff) / denom)