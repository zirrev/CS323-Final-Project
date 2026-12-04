"""Test matrices and right-hand sides. Everything is returned as float64."""
import numpy as np


def derive_seed(base_seed, n, trial):
    """One rule for per-matrix seeds, so every run is reproducible."""
    return int(np.random.SeedSequence([base_seed, n, trial]).generate_state(1)[0])


def make_random(n, seed, kind="gaussian"):
    """Random n x n matrix. kind = 'gaussian' (N(0,1)) or 'uniform' (U[-1,1])."""
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        return rng.standard_normal((n, n))
    if kind == "uniform":
        return rng.uniform(-1.0, 1.0, size=(n, n))
    raise ValueError(f"unknown kind: {kind}")


def make_wilkinson(n):
    """Worst case for partial pivoting: growth factor 2**(n-1).

    1 on the diagonal, -1 below it, 1 in the last column.
    """
    A = np.tril(-np.ones((n, n)), k=-1)
    np.fill_diagonal(A, 1.0)
    A[:, -1] = 1.0
    return A


def make_tiny_pivot(n, seed, eps=1e-10):
    """Random matrix with a tiny (1,1) entry: breaks no-pivoting."""
    A = make_random(n, seed)
    A[0, 0] = eps
    return A


def make_rhs(n, seed):
    """Random right-hand side b ~ N(0,1), float64."""
    rng = np.random.default_rng(seed + 1)  # +1 so b is independent of A
    return rng.standard_normal(n)