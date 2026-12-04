"""Preliminary results for the presentation.
NOTE: partial_pivot_standin is a quick stand-in until Teammate A's partial pivoting is ready.
"""
import numpy as np, pandas as pd
from src.solvers import no_pivot, NoPivotError
from src.matrices import make_random, make_wilkinson, make_tiny_pivot, make_rhs, derive_seed
from src.reference import reference_solve
from src.metrics import residual, forward_error

BASE_SEED = 2026


def partial_pivot_standin(A, b, dtype=np.float64):
    A = np.array(A, dtype=dtype); b = np.array(b, dtype=dtype); n = len(b)
    a0 = np.abs(A).max(); g = a0
    for p in range(n - 1):
        k = p + np.argmax(np.abs(A[p:, p]))
        if k != p:
            A[[p, k]] = A[[k, p]]; b[[p, k]] = b[[k, p]]
        s = A[p + 1:, p] / A[p, p]
        A[p + 1:, p + 1:] -= np.outer(s, A[p, p + 1:]); b[p + 1:] -= s * b[p]
        A[p + 1:, p] = 0
        g = max(g, np.abs(A[p + 1:, p + 1:]).max())
    x = np.zeros(n, dtype=dtype)
    for r in range(n - 1, -1, -1):
        x[r] = (b[r] - A[r, r + 1:] @ x[r + 1:]) / A[r, r]
    return x, float(g / a0)


SOLVERS = {"none": no_pivot, "partial*": partial_pivot_standin}
rows = []


def run(label, A, b, n, trial):
    for dt in (np.float64, np.float32):
        Ar = A.astype(dt).astype(np.float64); br = b.astype(dt).astype(np.float64)
        xt = reference_solve(Ar, br)
        for name, f in SOLVERS.items():
            try:
                x, g = f(A, b, dt)
                ok = np.all(np.isfinite(x))
            except NoPivotError:
                ok = False
            if ok:
                rows.append(dict(matrix=label, n=n, trial=trial, solver=name, dtype=dt.__name__,
                                 growth=g, resid=residual(Ar, x, br), fwd=forward_error(x, xt)))
            else:
                rows.append(dict(matrix=label, n=n, trial=trial, solver=name, dtype=dt.__name__,
                                 growth=np.nan, resid=np.nan, fwd=np.nan))

for n in (10, 25, 50):
    for t in range(20):
        s = derive_seed(BASE_SEED, n, t)
        run("random", make_random(n, s), make_rhs(n, s), n, t)
for n in (10, 20, 30, 40):
    run("wilkinson", make_wilkinson(n), make_rhs(n, 0), n, 0)
for t in range(10):
    s = derive_seed(BASE_SEED, 50, 1000 + t)
    run("tiny-pivot", make_tiny_pivot(50, s), make_rhs(50, s), 50, t)

df = pd.DataFrame(rows)
df.to_csv("results/raw/prelim.csv", index=False)
pd.set_option("display.width", 200)
print(df.groupby(["matrix", "n", "solver", "dtype"])[["growth", "resid", "fwd"]].median().to_string())
print("\nfailures:\n", df[df.growth.isna()].groupby(["matrix", "solver", "dtype"]).size())