"""Run every solver on one system and record the metrics."""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.linalg

from src import solvers
from src.reference import reference_solve
from src.metrics import residual, forward_error, cond_inf
from experiments.config import DTYPES

RAW = Path(__file__).resolve().parents[1] / "results" / "raw"


def _scipy(A, b, dtype):
    x = scipy.linalg.solve(A.astype(dtype), b.astype(dtype))
    return x, np.nan  # scipy does not report a growth factor


# Partial and complete pivoting are picked up once they exist in solvers.py.
SOLVERS = {label: getattr(solvers, name)
           for label, name in [("none", "no_pivot"), ("partial", "partial_pivot"),
                               ("complete", "complete_pivot")]
           if hasattr(solvers, name)}
SOLVERS["scipy"] = _scipy


def run_system(matrix, A, b, n, trial):
    rows = []
    for dtype in DTYPES:
        # the reference solves the same (possibly rounded) data the solver sees
        Ar = A.astype(dtype).astype(np.float64)
        br = b.astype(dtype).astype(np.float64)
        x_true = reference_solve(Ar, br)
        cond = cond_inf(Ar)
        for name, solve in SOLVERS.items():
            row = dict(matrix=matrix, n=n, trial=trial, solver=name,
                       dtype=dtype.__name__, cond=cond, growth=np.nan,
                       resid=np.nan, fwd=np.nan, status="ok")
            try:
                x, row["growth"] = solve(A, b, dtype)
                if np.all(np.isfinite(x)):
                    row["resid"] = residual(Ar, x, br)
                    row["fwd"] = forward_error(x, x_true)
                else:
                    row["status"] = "nonfinite"
            except (solvers.NoPivotError, np.linalg.LinAlgError) as e:
                row["status"] = type(e).__name__
            rows.append(row)
    return rows


def save(rows, filename):
    RAW.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RAW / filename, index=False)
    print(f"saved {len(rows)} rows to {RAW / filename}")