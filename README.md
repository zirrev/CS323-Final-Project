# Pivoting and the growth factor in Gaussian elimination

CS 323 Numerical Analysis, final project (Fall 2026).

**Question.** How does the pivoting strategy (none, partial, complete) affect the
growth factor of Gaussian elimination and the accuracy of the computed solution,
in float32 and float64, on random matrices versus the Wilkinson worst case?
Two extra experiments (a sweep of a tiny first pivot, and Hilbert matrices) test why
pivoting matters and how conditioning enters.

## Definitions

- Growth factor: largest absolute entry seen at any step of elimination, divided by the largest absolute entry of `A`.
- Residual: `||b - A x|| / (||A|| ||x||)`
- Forward error: `||x - x_true|| / ||x_true||`
- All norms are infinity norms. The condition number `kappa(A)` is also recorded (computed in float64).
- `x_true` comes from an mpmath solve (at least 50 digits). For float32 runs the reference solves the
  float32-rounded `A` and `b`, so the forward error measures the algorithm, not the rounding of the input.
- Residuals and errors are computed in high precision, since float64 can't measure errors near 1e-16 honestly.

## Setup

Python 3 (tested on 3.13). From the project root:

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## How to reproduce

All the CSVs and figures are already included in `results/` and `figures/`, so you do not
have to rerun anything to see the results. To regenerate them, run from the project root, in this order:

```
python -m pytest tests                    # 33 tests; use "tests" if your folder path contains [ ]
python -m experiments.run_wilkinson       # a few seconds    -> results/raw/wilkinson.csv
python -m experiments.run_random          # about 20 minutes -> results/raw/random.csv
python -m experiments.run_extras          # about 1.5 minutes -> results/raw/hilbert.csv, tiny_sweep.csv
python -m analysis.make_plots             # -> figures/ (4 plots) and results/summary/
python -m analysis.make_extra_plots       # -> figures/hilbert.png, figures/tiny_sweep.png
```

`run_extras` also accepts `hilbert` or `tiny` to run just one of the two experiments.
All random matrices use seeds derived from `BASE_SEED` in `experiments/config.py`, so reruns give the same data.

## Layout

| Path | Contents |
|---|---|
| `src/solvers.py` | `no_pivot`, `partial_pivot`, `complete_pivot`: each `(A, b, dtype) -> (x, growth_factor)` |
| `src/matrices.py` | random, Wilkinson and tiny-pivot matrices, right-hand sides, seed rule |
| `src/reference.py` | high-precision reference solution (mpmath, plus an exact `Fraction` cross-check) |
| `src/metrics.py` | residual, forward error, condition number |
| `tests/` | unit tests for the solvers (vs SciPy, Wilkinson growth), matrices, reference and metrics |
| `experiments/` | `config.py` (sizes, trials, seed), `common.py` (runs all solvers incl. `scipy.linalg.solve`), `run_wilkinson.py`, `run_random.py`, `run_extras.py`; `prelim.py` is the presentation experiment |
| `analysis/` | `make_plots.py` (main figures and summary tables), `make_extra_plots.py` (Hilbert and tiny-entry sweep) |
| `results/raw/` | CSVs written by the run scripts (`prelim.csv` is from the presentation) |
| `results/summary/` | `summary.csv` (medians) and `failures.csv` (failed runs) |
| `figures/` | growth vs n, error vs growth, float32 vs float64, error vs condition number, Hilbert, tiny-entry sweep |

## Experiment settings

- Random Gaussian matrices: n = 10, 25, 50, 100 with 100 trials each, and n = 200 with 20 trials. Larger sizes
  were skipped because the high-precision reference is too slow.
- Wilkinson matrix: n = 5 to 60 in steps of 5.
- Tiny-pivot matrix (random, with `A[0,0] = 1e-10`): n = 50, 20 trials.
- Tiny-entry sweep: the same matrix with `A[0,0]` from 1e-2 down to 1e-14, n = 50, 10 trials per value.
- Hilbert matrices: n = 4 to 14. Condition numbers above about 1e16 are not reliable in float64.
- Every experiment runs in float32 and float64 and includes `scipy.linalg.solve` as a baseline.
- Failures (zero pivot, NaN, inf) are recorded in the `status` column, not dropped.