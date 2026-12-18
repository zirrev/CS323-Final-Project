"""Extra experiments. Run: python -m experiments.run_extras [hilbert|tiny]
 hilbert ill-conditioned but low-growth matrices (error follows kappa, not growth)
 tiny    sweep of the (1,1) entry from 1e-2 down to 1e-14
"""
import sys
import scipy.linalg
from src.matrices import make_tiny_pivot, make_rhs, derive_seed
from experiments import config as c
from experiments.common import run_system, save

which = sys.argv[1:] or ["hilbert", "tiny"]

if "hilbert" in which:
    rows = []
    for n in c.HILBERT_SIZES:
        print(f"hilbert n={n}", flush=True)
        rows += run_system("hilbert", scipy.linalg.hilbert(n), make_rhs(n, c.BASE_SEED), n, 0)
    save(rows, "hilbert.csv")

if "tiny" in which:
    rows = []
    for eps in c.TINY_EPS:
        print(f"tiny eps={eps:.0e}", flush=True)
        for t in range(c.TINY_SWEEP_TRIALS):
            s = derive_seed(c.BASE_SEED, c.TINY_SWEEP_N, 9000 + t)
            new = run_system("tiny-sweep", make_tiny_pivot(c.TINY_SWEEP_N, s, eps),
                             make_rhs(c.TINY_SWEEP_N, s), c.TINY_SWEEP_N, t)
            for r in new:
                r["eps"] = eps
            rows += new
    save(rows, "tiny_sweep.csv")