"""Read results/raw/*.csv, write figures/ and results/summary/.
Run from the project root:  python -m analysis.make_plots
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW, SUMMARY, FIG = ROOT / "results/raw", ROOT / "results/summary", ROOT / "figures"
SUMMARY.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {"none": "tab:red", "partial": "tab:blue", "complete": "tab:green", "scipy": "tab:gray"}
STYLES = {"none": "-", "partial": "--", "complete": "-", "scipy": ":"}

frames = [pd.read_csv(p) for p in sorted(RAW.glob("*.csv")) if p.stem != "prelim"]
df = pd.concat(frames, ignore_index=True)
df["failed"] = df.status != "ok"
random_df = df[df.matrix == "random"]
wilk = df[df.matrix == "wilkinson"]
solvers = [s for s in COLORS if s in set(df.solver)]


def line_by_solver(ax, data, col, solver_list):
    for s in solver_list:
        d = data[(data.solver == s) & (data[col] > 0)]
        if d.empty:
            continue
        g = d.groupby("n")[col].median()
        ax.plot(g.index, g.values, STYLES[s], color=COLORS[s], marker="o", ms=3, label=s)


# ---- summary tables ----
df.groupby(["matrix", "n", "solver", "dtype"]).agg(
    trials=("trial", "count"), failures=("failed", "sum"),
    growth_median=("growth", "median"), resid_median=("resid", "median"),
    fwd_median=("fwd", "median"), fwd_max=("fwd", "max"), cond_median=("cond", "median"),
).reset_index().to_csv(SUMMARY / "summary.csv", index=False)
fails = df[df.failed].groupby(["matrix", "solver", "dtype", "status"]).size().rename("count")
fails.reset_index().to_csv(SUMMARY / "failures.csv", index=False)

# ---- Figure 1: growth factor vs n (float64; growth is nearly identical in float32) ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
line_by_solver(ax, random_df[random_df.dtype == "float64"], "growth", [s for s in solvers if s != "scipy"])
if not random_df.empty:
    ns = np.array(sorted(random_df.n.unique()), dtype=float)
    ax.plot(ns, ns ** (2 / 3), "k:", lw=1, label=r"$n^{2/3}$")
ax.set(xscale="log", yscale="log", xlabel="n", ylabel="growth factor (median)", title="Random matrices")
ax.legend()
ax = axes[1]
line_by_solver(ax, wilk[wilk.dtype == "float64"], "growth", [s for s in solvers if s != "scipy"])
if not wilk.empty:
    ns = np.array(sorted(wilk.n.unique()), dtype=float)
    ax.plot(ns, 2.0 ** (ns - 1), "k:", lw=1, label=r"$2^{n-1}$")
ax.set(yscale="log", xlabel="n", title="Wilkinson worst case")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "growth_vs_n.png", dpi=200)

# ---- Figure 2: error vs growth factor (scatter, log-log) ----
sc = df[(df.solver != "scipy") & (df.growth > 0) & (df.fwd > 0) & (df.resid > 0)]
fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
for i, dt in enumerate(["float64", "float32"]):
    for j, (col, name) in enumerate([("resid", "relative residual"), ("fwd", "forward error")]):
        ax = axes[i, j]
        for s in [s for s in solvers if s != "scipy"]:
            d = sc[(sc.dtype == dt) & (sc.solver == s)]
            ax.scatter(d.growth, d[col], s=8, alpha=0.5, color=COLORS[s], label=s)
        ax.set(xscale="log", yscale="log", title=f"{dt}: {name}")
        ax.set_xlabel("growth factor") if i == 1 else None
axes[0, 0].legend(markerscale=2)
fig.tight_layout()
fig.savefig(FIG / "error_vs_growth.png", dpi=200)

# ---- Figure 3: float32 vs float64 forward error vs n ----
panels = [("wilkinson", wilk), ("random", random_df)]
panels = [(t, d) for t, d in panels if not d.empty]
fig, axes = plt.subplots(len(panels), 2, figsize=(11, 4 * len(panels)), squeeze=False)
for r, (title, data) in enumerate(panels):
    lo = data.fwd[data.fwd > 0].min() / 3
    for c, dt in enumerate(["float32", "float64"]):
        ax = axes[r, c]
        line_by_solver(ax, data[data.dtype == dt], "fwd", solvers)
        ax.set(yscale="log", ylim=(lo, None), title=f"{title}, {dt}", xlabel="n",
               ylabel="forward error (median)")
        if title == "random":
            ax.set_xscale("log")
        ax.legend()
fig.tight_layout()
fig.savefig(FIG / "float32_vs_float64.png", dpi=200)

# ---- Figure 4: condition number vs error (separates unstable algorithm from sensitive problem) ----
rc = random_df[(random_df.solver == "partial") & (random_df.fwd > 0)]
if not rc.empty:
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for dt, col in [("float64", "tab:blue"), ("float32", "tab:orange")]:
        d = rc[rc.dtype == dt]
        ax.scatter(d.cond, d.fwd, s=8, alpha=0.5, color=col, label=dt)
    ax.set(xscale="log", yscale="log", xlabel=r"$\kappa_\infty(A)$", ylabel="forward error",
           title="Random matrices, partial pivoting")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "error_vs_cond.png", dpi=200)

print("wrote", sorted(p.name for p in FIG.glob("*.png")), "and summary tables")