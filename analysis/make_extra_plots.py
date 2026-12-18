"""Plots for the extra experiments. Run: python -m analysis.make_extra_plots"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW, SUMMARY, FIG = ROOT / "results/raw", ROOT / "results/summary", ROOT / "figures"
COLORS = {"none": "tab:red", "partial": "tab:blue", "complete": "tab:green", "scipy": "tab:gray"}
STYLES = {"none": "-", "partial": "--", "complete": "-", "scipy": ":"}

# ---- Hilbert ----
h = pd.read_csv(RAW / "hilbert.csv")
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
d64 = h[h.dtype == "float64"]
for s in ["none", "partial", "complete", "scipy"]:
    d = d64[(d64.solver == s)]
    if s != "scipy":
        axes[0].plot(d.n, d.growth, STYLES[s], color=COLORS[s], marker="o", ms=3, label=s)
    axes[1].plot(d.n, d.fwd.where(d.fwd > 0), STYLES[s], color=COLORS[s], marker="o", ms=3, label=s)
cond = d64[d64.solver == "partial"]
axes[2].plot(cond.n, cond.cond, "k-o", ms=3)
axes[0].set(yscale="log", xlabel="n", ylabel="growth factor", title="Hilbert: growth (float64)")
axes[1].set(yscale="log", xlabel="n", ylabel="forward error", title="Hilbert: forward error (float64)")
axes[2].set(yscale="log", xlabel="n", ylabel=r"$\kappa_\infty(A)$", title="Hilbert: condition number")
axes[0].legend(); axes[1].legend()
fig.tight_layout()
fig.savefig(FIG / "hilbert.png", dpi=200)

# ---- tiny-pivot sweep ----
t = pd.read_csv(RAW / "tiny_sweep.csv")
t["failed"] = t.status != "ok"
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for s in ["none", "partial", "complete"]:
    d = t[(t.solver == s) & (t.dtype == "float64")].groupby("eps")
    axes[0].plot(d.growth.median().index, d.growth.median().values, STYLES[s], color=COLORS[s], marker="o", ms=3, label=s)
for dt, ls in [("float64", "-"), ("float32", "--")]:
    d = t[(t.solver == "none") & (t.dtype == dt)].groupby("eps")
    axes[1].plot(d.fwd.median().index, d.fwd.median().values, ls, color="tab:red", marker="o", ms=3, label=f"none, {dt}")
    d = t[(t.solver == "partial") & (t.dtype == dt)].groupby("eps")
    axes[1].plot(d.fwd.median().index, d.fwd.median().values, ls, color="tab:blue", marker="o", ms=3, label=f"partial, {dt}")
for dt, ls in [("float64", "-"), ("float32", "--")]:
    d = t[(t.solver == "none") & (t.dtype == dt)].groupby("eps").failed.mean()
    axes[2].plot(d.index, d.values, ls, color="tab:red", marker="o", ms=3, label=f"none, {dt}")
for ax, title, yl in zip(axes, ["Growth factor (float64)", "Forward error (median)", "No pivoting: fraction of runs failed"],
                         ["growth factor", "forward error", "fraction failed"]):
    ax.set(xscale="log", xlabel=r"size of the (1,1) entry", ylabel=yl, title=title)
    ax.invert_xaxis()
axes[0].set_yscale("log"); axes[1].set_yscale("log")
axes[0].legend(); axes[1].legend(fontsize=8); axes[2].legend()
fig.tight_layout()
fig.savefig(FIG / "tiny_sweep.png", dpi=200)
print("wrote hilbert.png, tiny_sweep.png")