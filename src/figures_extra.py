"""Additional explanatory figures for Chapter 5. Reads data_v2/ and results_v2/, writes results_v2/figures."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent; FIG = ROOT / "results_v2/figures"
COL = {"radon": "#257de0", "tokens": "#f47230"}; NAME = {"radon": "Radon count", "tokens": "All-token count"}; C = ("radon", "tokens")
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})
A = {c: pd.read_csv(ROOT / f"results_v2/{c}/applications.csv") for c in C}; V = {"radon": "volume", "tokens": "tok_volume"}
def save(f, n): f.savefig(FIG / f"{n}.pdf", bbox_inches="tight"); f.savefig(FIG / f"{n}.png", dpi=150, bbox_inches="tight"); plt.close(f)
def grid(a, ax="both"): a.grid(True, axis=ax, color=GRID, lw=.5); a.set_axisbelow(True)
kw = dict(keep_default_na=False, na_values=[""], low_memory=False)
def load(n, cols):
    d = pd.read_csv(ROOT / f"data_v2/{n}.csv", usecols=cols, **kw)
    return d[d.full_name.isin(A["radon"].full_name) & d.status.isin(["ok", "no_operators"]) & (d["loc"] > 0)]

# normal quantile plots of LOC, raw and logarithmic
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6)); x = A["radon"]["loc"]
for a, v, t, y in zip(ax, (x / 1000, np.log10(x)), ("Raw values", "Logarithms"), ("LOC (thousand lines)", "log10 LOC")):
    (q, s), (m, k, _) = stats.probplot(v); a.scatter(q, s, s=9, color=COL["radon"], alpha=.5, lw=0); a.plot(q, m * q + k, color=INK, lw=1.2)
    a.set_title(t); a.set_xlabel("Quantile of the normal distribution"); a.set_ylabel(y); grid(a)
f.tight_layout(); save(f, "qq_loc")

# packages
F = load("files", ["full_name", "package", "status", "loc", "volume", "tok_volume"])
P = F.groupby(["full_name", "package"])[["loc", "volume", "tok_volume"]].sum(); print("packages", len(P))
f, ax = plt.subplots(1, 2, figsize=(6.6, 3.0))
for a, c in zip(ax, C):
    d = P[P[V[c]] > 0]; a.scatter(d["loc"], d[V[c]], s=7, color=COL[c], alpha=.35, lw=0); a.set_xscale("log"); a.set_yscale("log"); grid(a)
    a.set_title(NAME[c]); a.set_xlabel("Lines of code"); a.set_ylabel("Volume (bits)")
    a.text(.04, .96, f"Spearman $\\rho$ = {stats.spearmanr(P['loc'], P[V[c]])[0]:.3f}\nnot shown: {(P[V[c]] == 0).sum()} with Volume 0", transform=a.transAxes, va="top")
f.tight_layout(); save(f, "scatter_packages")

# classes
K = load("classes", ["full_name", "status", "loc", "volume", "tok_volume"]); print("classes", len(K))
f, ax = plt.subplots(1, 2, figsize=(6.6, 3.0), layout="constrained"); cm = LinearSegmentedColormap.from_list("s", ["#eaf2fc", COL["radon"], "#0b2f5c"])
for a, c in zip(ax, C):
    d = K[K[V[c]] > 0]; h = a.hexbin(d["loc"], d[V[c]], xscale="log", yscale="log", gridsize=45, norm=LogNorm(1, 5000), cmap=cm, lw=0, mincnt=1)
    a.set_title(NAME[c]); a.set_xlabel("Lines of code"); a.set_ylabel("Volume (bits)"); grid(a); z = K[V[c]] == 0
    a.text(.04, .96, f"not shown: {z.sum():,} classes\nwith Volume 0 ({z.mean():.1%})", transform=a.transAxes, va="top")
cb = f.colorbar(h, ax=ax, shrink=.85, pad=.02); cb.set_label("Classes per cell"); cb.outline.set_visible(False); save(f, "density_classes")

# rho within single projects
W = pd.read_csv(ROOT / "results_v2/within_files.csv", index_col=0); f, ax = plt.subplots(1, 2, figsize=(6.4, 2.3), sharey=True)
for a, c, k in zip(ax, C, ("r", "t")):
    a.hist(W[k], bins=np.arange(-.3, 1.0001, .05), color=COL[c], edgecolor="white", lw=.6); a.axvline(W[k].median(), color=INK, lw=1, ls="--")
    a.set_title(NAME[c]); a.set_xlabel("Spearman $\\rho$ within the project"); grid(a, "y"); a.text(.03, .95, f"median {W[k].median():.3f}", transform=a.transAxes, va="top")
print("within min", W.min().to_dict()); ax[0].set_ylabel("Projects"); f.tight_layout(); save(f, "within_projects")

# strata in the scatter plot
f, ax = plt.subplots(1, 2, figsize=(6.6, 3.1)); shade = {"radon": ["#9cc4f2", "#257de0", "#0b3f80"], "tokens": ["#f9b794", "#f47230", "#9c3f0d"]}
for a, c in zip(ax, C):
    d = A[c]; g = pd.cut(d["loc"], [0, 5000, 50000, 1e12], right=False, labels=["Small", "Medium", "Large"])
    for s, col, mk in zip(["Small", "Medium", "Large"], shade[c], "os^"):
        e = d[g == s]; a.scatter(e["loc"], e.volume, s=11, color=col, marker=mk, alpha=.6, lw=0, label=f"{s}: $\\rho$ = {stats.spearmanr(e['loc'], e.volume)[0]:.3f}")
    for v in (5000, 50000): a.axvline(v, color=SOFT, lw=.8, ls="--")
    a.set_xscale("log"); a.set_yscale("log"); a.set_title(f"{NAME[c]} (all: $\\rho$ = {stats.spearmanr(d['loc'], d.volume)[0]:.3f})"); a.set_xlabel("Lines of code"); a.set_ylabel("Volume (bits)"); grid(a); a.legend(loc="upper left", fontsize=7, handletextpad=.2)
for a in ax: lo, hi = a.get_ylim(); m = np.sqrt(lo * hi); a.set_ylim(m / 10 ** 2.7, m * 10 ** 2.7)
f.tight_layout(); save(f, "strata_scatter")
