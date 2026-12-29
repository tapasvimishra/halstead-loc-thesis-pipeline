"""Figures and LaTeX tables for the thesis. Reads data_v2/ and results_v2/, writes results_v2/figures and results_v2/tables."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
ROOT = Path(__file__).resolve().parent.parent
FIG, TAB = ROOT / "results_v2/figures", ROOT / "results_v2/tables"
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
COL = {"radon": "#257de0", "tokens": "#f47230"}; NAME = {"radon": "Radon count", "tokens": "All-token count"}
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})
C = ("radon", "tokens")
A = {c: pd.read_csv(ROOT / f"results_v2/{c}/applications.csv") for c in C}
L = {c: pd.read_csv(ROOT / f"results_v2/{c}/levels.csv").set_index("level") for c in C}
S = {c: pd.read_csv(ROOT / f"results_v2/{c}/strata.csv").set_index("level") for c in C}
def save(f, n): f.savefig(FIG / f"{n}.pdf", bbox_inches="tight"); f.savefig(FIG / f"{n}.png", dpi=150, bbox_inches="tight"); plt.close(f)
def grid(a, ax="both"): a.grid(True, axis=ax, color=GRID, lw=.5); a.set_axisbelow(True)

# 1 distributions of LOC and Volume per application
f, ax = plt.subplots(1, 3, figsize=(6.6, 2.2), sharey=True)
for a, (v, col, t, x) in zip(ax, [(A["radon"]["loc"], "#666666", "LOC", "Lines of code"), (A["radon"].volume, COL["radon"], "Volume, Radon count", "Bits"), (A["tokens"].volume, COL["tokens"], "Volume, all tokens", "Bits")]):
    a.hist(v, bins=np.logspace(np.log10(v.min()), np.log10(v.max()), 26), color=col, edgecolor="white", lw=.6)
    a.set_xscale("log"); a.set_title(t); a.set_xlabel(x); grid(a, "y"); a.axvline(v.median(), color=INK, lw=1, ls="--")
    a.text(v.median() * 1.15, 1.0, f"median {v.median():,.0f}", transform=a.get_xaxis_transform(), va="top", fontsize=7)
ax[0].set_ylabel("Applications"); f.tight_layout(); save(f, "distributions")

# 2 application scatter
f, ax = plt.subplots(1, 2, figsize=(6.6, 3.1))
for a, c in zip(ax, C):
    d, l = A[c], L[c].loc["Application"]; x, y = np.log10(d["loc"]), np.log10(d.volume); b, k = np.polyfit(x, y, 1)
    a.scatter(d["loc"], d.volume, s=11, color=COL[c], alpha=.45, lw=0); g = np.array([d["loc"].min(), d["loc"].max()])
    a.plot(g, 10 ** k * g ** b, color=INK, lw=1.3); a.set_xscale("log"); a.set_yscale("log"); grid(a); a.set_title(NAME[c])
    a.set_xlabel("Lines of code"); a.set_ylabel("Volume (bits)")
    a.text(.04, .96, f"Spearman $\\rho$ = {l.spearman:.3f}\nslope = {l.beta:.3f}\n$R^2$ = {l.r2_loglog:.3f}", transform=a.transAxes, va="top")
for a in ax: lo, hi = a.get_ylim(); m = np.sqrt(lo * hi); a.set_ylim(m / 10 ** 2.6, m * 10 ** 2.6)
f.tight_layout(); save(f, "scatter_applications")

# 3 file density
kw = dict(keep_default_na=False, na_values=[""], low_memory=False)
F = pd.read_csv(ROOT / "data_v2/files.csv", usecols=["full_name", "status", "loc", "volume", "tok_volume"], **kw)
F = F[F.full_name.isin(A["radon"].full_name) & F.status.isin(["ok", "no_operators"]) & (F["loc"] > 0)]
f, ax = plt.subplots(1, 2, figsize=(6.6, 3.0), layout="constrained")
for a, c, v in zip(ax, C, ("volume", "tok_volume")):
    d = F[F[v] > 0]; cm = LinearSegmentedColormap.from_list("s", ["#eaf2fc", COL["radon"], "#0b2f5c"])
    h = a.hexbin(d["loc"], d[v], xscale="log", yscale="log", gridsize=45, norm=LogNorm(1, 1500), cmap=cm, lw=0, mincnt=1)
    a.set_title(NAME[c]); a.set_xlabel("Lines of code"); a.set_ylabel("Volume (bits)"); grid(a)
    a.text(.04, .96, f"not shown: {(F[v] == 0).sum():,} files\nwith Volume 0 ({(F[v] == 0).mean():.1%})", transform=a.transAxes, va="top")
cb = f.colorbar(h, ax=ax, shrink=.85, pad=.02); cb.set_label("Files per cell"); cb.outline.set_visible(False); save(f, "density_files")

# 4 and 6 dot plots with intervals
def dots(T, rows, labels, name):
    f, a = plt.subplots(figsize=(6.2, .52 * len(rows) + .9))
    for i, r in enumerate(rows):
        for c, o in zip(C, (-.14, .14)):
            q = T[c].loc[r]; a.plot([q.rho_lo, q.rho_hi], [i + o] * 2, color=COL[c], lw=2, solid_capstyle="round", zorder=2)
            a.plot(q.spearman, i + o, "o", color=COL[c], ms=7, mec="white", mew=1, zorder=3, label=NAME[c] if i == 0 else None)
            a.text(q.rho_hi + .008, i + o, f"{q.spearman:.3f}", va="center", fontsize=7.5)
    a.set_yticks(range(len(rows)), labels, color=INK); a.invert_yaxis(); a.set_xlim(.4, 1.04); a.set_xlabel("Spearman $\\rho$ with 95 % bootstrap interval")
    grid(a, "x"); a.spines["left"].set_visible(False); a.tick_params(left=False); a.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2); save(f, name)
lv = ["Application", "Package", "File", "Class"]; dots(L, lv, [f"{l}\n(n = {int(L['radon'].loc[l].n):,})" for l in lv], "spearman_levels")
st = ["Small", "Medium", "Large"]; dots(S, st, [f"{s}\n(n = {int(S['radon'].loc[s].n)})" for s in st], "spearman_strata")

# 5 ratio relative to its median
f, a = plt.subplots(figsize=(6.2, 2.6)); bins = np.logspace(-1.7, 1.3, 46)
for c in C:
    r = A[c].volume / A[c]["loc"]; a.hist((r / r.median()).clip(bins[0], bins[-1]), bins=bins, histtype="stepfilled", color=COL[c], alpha=.22)
    a.hist((r / r.median()).clip(bins[0], bins[-1]), bins=bins, histtype="step", color=COL[c], lw=1.8, label=f"{NAME[c]} (median {r.median():.1f} bits per line)")
a.set_xscale("log"); a.set_xticks([.05, .1, .2, .5, 1, 2, 5, 10], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10"]); a.minorticks_off()
a.set_xlabel("Volume per line divided by the median of the count"); a.set_ylabel("Applications"); grid(a, "y"); a.legend(loc="upper left", fontsize=7.5); save(f, "ratio_applications")

# 7 prediction error
f, a = plt.subplots(figsize=(6.2, 2.6))
for c in C:
    x, y = np.log10(A[c]["loc"]), np.log10(A[c].volume); b, k = np.polyfit(x, y, 1); e = np.sort(10 ** np.abs(y - k - b * x))
    a.plot(e, np.arange(1, len(e) + 1) / len(e) * 100, color=COL[c], lw=2, label=NAME[c]); m = np.median(e)
    a.plot(m, 50, "o", color=COL[c], ms=7, mec="white", mew=1); a.annotate(f"{m:.2f}", (m, 50), xytext=(7, -10) if c == "radon" else (-22, 4), textcoords="offset points")
a.set_xlim(1, 5); a.set_ylim(0, 101); a.set_xlabel("Factor between actual Volume and Volume predicted from LOC"); a.set_ylabel("Applications (%)"); grid(a); a.legend(loc="lower right"); save(f, "prediction_error")

# 8 share of zero-Volume files by size
ed = [1, 10, 25, 50, 100, 250, 500, np.inf]; lb = ["1–9", "10–24", "25–49", "50–99", "100–249", "250–499", "500+"]
F["b"] = pd.cut(F["loc"], ed, right=False, labels=lb); z = F.groupby("b", observed=True).agg(radon=("volume", lambda s: (s == 0).mean() * 100), tokens=("tok_volume", lambda s: (s == 0).mean() * 100))
f, a = plt.subplots(figsize=(6.2, 2.5)); x = np.arange(len(lb))
for c, o in zip(C, (-.2, .2)):
    a.bar(x + o, z[c], .37, color=COL[c], label=NAME[c])
    for i, v in enumerate(z[c]): a.text(i + o, v + 1.5, f"{v:.0f}" if v >= 1 else "<1" if v > 0 else "0", ha="center", fontsize=7)
a.set_xticks(x, lb); a.set_xlabel("Lines of code in the file"); a.set_ylabel("Files with Volume 0 (%)"); a.set_ylim(0, 105); grid(a, "y"); a.legend(); save(f, "zero_volume")

# ---- tables (tabular bodies only)
def tex(n, head, rows, spec):
    (TAB / f"{n}.tex").write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n" % (spec, head, "\n".join(r if r.startswith("\\") else r + " \\\\" for r in rows)), encoding="utf-8")
i0 = lambda v: f"{v:,.0f}"; n3 = lambda v: f"{v:.3f}"; ci = lambda a, b: f"[{a:.3f}, {b:.3f}]"; sh = {"radon": "Radon", "tokens": "All tokens"}
P = {c: pd.read_csv(ROOT / f"results_v2/{c}/normality.csv") for c in C}
tex("descriptive", r"Level ($n$) & Variable & Mean & Median & Std.\ dev.\ & Maximum", sum([[f"{l} ({i0(L['radon'].loc[l].n)}) & LOC & " + " & ".join(i0(L['radon'].loc[l][k]) for k in ("loc_mean", "loc_median", "loc_sd", "loc_max"))]
    + [f" & Volume, {sh[c]} & " + " & ".join(i0(L[c].loc[l][k]) if L[c].loc[l][k] >= 100 else f"{L[c].loc[l][k]:.1f}" for k in ("vol_mean", "vol_median", "vol_sd", "vol_max")) for c in C] + ["\\addlinespace"] for l in lv], [])[:-1], "llrrrr")
def cor(T, rows, n, first): tex(n, first + r" & Count & $n$ & Spearman $\rho$ & 95\,\% interval & Pearson $r$ & 95\,\% interval", sum([[f"{r if c == 'radon' else ''} & {sh[c]} & {i0(T[c].loc[r].n)} & {n3(T[c].loc[r].spearman)} & {ci(T[c].loc[r].rho_lo, T[c].loc[r].rho_hi)} & {n3(T[c].loc[r].pearson)} & {ci(T[c].loc[r].r_lo, T[c].loc[r].r_hi)}" for c in C] + ["\\addlinespace"] for r in rows], [])[:-1], "llrcccc")
cor(L, lv, "correlation", "Level"); cor(S, st, "strata_correlation", "Stratum")
def reg(T, rows, n, first): tex(n, first + r" & Count & $n$ in fit & Slope $\hat{\beta}$ & 95\,\% interval & $R^2$", sum([[f"{r if c == 'radon' else ''} & {sh[c]} & {i0(T[c].loc[r].n_fit)} & {n3(T[c].loc[r].beta)} & {ci(T[c].loc[r].beta_boot_lo, T[c].loc[r].beta_boot_hi)} & {n3(T[c].loc[r].r2_loglog)}" for c in C] + ["\\addlinespace"] for r in rows], [])[:-1], "llrccc")
reg(L, lv, "regression", "Level"); reg(S, st, "strata_regression", "Stratum")
def rat(T, rows, n, first): tex(n, first + r" & Count & Median & Lower quartile & Upper quartile & IQR / median & Maximum", sum([[f"{r if c == 'radon' else ''} & {sh[c]} & {T[c].loc[r].ratio_median:.2f} & {T[c].loc[r].ratio_q1:.2f} & {T[c].loc[r].ratio_q3:.2f} & {T[c].loc[r].ratio_iqr / T[c].loc[r].ratio_median:.2f} & {T[c].loc[r].ratio_max:,.1f}" for c in C] + ["\\addlinespace"] for r in rows], [])[:-1], "llrrrrr")
rat(L, lv, "ratio", "Level"); rat(S, st, "strata_ratio", "Stratum")
O = {c: pd.read_csv(ROOT / f"results_v2/{c}/outliers.csv").set_index("level") for c in C}
tex("outliers", r"Level & Count & Outliers & $\rho$ all data & $\rho$ without outliers & Change", sum([[f"{l if c == 'radon' else ''} & {sh[c]} & {i0(O[c].loc[l].outliers)} & {O[c].loc[l].rho_all:.4f} & {O[c].loc[l].rho_trimmed:.4f} & ${O[c].loc[l].change:.4f}$" for c in C] + ["\\addlinespace"] for l in lv], [])[:-1], "llrccc")
rows = []
for l in lv:
    for v, c in (("loc", "radon"), ("volume", "radon"), ("volume", "tokens")):
        q = P[c][(P[c].level == l) & (P[c].variable == v)]; r, g = q.iloc[0], q.iloc[1]; w = "$W$" if "Shapiro" in r.test else "$K^2$"
        s = (lambda x: f"{x:.3f}") if "Shapiro" in r.test else i0; pg = lambda x: "$< 0.001$" if x < .001 else f"{x:.3f}"
        rows.append(f"{l if v == 'loc' else ''} & {'LOC' if v == 'loc' else 'Volume, ' + sh[c]} & {w} & {s(r.statistic)} & {pg(r.p)} & {s(g.statistic)} & {pg(g.p)}")
    rows.append("\\addlinespace")
tex("normality", r"Level & Variable & Test & Raw data & $p$ & Logarithm & $p$", rows[:-1], "lllrrrr")
N = {c: pd.read_csv(ROOT / f"results_v2/{c}/sensitivity.csv") for c in C}
pick = [("main", "Main analysis"), ("sloc instead of loc", "Lines without blanks and comments (sloc)"), ("lloc instead of loc", "Logical lines (lloc)"), ("only applications with every file measured", "Only applications with every file measured"), ("likely duplicate files removed", "Likely duplicate files removed"), ("applications >= 5,000 LOC", "Only applications with at least 5,000 LOC")]
rows = []
for k, t in pick:
    g = [N[c][(N[c].check == k) & (N[c].level == "Application")].iloc[0] for c in C]; rows.append(f"{t} & {i0(g[0].n)} & {n3(g[0].spearman)} & {n3(g[1].spearman)}")
tex("sensitivity", r"Check & $n$ & $\rho$ Radon & $\rho$ all tokens", rows, "lrcc")
W = {c: pd.read_csv(ROOT / f"results_v2/{c}/within_project.csv").set_index("level") for c in C}
tex("within", r"Unit & Count & Projects & 5th perc.\ & Lower quartile & Median & Upper quartile", [f"{l if c == 'radon' else ''} & {sh[c]} & {i0(W[c].loc[l].projects)} & {n3(W[c].loc[l].p5)} & {n3(W[c].loc[l].q1)} & {n3(W[c].loc[l]['median'])} & {n3(W[c].loc[l].q3)}" for l in ("File", "Class") for c in C], "llrcccc")
print("done")
