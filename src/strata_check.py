"""
Is the lower Spearman rho inside the size strata more than the effect of the narrower LOC range?
Model: ONE log-log line and ONE error distribution for all applications. The residuals of the
fit are shuffled over all applications 5,000 times; rho per stratum is recomputed each time.
Writes results_v2/strata_check.csv.   Usage: python src/strata_check.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent
rows = []
for c in ("radon", "tokens"):
    A = pd.read_csv(ROOT / f"results_v2/{c}/applications.csv")
    x, y = np.log10(A["loc"].to_numpy(float)), np.log10(A.volume.to_numpy(float))
    r = stats.linregress(x, y); fit = r.intercept + r.slope * x; e = y - fit
    rng = np.random.default_rng(42)
    ms = {s: (A.stratum == s).to_numpy() for s in ("Small", "Medium", "Large")}
    sim = {s: [] for s in ms}
    for _ in range(5000):
        z = fit + rng.permutation(e)
        for s, m in ms.items(): sim[s].append(stats.spearmanr(x[m], z[m])[0])
    for s, m in ms.items():
        q = np.percentile(sim[s], [2.5, 50, 97.5]); obs = stats.spearmanr(x[m], y[m])[0]
        rows.append(dict(count=c, stratum=s, n=int(m.sum()), rho_observed=obs, rho_expected=q[1], lo=q[0], hi=q[2],
                         inside=bool(q[0] <= obs <= q[2]), median_factor=np.median(10 ** np.abs(e[m])), sd_residual=e[m].std(ddof=1)))
    print(c, "Levene test for equal residual spread:", stats.levene(*[e[m] for m in ms.values()]))
d = pd.DataFrame(rows); d.to_csv(ROOT / "results_v2/strata_check.csv", index=False); print(d.round(3).to_string())

# --- does the result depend on how popular the repositories are?
S = pd.read_csv(ROOT / "data/candidates.csv")[["full_name", "stars"]]
R, T = (pd.read_csv(ROOT / f"results_v2/{c}/applications.csv").merge(S, on="full_name") for c in ("radon", "tokens"))
bins, lab = [20, 51, 101, 201, 501, 2001, np.inf], ["20--50", "51--100", "101--200", "201--500", "501--2,000", "2,001 and more"]
cand = pd.cut(S.stars, bins, right=False, labels=lab); rs, ts = (pd.cut(d.stars, bins, right=False, labels=lab) for d in (R, T))
st, rows = [], []
for l in lab:
    c, a, b = S.stars[cand == l], R[rs == l], T[ts == l]
    st.append(dict(bucket=l, star_min=c.min(), star_max=c.max(), candidates=len(c), analysed=len(a), loc_median=a["loc"].median(),
                   rho_radon=stats.spearmanr(a["loc"], a.volume)[0], rho_tokens=stats.spearmanr(b["loc"], b.volume)[0]))
st = pd.DataFrame(st); st.to_csv(ROOT / "results_v2/stars.csv", index=False); print(st.to_string())
TAB = ROOT / "results_v2/tables"
rng_ = lambda r: f"{r.star_min:,}" if r.star_min == r.star_max else f"{r.star_min:,}--{r.star_max:,}"
def tex(n, spec, head, rows): (TAB / f"{n}.tex").write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n" % (spec, head, "\n".join(r + " \\\\" for r in rows)), encoding="utf-8")
tex("buckets", "lrrr", "Star range of the query & Stars of the repositories found & Candidates & Analysed",
    [f"{r.bucket} & {rng_(r)} & {r.candidates} & {r.analysed}" for r in st.itertuples()] + [f"\\midrule\nAll & & {st.candidates.sum()} & {st.analysed.sum()}"])
tex("stars", "lrrcc", "Star range & $n$ & Median LOC & $\\rho$ Radon & $\\rho$ all tokens", [f"{r.bucket} & {r.analysed} & {r.loc_median:,.0f} & {r.rho_radon:.3f} & {r.rho_tokens:.3f}" for r in st.itertuples()])
N = {"radon": "Radon", "tokens": "All tokens"}
tex("strata_check", "llccc", "Stratum & Count & $\\rho$ observed & $\\rho$ expected & 95\\,\\% range of expected values",
    [f"{s if c == 'radon' else ''} & {N[c]} & {q.rho_observed:.3f} & {q.rho_expected:.3f} & [{q.lo:.3f}, {q.hi:.3f}]" for s in ("Small", "Medium", "Large") for c in N for q in [d[(d["count"] == c) & (d.stratum == s)].iloc[0]]])
