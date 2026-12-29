"""Numbers for the worked examples in Chapters 4-6. Writes results_v2/examples.txt."""
import sys, ast
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from src.extract_v2 import token_volume
from radon.metrics import h_visit
out = []
def p(*a):
    s = " ".join(str(x) for x in a); out.append(s); print(s)
def vol(code):
    r = h_visit(code).total; t = token_volume(code)
    return f"radon h1={r.h1} h2={r.h2} N1={r.N1} N2={r.N2} V={r.volume:.1f} | tokens {t}"
A = {c: pd.read_csv(ROOT / f"results_v2/{c}/applications.csv") for c in ("radon", "tokens")}
a = A["tokens"].merge(A["radon"][["full_name", "volume"]], on="full_name", suffixes=("_t", "_r"))
kw = dict(keep_default_na=False, na_values=[""], low_memory=False)
F = pd.read_csv(ROOT / "data_v2/files.csv", **kw)
F = F[F.full_name.isin(a.full_name) & F.status.isin(["ok", "no_operators"]) & (F["loc"] > 0)]
p("== worked function")
fn = "def mean(values):\n    total = 0\n    for v in values:\n        total += v\n    return total / len(values)\n"
p(vol(fn))
p("== two files, separate and joined")
f1 = "def area(w, h):\n    return w * h\n"; f2 = "def volume(w, h, d):\n    return w * h * d\n"
for c in (f1, f2, f1 + f2): p(vol(c))
p("== same length, different content")
c1 = "import os\nfrom app import create_app\n\napp = create_app()\napp.config.load()\napp.run()\n"
c2 = "def bmi(w, h):\n    if w <= 0 or h <= 0:\n        return None\n    m = h / 100\n    x = w / (m * m)\n    return round(x, 1)\n"
for c in (c1, c2): p(len(c.splitlines()), vol(c))
p("== concentration")
s = a["loc"].sort_values(ascending=False); p("total loc", s.sum(), "top10%", s.head(62).sum() / s.sum(), "top 10 apps", s.head(10).sum() / s.sum(), "bottom half", s.tail(309).sum() / s.sum())
nf = F.groupby("full_name").size(); a["files"] = a.full_name.map(nf)
a["st"] = pd.cut(a["loc"], [0, 5000, 50000, 1e12], right=False, labels=["Small", "Medium", "Large"])
g = a.groupby("st", observed=True); T = g.agg(n=("loc", "size"), med=("loc", "median"), mean=("loc", "mean"), sum=("loc", "sum"), fmed=("files", "median"), fsum=("files", "sum")); T["share"] = T["sum"] / T["sum"].sum(); p(T.to_string())
q = F["loc"].quantile([.1, .25, .5, .75, .9, .99]); p("file loc quantiles", q.to_dict())
p("== five projects for Spearman")
rng = a.sort_values("loc").iloc[[30, 170, 310, 450, 590]]; p(rng[["full_name", "loc", "volume_r", "volume_t"]].to_string())
for v in ("volume_r", "volume_t"): p(v, stats.spearmanr(rng["loc"], rng[v])[0], stats.pearsonr(rng["loc"], rng[v])[0])
p("== extreme ratios"); a["br"] = a.volume_r / a["loc"]; a["bt"] = a.volume_t / a["loc"]
for k in ("br", "bt"): d = a.sort_values(k); p(k, "\n" + pd.concat([d.head(4), d.tail(4)])[["full_name", "loc", "files", "br", "bt"]].round(2).to_string())
p("== prediction examples")
P = {}
for v in ("volume_r", "volume_t"):
    x, y = np.log10(a["loc"]), np.log10(a[v]); b, k = np.polyfit(x, y, 1); P[v] = (b, k); a["e_" + v] = 10 ** np.abs(y - k - b * x)
    p(v, b, 10 ** k, {n: round(10 ** k * n ** b) for n in (1000, 10000, 100000)})
m = a[(a["loc"].between(7000, 9000))].sort_values("e_volume_t"); p(m.iloc[[0, len(m) // 2, -1]][["full_name", "loc", "volume_r", "volume_t", "e_volume_r", "e_volume_t"]].to_string())
for lim in (1.1, 1.25, 1.5, 2): p("within", lim, (a.e_volume_r <= lim).mean(), (a.e_volume_t <= lim).mean())
p("== outliers application")
for v in ("volume_r", "volume_t"):
    z = lambda s: (np.log1p(s) - np.log1p(s).mean()) / np.log1p(s).std(ddof=0)
    o = a[(z(a["loc"]).abs() > 3) | (z(a[v]).abs() > 3)]; p(v, o[["full_name", "loc", v]].to_string())
p("== naive bootstrap over files")
r = np.random.default_rng(42)
for v in ("volume", "tok_volume"):
    X = F[["loc", v]].to_numpy(float); b = [stats.spearmanr(*X[r.integers(0, len(X), len(X))].T)[0] for _ in range(100)]; p(v, np.percentile(b, [2.5, 97.5]))
p("== within project"); W = {}
for n, d in F.groupby("full_name"):
    if len(d) >= 20: W[n] = [stats.spearmanr(d["loc"], d[v])[0] for v in ("volume", "tok_volume")]
W = pd.DataFrame(W, index=["r", "t"]).T; p(len(W), (W > .9).mean().to_dict(), (W > .7).mean().to_dict(), (W < .5).sum().to_dict()); W.to_csv(ROOT / "results_v2/within_files.csv")
p("== largest", a.nlargest(3, "loc")[["full_name", "loc", "files"]].to_string(), a.nsmallest(2, "loc")[["full_name", "loc"]].to_string())
p("== file size classes"); F["b"] = pd.cut(F["loc"], [0, 10, 50, 100, 500, 1e9], right=False); p(F.groupby("b", observed=True).agg(n=("loc", "size"), l=("loc", "sum"), r=("volume", "median"), t=("tok_volume", "median")).to_string())
p("comment share", F.comments.sum() / F["loc"].sum(), F.blank.sum() / F["loc"].sum(), F.sloc.sum() / F["loc"].sum())
(ROOT / "results_v2/examples.txt").write_text("\n".join(out), encoding="utf-8")
