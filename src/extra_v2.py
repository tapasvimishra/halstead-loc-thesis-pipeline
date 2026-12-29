"""
Additional figures and numbers for Chapters 5 and 6. Reads data_v2/ and results_v2/, writes results_v2/extra.csv.
Usage: python src/extra_v2.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent
R = pd.read_csv(ROOT / "results_v2/radon/applications.csv"); T = pd.read_csv(ROOT / "results_v2/tokens/applications.csv")
A = R[["full_name", "loc", "sloc", "cc_total", "volume", "stratum"]].rename(columns={"volume": "radon"}).merge(T[["full_name", "volume"]].rename(columns={"volume": "tokens"}), on="full_name")
out = []
def put(k, v): out.append((k, v)); print(f"{k}: {v:.6g}")
put("n", len(A))
put("spearman radon volume vs token volume", stats.spearmanr(A.radon, A.tokens)[0])
for s, g in A.groupby("stratum"): put(f"sd log10 LOC {s}", np.log10(g["loc"]).std(ddof=1))
put("sd log10 LOC all", np.log10(A["loc"]).std(ddof=1))
rng = np.random.default_rng(42)
B = np.array([[stats.spearmanr(d["loc"], d.radon)[0], stats.spearmanr(d["loc"], d.tokens)[0]] for d in (A.iloc[rng.integers(0, len(A), len(A))] for _ in range(1000))])
d = B[:, 1] - B[:, 0]; put("difference tokens-radon lo", np.percentile(d, 2.5)); put("difference tokens-radon hi", np.percentile(d, 97.5))
for c in ("radon", "tokens"):
    x, y = np.log10(A["loc"].to_numpy(float)), np.log10(A[c].to_numpy(float))
    r = stats.linregress(x, y); e = np.abs(y - r.intercept - r.slope * x); f = 10 ** e
    put(f"{c} intercept", r.intercept)
    for q in (50, 75, 90, 95): put(f"{c} prediction factor p{q}", np.percentile(f, q))
    # leave-one-out version of the same error
    h = 1 / len(x) + (x - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum()
    put(f"{c} loo prediction factor p50", np.percentile(10 ** (e / (1 - h)), 50))
    tau = stats.kendalltau(x, y)[0]; put(f"{c} kendall", tau); put(f"{c} share of project pairs ranked differently", (1 - tau) / 2)
    put(f"{c} spearman p", stats.spearmanr(x, y)[1])
    q = np.percentile(A[c] / A["loc"], [5, 95]); put(f"{c} ratio p5", q[0]); put(f"{c} ratio p95", q[1])
    # pairs of projects whose LOC differ by less than 10 %
    s = A.sort_values("loc"); L, V = s["loc"].to_numpy(float), s[c].to_numpy(float); w = []
    for i in range(len(L)):
        j = np.arange(i + 1, np.searchsorted(L, L[i] * 1.1)); w.append(np.maximum(V[j], V[i]) / np.minimum(V[j], V[i]))
    w = np.concatenate(w); put(f"{c} similar-size pairs", len(w)); put(f"{c} similar-size volume factor p50", np.median(w)); put(f"{c} similar-size volume factor p90", np.percentile(w, 90))
    lo = A[A.stratum == "Small"]
kw = dict(keep_default_na=False, na_values=[""], low_memory=False)
F = pd.read_csv(ROOT / "data_v2/files.csv", usecols=["full_name", "package", "status", "loc", "N1", "N2", "volume", "tok_N1", "tok_N2", "tok_volume"], **kw)
F = F[F.full_name.isin(A.full_name) & F.status.isin(["ok", "no_operators"]) & (F["loc"] > 0)]
put("radon length / token length, all files", (F.N1 + F.N2).sum() / (F.tok_N1 + F.tok_N2).sum())
put("radon operators / token operators", F.N1.sum() / F.tok_N1.sum()); put("radon operands / token operands", F.N2.sum() / F.tok_N2.sum())
put("tokens per line", (F.tok_N1 + F.tok_N2).sum() / F["loc"].sum())
for a, b in ((1, 10), (10, 25), (25, 50), (50, 100), (100, 250), (250, 500), (500, 1e9)):
    g = F[(F["loc"] >= a) & (F["loc"] < b)]
    put(f"files {a}-{b:g} n", len(g)); put(f"files {a}-{b:g} zero share radon", (g.volume == 0).mean()); put(f"files {a}-{b:g} zero share tokens", (g.tok_volume == 0).mean())
put("packages per application median", F.groupby("full_name").package.nunique().median())
fpa = F.groupby("full_name").size(); put("files per application median", fpa.median()); put("files per application mean", fpa.mean()); put("max files share", fpa.max() / len(F))
C = pd.read_csv(ROOT / "data/candidates.csv"); print(C.columns.tolist())
st = [c for c in C.columns if "star" in c.lower()][0]
bins = [20, 51, 101, 201, 501, 2001, np.inf]
C["b"] = pd.cut(C[st], bins, right=False, labels=["20-50", "51-100", "101-200", "201-500", "501-2000", ">2000"]); C["an"] = C.full_name.isin(A.full_name)
print(C.groupby("b", observed=False).agg(c=("an", "size"), a=("an", "sum")))
for b, g in C.groupby("b", observed=False): put(f"stars {b} candidates", len(g)); put(f"stars {b} analysed", g.an.sum())
pd.DataFrame(out, columns=["quantity", "value"]).to_csv(ROOT / "results_v2/extra.csv", index=False)
