"""Why is the file slope above 1 and the application slope close to 1? Writes results_v2/slope_check.csv."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
A = pd.read_csv(ROOT / "results_v2/tokens/applications.csv")
F = pd.read_csv(ROOT / "data_v2/files.csv", keep_default_na=False, na_values=[""], low_memory=False,
                usecols=["full_name", "status", "loc", "N1", "N2", "tok_N1", "tok_N2", "tok_h1", "tok_h2", "tok_volume"])
F = F[F.full_name.isin(A.full_name) & F.status.isin(["ok", "no_operators"]) & (F["loc"] > 0)]
F["N"] = F.tok_N1 + F.tok_N2; F["eta"] = F.tok_h1 + F.tok_h2; G = F[F.tok_volume > 0]
s = lambda x, y: np.polyfit(np.log10(x), np.log10(y), 1)[0]
out = [("file slope of N on LOC", s(G["loc"], G.N)), ("file slope of log2(eta) on LOC", s(G["loc"], np.log2(G.eta))), ("file slope of V on LOC", s(G["loc"], G.tok_volume))]
g = F.groupby("full_name").agg(loc=("loc", "sum"), n=("loc", "size"), N=("N", "sum")); g["mean"] = g["loc"] / g.n
out += [("application slope of number of files on LOC", s(g["loc"], g.n)), ("application slope of mean file length on LOC", s(g["loc"], g["mean"])), ("application slope of N on LOC", s(g["loc"], g.N))]
for a, b in ((1, 50), (50, 200), (200, 1000), (1000, 1e9)):
    q = G[(G["loc"] >= a) & (G["loc"] < b)]; out.append((f"median vocabulary, files {a}-{b:g} LOC", q.eta.median())); out.append((f"median tokens per line, files {a}-{b:g} LOC", (q.N / q["loc"]).median()))
d = pd.DataFrame(out, columns=["quantity", "value"]); d.to_csv(ROOT / "results_v2/slope_check.csv", index=False); print(d.to_string())
