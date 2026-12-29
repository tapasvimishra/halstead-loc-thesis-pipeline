"""
Stage 3 (version 2): statistics on data_v2/. Writes only to results_v2/ (or --out).

Same definitions as analyze.py (Radon loc, summed Volume, >= 1,000 LOC per application, strata,
log1p z-score > 3 as outlier, log-log fit on Volume > 0). New: class level, project-level (cluster)
bootstrap, within-project correlations, reasons for zero Volume, sensitivity checks, old-vs-new table.
Files that could not be measured (parse_error, timeout, crash) are left out of BOTH sums and counted.

Usage: python src/analyze_v2.py [--count radon|tokens] [--parts] [--out dir] [--boot 1000]
       --count tokens uses the Volume over all lexical tokens instead of Radon's Volume
       --parts reads data_v2/parts (preview while the extraction is still running)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SEED, MIN_LOC, Z = 42, 1000, 3
STRATA = [("Small", 1_000, 5_000), ("Medium", 5_000, 50_000), ("Large", 50_000, np.inf)]
MEASURED = ["ok", "no_operators"]


def load(kind, parts):
    d = ROOT / "data_v2"
    kw = dict(keep_default_na=False, na_values=[""], low_memory=False)   # a package may be called "null"
    if not parts:
        return pd.read_csv(d / f"{kind}.csv", **kw)
    fs = [pd.read_csv(p, **kw) for p in sorted((d / "parts").glob(f"*.{kind}.csv"))]
    return pd.concat([f for f in fs if len(f)], ignore_index=True)


def fit(x, y):
    m = (x > 0) & (y > 0)
    r = stats.linregress(np.log10(x[m]), np.log10(y[m]))
    t = stats.t.ppf(.975, m.sum() - 2)
    return dict(beta=r.slope, beta_lo=r.slope - t * r.stderr, beta_hi=r.slope + t * r.stderr,
                r2_loglog=r.rvalue ** 2, n_fit=int(m.sum()))


def boot(df, B, x="loc", y="volume"):
    """95 % percentile intervals; whole applications are resampled, because files of one project are not independent."""
    rng = np.random.default_rng(SEED)
    codes, names = pd.factorize(df["full_name"])
    order = np.argsort(codes, kind="stable")
    ends = np.cumsum(np.bincount(codes)); starts = ends - np.bincount(codes)
    groups = [order[a:b] for a, b in zip(starts, ends)]
    X, Y = df[x].to_numpy(float), df[y].to_numpy(float)
    out = []
    for _ in range(B):
        i = np.concatenate([groups[g] for g in rng.integers(0, len(names), len(names))])
        a, b = X[i], Y[i]; m = (a > 0) & (b > 0)
        out.append((stats.spearmanr(a, b)[0], stats.pearsonr(a, b)[0],
                    np.polyfit(np.log10(a[m]), np.log10(b[m]), 1)[0]))
    q = np.percentile(np.array(out), [2.5, 97.5], axis=0)
    return dict(rho_lo=q[0, 0], rho_hi=q[1, 0], r_lo=q[0, 1], r_hi=q[1, 1],
                beta_boot_lo=q[0, 2], beta_boot_hi=q[1, 2])


def summary(df, label, B):
    x, y = df["loc"].to_numpy(float), df["volume"].to_numpy(float)
    ratio = y / x
    q1, med, q3 = np.percentile(ratio, [25, 50, 75])
    return dict(level=label, n=len(df), n_zero_volume=int((y == 0).sum()),
                spearman=stats.spearmanr(x, y)[0], pearson=stats.pearsonr(x, y)[0], **fit(x, y), **boot(df, B),
                ratio_mean=ratio.mean(), ratio_median=med, ratio_sd=ratio.std(ddof=1), ratio_cv=ratio.std(ddof=1) / ratio.mean(),
                ratio_q1=q1, ratio_q3=q3, ratio_iqr=q3 - q1, ratio_min=ratio.min(), ratio_max=ratio.max(),
                loc_mean=x.mean(), loc_median=np.median(x), loc_sd=x.std(ddof=1), loc_max=x.max(),
                vol_mean=y.mean(), vol_median=np.median(y), vol_sd=y.std(ddof=1), vol_max=y.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", action="store_true"); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--count", choices=["radon", "tokens"], default="radon"); ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out or ROOT / "results_v2" / a.count); out.mkdir(parents=True, exist_ok=True)

    def save(rows, name):
        d = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        d.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{d.round(4).to_string(index=False)}", flush=True)
        return d

    F, C, R = (load(k, a.parts) for k in ("files", "classes", "repo"))
    if a.count == "tokens":
        F["volume"], C["volume"] = F["tok_volume"], C["tok_volume"]
        print("measured units without token count (dropped):", int((F.status.isin(MEASURED) & F.volume.isna()).sum()),
              int((C.status.isin(MEASURED) & C.volume.isna()).sum()))
        F, C = (d[~(d.status.isin(MEASURED) & d.volume.isna())] for d in (F, C))
    n_cand = len(pd.read_csv(ROOT / "data/candidates.csv"))
    assert not R.full_name.duplicated().any() and not F.duplicated(["full_name", "file_path"]).any()

    M = F[F.status.isin(MEASURED) & (F["loc"] > 0)]
    cols = ["loc", "volume", "sloc", "lloc", "cc_total"]
    app_all = M.groupby("full_name", as_index=False)[cols].sum()
    app = app_all[app_all["loc"] >= MIN_LOC].copy()
    M = M[M.full_name.isin(app.full_name)]
    pkg = M.groupby(["full_name", "package"], as_index=False)[cols].sum()
    K = C[C.full_name.isin(app.full_name) & C.status.isin(MEASURED) & (C["loc"] > 0)]
    levels = [("Application", app), ("Package", pkg), ("File", M), ("Class", K)]

    # 1. selection of applications and measurement outcome of the files
    ok = R[R.status == "ok"]
    save([("candidates", n_cand), ("processed so far", len(R))]
         + [("repository " + s, n) for s, n in R.status.value_counts().items()]
         + [("ok, but no eligible Python file", int((ok.py_files_found == 0).sum())),
            ("measured, below 1,000 LOC", len(app_all) - len(app)), ("applications analysed", len(app))], "attrition")
    allf = F[F.full_name.isin(app.full_name)]
    save(allf.groupby("status").agg(files=("status", "size"), loc=("loc", "sum")).reset_index(), "file_status")

    # 2. main results
    save([summary(d, l, a.boot) for l, d in levels], "levels")
    app["stratum"] = pd.cut(app["loc"], [s[1] for s in STRATA] + [np.inf], right=False, labels=[s[0] for s in STRATA]).astype(str)
    app.to_csv(out / "applications.csv", index=False)
    save([summary(app[app.stratum == s[0]], s[0], a.boot) for s in STRATA if (app.stratum == s[0]).sum() > 9], "strata")

    # 3. normality, outliers
    rows, rob = [], []
    for l, d in levels:
        for v in ("loc", "volume"):
            for scale, z in (("raw", d[v].to_numpy(float)), ("log10, >0", np.log10(d.loc[d[v] > 0, v].to_numpy(float)))):
                t, f = ("Shapiro-Wilk", stats.shapiro) if len(z) <= 5000 else ("D'Agostino K2", stats.normaltest)
                s, p = f(z); rows.append(dict(level=l, variable=v, scale=scale, n=len(z), test=t, statistic=s, p=p))
        x, y = d["loc"].to_numpy(float), d["volume"].to_numpy(float)
        o = (np.abs(stats.zscore(np.log1p(x))) > Z) | (np.abs(stats.zscore(np.log1p(y))) > Z)
        r0, r1 = stats.spearmanr(x, y)[0], stats.spearmanr(x[~o], y[~o])[0]
        rob.append(dict(level=l, n=len(d), outliers=int(o.sum()), rho_all=r0, rho_trimmed=r1, change=r1 - r0))
    save(rows, "normality"); save(rob, "outliers")

    # 4. correlation inside single projects (>= 20 units)
    rows = []
    for l, d in levels[2:]:
        w = np.array([stats.spearmanr(g["loc"], g["volume"])[0] for _, g in d.groupby("full_name")
                      if len(g) >= 20 and g["loc"].nunique() > 1 and g["volume"].nunique() > 1])
        q = np.percentile(w, [5, 25, 50, 75, 95])
        rows.append(dict(level=l, projects=len(w), p5=q[0], q1=q[1], median=q[2], q3=q[3], p95=q[4]))
    save(rows, "within_project")

    # 5. what are the files without Halstead operators?
    z = M[M.volume == 0]
    save([("files with Volume 0", len(z)), ("share of files", len(z) / len(M)), ("share of LOC", z["loc"].sum() / M["loc"].sum()),
          ("  named __init__.py", int(z.file_path.str.endswith("__init__.py").sum())),
          ("  no source line at all (blank/comment/docstring only)", int((z.sloc == 0).sum())),
          ("  with classes or functions", int((z.n_blocks > 0).sum())), ("median LOC", z["loc"].median())], "zero_volume")

    # 6. sensitivity: does the result depend on a choice?
    rows = []
    def sens(what, l, x, y):
        rows.append(dict(check=what, level=l, n=len(x), spearman=stats.spearmanr(x, y)[0], pearson=stats.pearsonr(x, y)[0], beta=fit(np.asarray(x, float), np.asarray(y, float))["beta"]))
    for l, d in levels:
        sens("main", l, d["loc"], d.volume)
        nz = d[d.volume > 0]; sens("Volume > 0 only", l, nz["loc"], nz.volume)
        if l != "Class":
            for v in ("sloc", "lloc"):
                e = d[d[v] > 0]; sens(f"{v} instead of loc", l, e[v], e.volume)
    big = app[app["loc"] >= 5000]; sens("applications >= 5,000 LOC", "Application", big["loc"], big.volume)
    bad = allf[~allf.status.isin(MEASURED + ["empty"])].groupby("full_name").size()
    clean = app[app.full_name.map(bad).fillna(0) == 0]
    sens("only applications with every file measured", "Application", clean["loc"], clean.volume)
    sens("CC instead of LOC", "Application", app.cc_total, app.volume)
    sens("CC against LOC", "Application", app["loc"], app.cc_total)
    rk = app[["loc", "volume", "cc_total"]].rank().corr().to_numpy()
    part = (rk[0, 1] - rk[0, 2] * rk[1, 2]) / np.sqrt((1 - rk[0, 2] ** 2) * (1 - rk[1, 2] ** 2))
    rows.append(dict(check="LOC-Volume, CC held constant (partial Spearman)", level="Application", n=len(app), spearman=part))
    # files with >= 20 LOC and the same 11 counts are treated as copies; the first one is kept
    key = ["loc", "lloc", "sloc", "N1", "N2", "h1", "h2", "tok_N1", "tok_N2", "tok_h1", "tok_h2"]
    U = M[~((M["loc"] >= 20) & M.duplicated(key))]
    print("likely duplicate files removed for the check:", len(M) - len(U))
    ua = U.groupby("full_name", as_index=False)[cols].sum(); ua = ua[ua["loc"] >= MIN_LOC]
    sens("likely duplicate files removed", "File", U["loc"], U.volume); sens("likely duplicate files removed", "Application", ua["loc"], ua.volume)
    save(rows, "sensitivity")

    # 7. old against new
    old = pd.read_csv(ROOT / "data/metrics/repo_level_metrics.csv").drop_duplicates("full_name", keep="last")
    j = old[["full_name", "loc", "halstead_volume"]].merge(app_all[["full_name", "loc", "volume"]], on="full_name", suffixes=("_old", "_new"))
    j["loc_factor"] = j.loc_new / j.loc_old.replace(0, np.nan)
    j.to_csv(out / "old_vs_new_repos.csv", index=False)
    save([("repositories in both", len(j)), ("LOC identical", int((j.loc_old == j.loc_new).sum())),
          ("new LOC smaller", int((j.loc_new < j.loc_old).sum())), ("new LOC more than 10 % larger", int((j.loc_factor > 1.1).sum())),
          ("old < 1,000 LOC, now >= 1,000", int(((j.loc_old < 1000) & (j.loc_new >= 1000)).sum())),
          ("old >= 1,000 LOC, now < 1,000", int(((j.loc_old >= 1000) & (j.loc_new < 1000)).sum()))], "old_vs_new")


if __name__ == "__main__":
    main()
