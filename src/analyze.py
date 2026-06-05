# =============================================================================
# src/analyze.py — Full statistical analysis: correlations, plots, robustness
#
# Covers all thesis-required analyses including the gaps identified:
#   1. Descriptive statistics at all three levels
#   2. Normality tests (Shapiro-Wilk) → decides primary statistic
#   3. Pearson r + bootstrap 95% CI
#   4. Spearman ρ (primary if normality fails)
#   5. Power-law exponent β via log-log OLS
#   6. Outlier identification + robustness check (with vs. without outliers)
#   7. Vol/LOC ratio distribution analysis
#   8. Cross-level β comparison
#   9. All plots saved to results/
# =============================================================================

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless — safe for server/office overnight run
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats

from config import (
    FILE_METRICS_CSV, PACKAGE_METRICS_CSV, REPO_METRICS_CSV,
    RESULTS_DIR, LOG_DIR,
    BOOTSTRAP_ITERATIONS, RANDOM_SEED, OUTLIER_Z_THRESHOLD, ALPHA,
    MIN_REPO_LOC,
)
from src.utils import setup_logging

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    repo_df = pd.read_csv(REPO_METRICS_CSV)
    # Filter by LOC directly so the threshold in config.py always applies,
    # regardless of what status was stamped during extraction.
    repo_ok = repo_df[repo_df["loc"].astype(float) >= MIN_REPO_LOC].copy()

    # Keep only file- and package-level rows for repos that passed the filter
    ok_names = set(repo_ok["full_name"])
    pkg_df   = pd.read_csv(PACKAGE_METRICS_CSV)
    file_df  = pd.read_csv(FILE_METRICS_CSV)
    pkg_df   = pkg_df[pkg_df["full_name"].isin(ok_names)]
    file_df  = file_df[file_df["full_name"].isin(ok_names)]

    log.info("Loaded data — repo(ok, LOC>=%d): %d  package: %d  file: %d",
             MIN_REPO_LOC, len(repo_ok), len(pkg_df), len(file_df))
    return repo_ok, pkg_df, file_df


# ── Statistical helpers ───────────────────────────────────────────────────────

def _clean(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return clean (x=LOC, y=Volume) arrays, finite and x>0."""
    x = df["loc"].values.astype(float)
    y = df["halstead_volume"].values.astype(float)
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0)
    return x[mask], y[mask]


def _bootstrap_pearson(x: np.ndarray, y: np.ndarray,
                        n_iter: int = BOOTSTRAP_ITERATIONS,
                        seed: int = RANDOM_SEED) -> tuple[float, float]:
    """Return (ci_lo, ci_hi) for Pearson r via percentile bootstrap."""
    rng = np.random.default_rng(seed)
    boot = []
    n = len(x)
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        boot.append(stats.pearsonr(x[idx], y[idx])[0])
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _power_law(x: np.ndarray, y: np.ndarray) -> dict:
    """OLS on log10-transformed data → power-law exponent β."""
    mask = (x > 0) & (y > 0)
    lx, ly = np.log10(x[mask]), np.log10(y[mask])
    slope, intercept, r, p, se = stats.linregress(lx, ly)
    return {
        "beta":      round(slope, 4),
        "alpha":     round(intercept, 4),
        "r2_loglog": round(r**2, 4),
        "p_loglog":  p,
        "se_beta":   round(se, 4),
        "ci_lo":     round(slope - 1.96 * se, 4),
        "ci_hi":     round(slope + 1.96 * se, 4),
    }


def _flag_outliers(x: np.ndarray, y: np.ndarray,
                   z_thresh: float = OUTLIER_Z_THRESHOLD) -> np.ndarray:
    """Return boolean mask — True = outlier in either x or y (by z-score)."""
    zx = np.abs(stats.zscore(np.log1p(x)))   # log before z-score (skewed)
    zy = np.abs(stats.zscore(np.log1p(y)))
    return (zx > z_thresh) | (zy > z_thresh)


# ── Analysis sections ─────────────────────────────────────────────────────────

def _descriptive(repo_ok, pkg_df, file_df) -> pd.DataFrame:
    log.info("--- Descriptive Statistics ---")
    rows = []
    for df, label in [
        (repo_ok, "Application"),
        (pkg_df,  "Package"),
        (file_df, "File (class proxy)"),
    ]:
        x, y = _clean(df)
        ratio = y / x
        rows.append({
            "Level":          label,
            "n":              len(x),
            "LOC mean":       round(x.mean(), 1),
            "LOC median":     round(np.median(x), 1),
            "LOC std":        round(x.std(), 1),
            "Vol mean":       round(y.mean(), 1),
            "Vol median":     round(np.median(y), 1),
            "Vol std":        round(y.std(), 1),
            "Ratio median":   round(np.median(ratio), 3),
            "Ratio std":      round(ratio.std(), 3),
            "Ratio min":      round(ratio.min(), 3),
            "Ratio max":      round(ratio.max(), 3),
        })
    result = pd.DataFrame(rows)
    log.info("\n%s", result.to_string(index=False))
    return result


def _normality(repo_ok, pkg_df, file_df) -> pd.DataFrame:
    """
    Shapiro-Wilk test on LOC and Volume at each level.
    If p < ALPHA → data is not normally distributed → Spearman ρ is primary.
    Shapiro-Wilk is only valid for n ≤ 5000; use D'Agostino for larger.
    """
    log.info("--- Normality Tests (Shapiro-Wilk / D'Agostino) ---")
    rows = []
    for df, label in [
        (repo_ok, "Application"),
        (pkg_df,  "Package"),
        (file_df, "File"),
    ]:
        x, y = _clean(df)
        n = len(x)
        test_name = "Shapiro-Wilk" if n <= 5_000 else "D'Agostino K²"

        if n <= 5_000:
            stat_x, p_x = stats.shapiro(x)
            stat_y, p_y = stats.shapiro(y)
        else:
            stat_x, p_x = stats.normaltest(x)
            stat_y, p_y = stats.normaltest(y)

        rows.append({
            "Level":    label,
            "n":        n,
            "Test":     test_name,
            "LOC stat": round(stat_x, 4),
            "LOC p":    f"{p_x:.3e}",
            "Vol stat": round(stat_y, 4),
            "Vol p":    f"{p_y:.3e}",
            "Normal?":  "Yes" if (p_x > ALPHA and p_y > ALPHA) else "No",
        })

    result = pd.DataFrame(rows)
    log.info("\n%s", result.to_string(index=False))
    log.info("→ If 'Normal? = No', Spearman ρ is the primary statistic.")
    return result


def _correlations(repo_ok, pkg_df, file_df) -> pd.DataFrame:
    log.info("--- Correlation Analysis ---")
    rows = []
    for df, label in [
        (repo_ok, "Application"),
        (pkg_df,  "Package"),
        (file_df, "File (class proxy)"),
    ]:
        x, y = _clean(df)
        n = len(x)

        r_p,  p_p  = stats.pearsonr(x, y)
        r_s,  p_s  = stats.spearmanr(x, y)
        ci_lo, ci_hi = _bootstrap_pearson(x, y)
        pl = _power_law(x, y)

        rows.append({
            "Level":       label,
            "n":           n,
            "Pearson r":   round(r_p, 4),
            "Pearson p":   f"{p_p:.2e}",
            "95% CI":      f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "Spearman ρ":  round(r_s, 4),
            "Spearman p":  f"{p_s:.2e}",
            "β (power)":   pl["beta"],
            "β CI":        f"[{pl['ci_lo']}, {pl['ci_hi']}]",
            "R² log-log":  pl["r2_loglog"],
        })

    result = pd.DataFrame(rows)
    log.info("\n%s", result.to_string(index=False))
    return result


def _outlier_robustness(repo_ok, pkg_df, file_df) -> pd.DataFrame:
    """
    Compute Spearman ρ with all data vs. with outliers removed.
    Answers: 'Does the correlation collapse without extreme repos?'
    """
    log.info("--- Outlier Robustness Check ---")
    rows = []
    for df, label in [
        (repo_ok, "Application"),
        (pkg_df,  "Package"),
        (file_df, "File"),
    ]:
        x, y = _clean(df)
        outlier_mask = _flag_outliers(x, y)
        n_out = outlier_mask.sum()

        r_all,  _ = stats.spearmanr(x, y)
        r_trim, _ = stats.spearmanr(x[~outlier_mask], y[~outlier_mask])

        rows.append({
            "Level":          label,
            "n_total":        len(x),
            "n_outliers":     int(n_out),
            "ρ (all)":        round(r_all, 4),
            "ρ (no outliers)": round(r_trim, 4),
            "Δρ":             round(abs(r_all - r_trim), 4),
            "Stable?":        "Yes" if abs(r_all - r_trim) < 0.05 else "No",
        })

    result = pd.DataFrame(rows)
    log.info("\n%s", result.to_string(index=False))
    return result


def _ratio_analysis(repo_ok, pkg_df, file_df) -> pd.DataFrame:
    """Vol/LOC ratio statistics — the core thesis argument."""
    log.info("--- Vol/LOC Ratio Analysis ---")
    rows = []
    for df, label in [
        (repo_ok, "Application"),
        (pkg_df,  "Package"),
        (file_df, "File"),
    ]:
        x, y = _clean(df)
        ratio = y / x
        rows.append({
            "Level":  label,
            "n":      len(ratio),
            "mean":   round(ratio.mean(), 3),
            "median": round(np.median(ratio), 3),
            "std":    round(ratio.std(), 3),
            "Q1":     round(np.percentile(ratio, 25), 3),
            "Q3":     round(np.percentile(ratio, 75), 3),
            "IQR":    round(np.percentile(ratio, 75) - np.percentile(ratio, 25), 3),
            "min":    round(ratio.min(), 3),
            "max":    round(ratio.max(), 3),
            "range_factor": round(ratio.max() / ratio.min(), 1),
        })

    result = pd.DataFrame(rows)
    log.info("\n%s", result.to_string(index=False))
    return result


# ── Stratified analysis by project size ───────────────────────────────────────

# Strata defined at application (repo) level
STRATA = [
    ("Small",  1_000,   5_000),   # small libraries, tools, scripts
    ("Medium", 5_000,  50_000),   # mid-size applications
    ("Large",  50_000, 999_999_999),  # large systems
]
STRATA_COLORS = {
    "Small":  "#8B5CF6",   # purple
    "Medium": "#F59E0B",   # amber
    "Large":  "#10B981",   # emerald
}


def _assign_strata(repo_ok: pd.DataFrame) -> pd.DataFrame:
    """Return repo_ok with a new 'stratum' column."""
    df = repo_ok.copy()
    df["stratum"] = "Other"
    for name, lo, hi in STRATA:
        mask = (df["loc"].astype(float) >= lo) & (df["loc"].astype(float) < hi)
        df.loc[mask, "stratum"] = name
    return df


def _stratified_analysis(repo_ok: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Pearson r, Spearman ρ, β and Vol/LOC ratio stats per stratum.
    This tests whether the LOC–Volume relationship is stable across
    small / medium / large projects — a key thesis question.
    """
    log.info("--- Stratified Analysis by Project Size ---")
    df = _assign_strata(repo_ok)
    rows = []

    for name, lo, hi in STRATA:
        sub = df[df["stratum"] == name]
        if len(sub) < 5:
            log.warning("Stratum '%s' has only %d repos — skipping", name, len(sub))
            continue

        x, y = _clean(sub)
        n = len(x)

        r_p, p_p = stats.pearsonr(x, y)
        r_s, p_s = stats.spearmanr(x, y)
        pl        = _power_law(x, y)
        ratio     = y / x

        rows.append({
            "Stratum":       name,
            "LOC range":     f"{lo:,} – {hi:,}" if hi < 999_999_999 else f"≥ {lo:,}",
            "n":             n,
            "Pearson r":     round(r_p, 4),
            "Pearson p":     f"{p_p:.2e}",
            "Spearman ρ":    round(r_s, 4),
            "Spearman p":    f"{p_s:.2e}",
            "β":             pl["beta"],
            "β CI":          f"[{pl['ci_lo']}, {pl['ci_hi']}]",
            "R² log-log":    pl["r2_loglog"],
            "Ratio median":  round(float(np.median(ratio)), 3),
            "Ratio IQR":     round(float(np.percentile(ratio, 75) - np.percentile(ratio, 25)), 3),
        })

    result = pd.DataFrame(rows)
    log.info("\n%s", result.to_string(index=False))
    log.info(
        "→ If β is consistent across strata, complexity scales universally with LOC.\n"
        "  If β differs, large/small projects have structurally different complexity densities."
    )
    return result


def _plot_stratified_scatter(repo_ok: pd.DataFrame):
    """Log-log scatter, one panel per stratum, β annotated per panel."""
    df = _assign_strata(repo_ok)
    valid_strata = [(n, lo, hi) for n, lo, hi in STRATA
                    if (df["stratum"] == n).sum() >= 5]
    if not valid_strata:
        log.warning("Not enough data for stratified scatter — skipping")
        return

    ncols = len(valid_strata)
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5))
    if ncols == 1:
        axes = [axes]
    fig.suptitle("LOC vs Halstead Volume by Project Size (log-log scale)", fontsize=13)

    for ax, (name, lo, hi) in zip(axes, valid_strata):
        sub = df[df["stratum"] == name]
        x, y = _clean(sub)
        mask = (x > 0) & (y > 0)
        lx, ly = np.log10(x[mask]), np.log10(y[mask])
        color = STRATA_COLORS[name]

        r_s, _ = stats.spearmanr(x, y)
        pl      = _power_law(x, y)

        ax.scatter(lx, ly, alpha=0.45, s=14, color=color, edgecolors="none")
        m, b = np.polyfit(lx, ly, 1)
        xl = np.linspace(lx.min(), lx.max(), 300)
        ax.plot(xl, m * xl + b, "k--", lw=1.4, label=f"β={m:.3f}")

        label = f"{name} ({lo:,}–{hi:,} LOC)" if hi < 999_999_999 else f"{name} (≥{lo:,} LOC)"
        ax.set_title(
            f"{label}\nn={len(x)}  Spearman ρ={r_s:.3f}\n"
            f"β={pl['beta']}  95% CI [{pl['ci_lo']}, {pl['ci_hi']}]",
            fontsize=9.5,
        )
        ax.set_xlabel("log₁₀(LOC)", fontsize=10)
        ax.set_ylabel("log₁₀(Halstead Volume)", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out = RESULTS_DIR / "stratified_scatter.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out)


def _plot_stratified_comparison(strat_df: pd.DataFrame):
    """Grouped bar chart comparing β and Spearman ρ across strata."""
    if strat_df.empty:
        log.warning("Stratified results empty — skipping comparison plot")
        return

    strata_names = strat_df["Stratum"].tolist()
    betas   = strat_df["β"].tolist()
    rhos    = strat_df["Spearman ρ"].tolist()
    colors  = [STRATA_COLORS.get(n, "#999999") for n in strata_names]

    x = np.arange(len(strata_names))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Stratified Comparison: Power-Law Exponent β and Spearman ρ", fontsize=13)

    bars1 = ax1.bar(x, betas, width, color=colors, edgecolor="white")
    ax1.axhline(1.0, color="black", lw=1.2, ls="--", label="β = 1 (linear)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(strata_names, fontsize=11)
    ax1.set_ylabel("β (power-law exponent)", fontsize=11)
    ax1.set_title("Power-Law Exponent β per Stratum", fontsize=11)
    ax1.set_ylim(0, max(betas) * 1.3 if betas else 2)
    for bar, val in zip(bars1, betas):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    ax1.legend(fontsize=9)
    ax1.grid(True, axis="y", alpha=0.25)

    bars2 = ax2.bar(x, rhos, width, color=colors, edgecolor="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(strata_names, fontsize=11)
    ax2.set_ylabel("Spearman ρ", fontsize=11)
    ax2.set_title("Spearman ρ per Stratum", fontsize=11)
    ax2.set_ylim(0, 1.1)
    for bar, val in zip(bars2, rhos):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    ax2.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    out = RESULTS_DIR / "stratified_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out)


# ── Plots ─────────────────────────────────────────────────────────────────────

LEVEL_COLORS = {
    "Application": "#2563EB",
    "Package":     "#16A34A",
    "File":        "#DC2626",
}


def _plot_scatter_linear(repo_ok, pkg_df, file_df, n_repo: int, n_pkg: int, n_file: int):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("LOC vs Halstead Volume — Linear Scale", fontsize=14)

    for ax, (df, label, color) in zip(axes, [
        (repo_ok, f"Application (n={n_repo})", LEVEL_COLORS["Application"]),
        (pkg_df,  f"Package (n={n_pkg})",      LEVEL_COLORS["Package"]),
        (file_df, f"File / class proxy (n={n_file})", LEVEL_COLORS["File"]),
    ]):
        x, y = _clean(df)
        r_p, _ = stats.pearsonr(x, y)
        r_s, _ = stats.spearmanr(x, y)

        ax.scatter(x, y, alpha=0.45, s=12, color=color, edgecolors="none")
        m, b = np.polyfit(x, y, 1)
        xl = np.linspace(x.min(), x.max(), 300)
        ax.plot(xl, m * xl + b, "k--", linewidth=1.4, label="OLS fit")
        ax.set_xlabel("LOC", fontsize=11)
        ax.set_ylabel("Halstead Volume", fontsize=11)
        ax.set_title(f"{label}\nPearson r={r_p:.3f}  Spearman ρ={r_s:.3f}", fontsize=10)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos: f"{int(v):,}"))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos: f"{int(v):,}"))
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out = RESULTS_DIR / "scatter_linear.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out)


def _plot_scatter_loglog(repo_ok, pkg_df, file_df, n_repo: int, n_pkg: int, n_file: int):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("log(LOC) vs log(Halstead Volume) — Power-Law Fit", fontsize=14)

    for ax, (df, label, color) in zip(axes, [
        (repo_ok, f"Application (n={n_repo})", LEVEL_COLORS["Application"]),
        (pkg_df,  f"Package (n={n_pkg})",      LEVEL_COLORS["Package"]),
        (file_df, f"File / class proxy (n={n_file})", LEVEL_COLORS["File"]),
    ]):
        x, y = _clean(df)
        mask = (x > 0) & (y > 0)
        lx, ly = np.log10(x[mask]), np.log10(y[mask])

        r_p, _ = stats.pearsonr(lx, ly)
        r_s, _ = stats.spearmanr(x, y)
        pl     = _power_law(x, y)

        ax.scatter(lx, ly, alpha=0.40, s=10, color=color, edgecolors="none")
        m, b = np.polyfit(lx, ly, 1)
        xl = np.linspace(lx.min(), lx.max(), 300)
        ax.plot(xl, m * xl + b, "k--", linewidth=1.4, label=f"β={m:.3f}")
        ax.set_xlabel("log₁₀(LOC)", fontsize=11)
        ax.set_ylabel("log₁₀(Halstead Volume)", fontsize=11)
        ax.set_title(
            f"{label}\nlog-Pearson r={r_p:.3f}  Spearman ρ={r_s:.3f}\n"
            f"β={pl['beta']}  95% CI [{pl['ci_lo']}, {pl['ci_hi']}]",
            fontsize=9.5,
        )
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out = RESULTS_DIR / "scatter_loglog.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out)


def _plot_ratio_distribution(repo_ok, pkg_df, file_df,
                             n_repo: int, n_pkg: int, n_file: int):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    fig.suptitle("Halstead Volume / LOC Ratio Distribution", fontsize=13)

    for ax, (df, label, color) in zip(axes, [
        (repo_ok, f"Application (n={n_repo})", LEVEL_COLORS["Application"]),
        (pkg_df,  f"Package (n={n_pkg})",      LEVEL_COLORS["Package"]),
        (file_df, f"File / class proxy (n={n_file})", LEVEL_COLORS["File"]),
    ]):
        x, y = _clean(df)
        ratio = y / x
        p99   = np.percentile(ratio, 99)
        rc    = ratio[ratio <= p99]

        ax.hist(rc, bins=60, color=color, edgecolor="white",
                linewidth=0.3, alpha=0.85)
        ax.axvline(np.median(ratio), color="black",  lw=1.5, ls="--",
                   label=f"median={np.median(ratio):.2f}")
        ax.axvline(ratio.mean(),     color="orange", lw=1.2, ls=":",
                   label=f"mean={ratio.mean():.2f}")
        ax.set_xlabel("Volume / LOC", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_title(
            f"{label}\nstd={ratio.std():.2f}  "
            f"IQR=[{np.percentile(ratio,.25):.2f}, {np.percentile(ratio,.75):.2f}]",
            fontsize=9.5,
        )
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.20)

    plt.tight_layout()
    out = RESULTS_DIR / "ratio_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out)


def _plot_outlier_highlight(repo_ok):
    """Scatter with outliers highlighted — for the thesis figure."""
    x, y = _clean(repo_ok)
    outlier_mask = _flag_outliers(x, y)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x[~outlier_mask], y[~outlier_mask],
               alpha=0.6, s=30, color=LEVEL_COLORS["Application"],
               label="Normal", edgecolors="none")
    ax.scatter(x[outlier_mask], y[outlier_mask],
               alpha=0.9, s=60, color="#EF4444",
               label=f"Outlier (|z|>{OUTLIER_Z_THRESHOLD})", edgecolors="black", linewidths=0.5)

    # Label outlier repos
    repos = repo_ok.copy()
    repos["_x"] = repos["loc"].values.astype(float)
    repos["_y"] = repos["halstead_volume"].values.astype(float)
    mask2 = np.isfinite(repos["_x"]) & np.isfinite(repos["_y"]) & (repos["_x"] > 0)
    repos = repos[mask2]
    out_mask = _flag_outliers(repos["_x"].values, repos["_y"].values)
    for _, row in repos[out_mask].iterrows():
        short = row["full_name"].split("/")[1]
        ax.annotate(short, (row["_x"], row["_y"]),
                    fontsize=7, alpha=0.8,
                    xytext=(5, 5), textcoords="offset points")

    m, b = np.polyfit(x, y, 1)
    xl = np.linspace(x.min(), x.max(), 300)
    ax.plot(xl, m * xl + b, "k--", lw=1.4, label="OLS (all data)")
    ax.set_xlabel("LOC", fontsize=12)
    ax.set_ylabel("Halstead Volume", fontsize=12)
    ax.set_title("Application-Level: Outlier Identification", fontsize=12)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos: f"{int(v):,}"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos: f"{int(v):,}"))
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()

    out = RESULTS_DIR / "outlier_highlight.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out)


def _plot_ratio_by_repo(repo_ok):
    """Horizontal bar chart: Vol/LOC ratio per repo, sorted."""
    x, y = _clean(repo_ok)
    repos = repo_ok.copy()
    repos = repos[repos["loc"] > 0].copy()
    repos["ratio"] = repos["halstead_volume"] / repos["loc"]
    repos = repos.sort_values("ratio", ascending=True)

    short_names = repos["full_name"].str.split("/").str[1]
    colors = [
        "#EF4444" if r > 3.5 else
        "#F97316" if r > 2.5 else
        "#3B82F6" if r > 1.5 else
        "#6B7280"
        for r in repos["ratio"]
    ]

    fig, ax = plt.subplots(figsize=(10, max(6, len(repos) * 0.28)))
    bars = ax.barh(short_names, repos["ratio"], color=colors, edgecolor="white")
    ax.axvline(repos["ratio"].median(), color="black", lw=1.5, ls="--",
               label=f"Median={repos['ratio'].median():.2f}")
    ax.set_xlabel("Halstead Volume / LOC", fontsize=11)
    ax.set_title("Vol/LOC Ratio per Repository\n(red=high complexity density, grey=low)",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, axis="x", alpha=0.25)
    plt.tight_layout()

    out = RESULTS_DIR / "ratio_per_repo.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out)


# ── Save all tables ───────────────────────────────────────────────────────────

def _save_tables(desc, norm, corr, robust, ratio, strat):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    desc.to_csv(RESULTS_DIR / "descriptive_stats.csv", index=False)
    norm.to_csv(RESULTS_DIR / "normality_tests.csv", index=False)
    corr.to_csv(RESULTS_DIR / "correlations.csv", index=False)
    robust.to_csv(RESULTS_DIR / "outlier_robustness.csv", index=False)
    ratio.to_csv(RESULTS_DIR / "ratio_analysis.csv", index=False)
    if not strat.empty:
        strat.to_csv(RESULTS_DIR / "stratified_analysis.csv", index=False)
    log.info("All result tables saved to %s", RESULTS_DIR)


# ── Main entry point ──────────────────────────────────────────────────────────

def run():
    setup_logging(LOG_DIR / "analyze.log")
    log.info("=" * 70)
    log.info("Analysis started")

    for path in [REPO_METRICS_CSV, FILE_METRICS_CSV, PACKAGE_METRICS_CSV]:
        if not path.exists():
            log.error("Missing data file: %s — run 'extract' first.", path)
            return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    repo_ok, pkg_df, file_df = _load_data()
    n_repo = len(repo_ok)
    n_pkg  = len(pkg_df)
    n_file = len(file_df)

    # ── Statistical analyses ──────────────────────────────────────────────────
    desc   = _descriptive(repo_ok, pkg_df, file_df)
    norm   = _normality(repo_ok, pkg_df, file_df)
    corr   = _correlations(repo_ok, pkg_df, file_df)
    robust = _outlier_robustness(repo_ok, pkg_df, file_df)
    ratio  = _ratio_analysis(repo_ok, pkg_df, file_df)
    strat  = _stratified_analysis(repo_ok)
    _save_tables(desc, norm, corr, robust, ratio, strat)

    # ── Plots ─────────────────────────────────────────────────────────────────
    _plot_scatter_linear(repo_ok, pkg_df, file_df, n_repo, n_pkg, n_file)
    _plot_scatter_loglog(repo_ok, pkg_df, file_df, n_repo, n_pkg, n_file)
    _plot_ratio_distribution(repo_ok, pkg_df, file_df, n_repo, n_pkg, n_file)
    _plot_outlier_highlight(repo_ok)
    _plot_ratio_by_repo(repo_ok)
    _plot_stratified_scatter(repo_ok)
    _plot_stratified_comparison(strat)

    log.info("=" * 70)
    log.info("Analysis complete — all outputs in %s", RESULTS_DIR)
