# Halstead Volume vs LOC — Empirical Analysis Pipeline

**Tapasvi Mishra | Master Thesis 2026 | Schmalkalden University of Applied Sciences**

An empirical investigation of the relationship between Halstead Program Volume and Lines of Code in open-source Python projects, analysed at three levels of abstraction: file (class proxy), package, and application.

---

## Project Structure

```
thesis-pipeline/
├── src/
│   ├── collect.py      # GitHub API search → candidates.csv
│   ├── extract.py      # Parallel clone + radon metrics extraction
│   ├── analyze.py      # Statistical analysis + plots
│   └── utils.py        # Shared helpers (logging, HTTP, file deletion)
├── data/
│   ├── candidates.csv          # filtered repo pool (output of collect)
│   └── metrics/
│       ├── file_level_metrics.csv
│       ├── package_level_metrics.csv
│       ├── repo_level_metrics.csv
│       └── clone_failures.csv
├── results/                    # plots + CSV tables (output of analyze)
├── logs/                       # per-stage log files
├── notebooks/
│   └── exploration.ipynb       # pilot notebook (prototyping only)
├── config.py                   # all tunable parameters
├── run.py                      # single CLI entrypoint
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt

# Set your GitHub personal access token
# PowerShell:
$env:GITHUB_TOKEN = "ghp_your_token_here"
```

---

## Running the Pipeline

```bash
# Stage 1 — collect ~1200 candidate repos from GitHub
python run.py collect

# Stage 2 — clone + compute metrics (parallelized, resume-safe)
python run.py extract

# Stage 3 — statistical analysis + all plots
python run.py analyze

# Or run all three stages in sequence:
python run.py all
```

---

## Key Parameters (`config.py`)

| Parameter | Default | Description |
|---|---|---|
| `TARGET_REPOS` | 1000 | How many repos to process in extract |
| `N_WORKERS` | 4 | Parallel clone workers |
| `MIN_REPO_LOC` | 3000 | Skip repos smaller than this |
| `MIN_PYTHON_SHARE` | 0.50 | Repo must be ≥50% Python |
| `BOOTSTRAP_ITERATIONS` | 5000 | Bootstrap resamples for Pearson CI |

---

## Analysis Levels

| Level | Unit | Thesis term |
|---|---|---|
| File | Single `.py` file | Class-level proxy |
| Package | Top-level directory | Package level |
| Application | Full repository | Application level |

---

## Statistical Outputs

- Descriptive statistics (mean, median, std, min, max) at all three levels
- Normality tests (Shapiro-Wilk / D'Agostino K²)
- Pearson r with bootstrap 95% CI
- Spearman ρ (primary statistic when normality is rejected)
- Power-law exponent β via log-log OLS
- Outlier identification + robustness check
- Vol/LOC ratio distribution analysis
- All results saved as CSV tables + PNG plots in `results/`
