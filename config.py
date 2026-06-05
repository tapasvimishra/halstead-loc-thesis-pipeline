# =============================================================================
# config.py — All tunable parameters in one place
# Tapasvi Mishra | Master Thesis 2026
# =============================================================================

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
DATA_DIR     = BASE_DIR / "data"
METRICS_DIR  = DATA_DIR / "metrics"
RESULTS_DIR  = BASE_DIR / "results"
WORK_DIR     = BASE_DIR / "repos_work"       # temp clone directory
LOG_DIR      = BASE_DIR / "logs"

CANDIDATES_CSV       = DATA_DIR / "candidates.csv"
FILE_METRICS_CSV     = METRICS_DIR / "file_level_metrics.csv"
PACKAGE_METRICS_CSV  = METRICS_DIR / "package_level_metrics.csv"
REPO_METRICS_CSV     = METRICS_DIR / "repo_level_metrics.csv"
CLONE_FAILURES_CSV   = METRICS_DIR / "clone_failures.csv"

# ── GitHub API ────────────────────────────────────────────────────────────────
GITHUB_API_BASE  = "https://api.github.com"
LANGUAGE         = "Python"
PUSHED_SINCE     = "2022-01-01"        # only recently active repos

# Star buckets — avoids the GitHub 1000-result search cap
# Each bucket fetches up to MAX_PER_BUCKET repos independently
STAR_BUCKETS = [
    (20,    50),
    (51,    100),
    (101,   200),
    (201,   500),
    (501,   2_000),
    (2_001, 500_000),
]
MAX_PER_BUCKET = 200   # increase to 200 to collect ~1,200 candidates total

# ── Candidate filtering ───────────────────────────────────────────────────────
MIN_PYTHON_SHARE = 0.50     # repo must be ≥ 50% Python by byte count
MIN_SIZE_KB      = 200      # avoid trivially small repos (~0.2 MB)
MAX_SIZE_KB      = 200_000  # avoid monorepos / huge binary repos (~200 MB)

# ── Extraction ────────────────────────────────────────────────────────────────
TARGET_REPOS     = 1_000    # how many candidates to process
MIN_REPO_LOC     = 1_000    # repos below this are excluded from analysis
N_WORKERS        = 8        # parallel clone/analyze workers (ThreadPoolExecutor)
CHECKPOINT_EVERY = 10       # flush CSVs every N repos

# Directories to skip inside each repo (no test/doc/venv code)
SKIP_DIRS = {
    ".git", ".github", "venv", ".venv", "env", "__pycache__",
    "site-packages", "dist-packages",
    "build", "dist", ".tox",
    "docs", "doc",
    "tests", "test",
    "examples", "example",
    "notebooks", "notebook",
}

# ── Analysis ──────────────────────────────────────────────────────────────────
BOOTSTRAP_ITERATIONS = 5_000   # bootstrap resamples for Pearson CI
RANDOM_SEED          = 42
OUTLIER_Z_THRESHOLD  = 3.0     # z-score cutoff for outlier flagging
ALPHA                = 0.05    # significance level
