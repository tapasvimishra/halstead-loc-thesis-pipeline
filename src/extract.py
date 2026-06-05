# =============================================================================
# src/extract.py — Clone repos + compute LOC & Halstead Volume (parallelized)
#
# Features:
#   • ThreadPoolExecutor (N_WORKERS) — I/O-bound cloning benefits greatly
#   • Resume-safe  — already-processed repos are skipped on restart
#   • Checkpoint   — CSVs flushed every CHECKPOINT_EVERY repos
#   • Full logging — check logs/extract.log the next morning
#   • Windows-safe cleanup via safe_rmtree
# =============================================================================

import os
import time
import logging
import subprocess
import threading
import warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed, Future, TimeoutError as FutureTimeout

import pandas as pd
from tqdm import tqdm
from radon.metrics import h_visit
from radon.raw import analyze

warnings.filterwarnings("ignore", category=SyntaxWarning)

from config import (
    CANDIDATES_CSV, FILE_METRICS_CSV, PACKAGE_METRICS_CSV,
    REPO_METRICS_CSV, CLONE_FAILURES_CSV,
    WORK_DIR, LOG_DIR, METRICS_DIR,
    TARGET_REPOS, MIN_REPO_LOC, N_WORKERS, CHECKPOINT_EVERY, SKIP_DIRS,
)
from src.utils import setup_logging, safe_rmtree

log = logging.getLogger(__name__)

# Thread-safe lock for shared result lists
_lock = threading.Lock()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _h_visit_safe(code: str, timeout: float = 5.0) -> float:
    """
    Run radon h_visit() with a hard per-file timeout.
    h_visit() can hang indefinitely on certain complex Python expressions.
    Submits to a throwaway single-thread pool; returns 0.0 on timeout/error.
    """
    pool = ThreadPoolExecutor(max_workers=1)
    fut  = pool.submit(h_visit, code)
    pool.shutdown(wait=False)   # don't block if the thread hangs
    try:
        return float(fut.result(timeout=timeout).total.volume)
    except (FutureTimeout, Exception):
        return 0.0


def _get_package(repo_dir: Path, py_file: Path) -> str:
    """
    Package = top-level directory under repo root.
    Files directly in root → 'root'.
    This is the package-level aggregation unit.
    """
    rel = py_file.relative_to(repo_dir)
    return rel.parts[0] if len(rel.parts) > 1 else "root"


def _already_processed() -> set[str]:
    """Return set of full_names already present in the repo metrics CSV."""
    if REPO_METRICS_CSV.exists():
        try:
            df = pd.read_csv(REPO_METRICS_CSV, usecols=["full_name"])
            return set(df["full_name"].tolist())
        except Exception:
            return set()
    return set()


def _flush(file_rows: list, repo_rows: list, fail_rows: list):
    """Write current in-memory rows to CSV files (append-safe)."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    def _save(rows, path, extra_cols=None):
        if not rows:
            return
        df = pd.DataFrame(rows)
        if extra_cols:
            for col in extra_cols:
                if col not in df.columns:
                    df[col] = None
        header = not path.exists()
        df.to_csv(path, mode="a", index=False, header=header)

    _save(file_rows, FILE_METRICS_CSV)
    _save(repo_rows, REPO_METRICS_CSV)
    _save(fail_rows, CLONE_FAILURES_CSV)

    # Package-level: re-aggregate from the full file metrics CSV
    if FILE_METRICS_CSV.exists():
        try:
            file_df = pd.read_csv(FILE_METRICS_CSV)
            pkg_df = (
                file_df
                .groupby(["full_name", "package"], as_index=False)[
                    ["loc", "halstead_volume"]
                ]
                .sum()
            )
            pkg_df.to_csv(PACKAGE_METRICS_CSV, index=False)
        except Exception as exc:
            log.warning("Package aggregation failed: %s", exc)


# ── Per-repo processing (runs inside a worker thread) ─────────────────────────

def _process_repo(row: dict) -> tuple[list, dict | None, dict | None]:
    """
    Clone one repo, compute metrics, clean up.
    Returns (file_rows, repo_row_or_None, fail_row_or_None).
    """
    repo_name = row["full_name"]
    clone_url = row["clone_url"]
    repo_dir  = WORK_DIR / repo_name.replace("/", "__")

    file_rows = []

    # Clean any stale clone
    if repo_dir.exists():
        safe_rmtree(repo_dir)

    # Shallow clone — 90 second hard timeout.
    # Repos with large binary/model files can hang for 20+ minutes otherwise.
    # On Windows, TimeoutExpired must be caught explicitly and the process
    # killed manually — Python's timeout= alone does not kill the subprocess.
    clone_proc = subprocess.Popen(
        ["git", "clone", "--depth", "1", clone_url, str(repo_dir)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        _, stderr_bytes = clone_proc.communicate(timeout=90)
        returncode = clone_proc.returncode
        stderr_text = stderr_bytes.decode("utf-8", errors="ignore")
    except subprocess.TimeoutExpired:
        clone_proc.kill()
        clone_proc.communicate()   # drain pipes after kill
        if repo_dir.exists():
            safe_rmtree(repo_dir)
        log.warning("Clone timeout (>90s): %s", repo_name)
        fail_row = {
            "full_name":   repo_name,
            "status":      "clone_timeout",
            "clone_error": "timeout after 90s",
            "stars":       row.get("stars"),
            "size_kb":     row.get("size_kb"),
        }
        return file_rows, None, fail_row

    if returncode != 0:
        log.warning("Clone failed: %s | %s", repo_name, stderr_text[:200])
        fail_row = {
            "full_name":   repo_name,
            "status":      "clone_failed",
            "clone_error": stderr_text[:300],
            "stars":       row.get("stars"),
            "size_kb":     row.get("size_kb"),
        }
        return file_rows, None, fail_row

    repo_loc = 0
    repo_vol = 0.0
    py_count = 0

    # Hard cap on total radon analysis time per repo.
    # h_visit() can hang indefinitely on certain complex Python files.
    # After MAX_ANALYSIS_SECONDS we save whatever was computed and move on.
    MAX_ANALYSIS_SECONDS = 120
    analysis_start = time.time()

    for py_file in repo_dir.rglob("*.py"):
        # Bail out if this repo's analysis is taking too long
        if time.time() - analysis_start > MAX_ANALYSIS_SECONDS:
            log.warning("Analysis time cap hit for %s — saving %d files so far",
                        repo_name, py_count)
            break

        # Skip unwanted directories — use RELATIVE path parts only.
        # Using py_file.parts (absolute) would match ".venv" from the
        # project's own parent directory and skip every file.
        rel_parts = py_file.relative_to(repo_dir).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        try:
            code = py_file.read_text(encoding="utf-8", errors="ignore")
            raw  = analyze(code)
            loc  = int(raw.loc)
            if loc == 0:
                continue

            vol = _h_visit_safe(code)   # 5s per-file timeout

            package  = _get_package(repo_dir, py_file)
            rel_path = str(py_file.relative_to(repo_dir))

            file_rows.append({
                "full_name":       repo_name,
                "package":         package,
                "file_path":       rel_path,
                "loc":             loc,
                "halstead_volume": vol,
            })
            repo_loc += loc
            repo_vol += vol
            py_count += 1

        except Exception as exc:
            log.debug("Skipped %s: %s", py_file, exc)
            continue

    status = "ok" if repo_loc >= MIN_REPO_LOC else "skipped_low_loc"

    repo_row = {
        "full_name":       repo_name,
        "status":          status,
        "loc":             repo_loc,
        "halstead_volume": repo_vol,
        "python_files":    py_count,
        "stars":           row.get("stars"),
        "size_kb":         row.get("size_kb"),
        "python_share":    row.get("python_share"),
        "license_key":     row.get("license_key"),
        "pushed_at":       row.get("pushed_at"),
    }

    if repo_dir.exists():
        safe_rmtree(repo_dir)

    log.info("Done %-50s  status=%-16s  LOC=%7d  files=%4d",
             repo_name, status, repo_loc, py_count)
    return file_rows, repo_row, None


# ── Main extraction function ──────────────────────────────────────────────────

def run():
    setup_logging(LOG_DIR / "extract.log")
    log.info("=" * 70)
    log.info("Extraction started  |  TARGET=%d  WORKERS=%d", TARGET_REPOS, N_WORKERS)

    if not CANDIDATES_CSV.exists():
        log.error("candidates.csv not found — run 'collect' first.")
        return

    candidates = pd.read_csv(CANDIDATES_CSV)
    log.info("Candidate pool: %d repos", len(candidates))

    # Resume: skip already-processed repos
    done = _already_processed()
    if done:
        log.info("Resuming — skipping %d already-processed repos", len(done))
    candidates = candidates[~candidates["full_name"].isin(done)]
    candidates = candidates.head(TARGET_REPOS - len(done))
    log.info("Repos to process this run: %d", len(candidates))

    if candidates.empty:
        log.info("Nothing to do — all repos already processed.")
        return

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Shared accumulators (protected by _lock)
    pending_file_rows: list[dict] = []
    pending_repo_rows: list[dict] = []
    pending_fail_rows: list[dict] = []
    completed = 0

    rows = candidates.to_dict("records")

    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(_process_repo, row): row for row in rows}

        with tqdm(total=len(rows), desc="Extracting") as pbar:
            for future in as_completed(futures):
                try:
                    f_rows, repo_row, fail_row = future.result()
                except Exception as exc:
                    row = futures[future]
                    log.error("Unhandled error for %s: %s",
                              row.get("full_name"), exc)
                    pbar.update(1)
                    continue

                with _lock:
                    pending_file_rows.extend(f_rows)
                    if repo_row:
                        pending_repo_rows.append(repo_row)
                    if fail_row:
                        pending_fail_rows.append(fail_row)
                    completed += 1

                    if completed % CHECKPOINT_EVERY == 0:
                        _flush(pending_file_rows,
                               pending_repo_rows,
                               pending_fail_rows)
                        log.info("Checkpoint saved at %d repos", completed)
                        pending_file_rows.clear()
                        pending_repo_rows.clear()
                        pending_fail_rows.clear()

                pbar.update(1)

    # Final flush
    with _lock:
        _flush(pending_file_rows, pending_repo_rows, pending_fail_rows)

    # Summary
    if REPO_METRICS_CSV.exists():
        repo_df = pd.read_csv(REPO_METRICS_CSV)
        ok      = (repo_df["status"] == "ok").sum()
        skipped = (repo_df["status"] == "skipped_low_loc").sum()
        log.info("=" * 70)
        log.info("EXTRACTION COMPLETE")
        log.info("  Total repo rows : %d", len(repo_df))
        log.info("  Status OK       : %d", ok)
        log.info("  Skipped low-LOC : %d", skipped)
        if FILE_METRICS_CSV.exists():
            log.info("  File-level rows : %d",
                     len(pd.read_csv(FILE_METRICS_CSV)))
        if PACKAGE_METRICS_CSV.exists():
            log.info("  Package rows    : %d",
                     len(pd.read_csv(PACKAGE_METRICS_CSV)))
        if CLONE_FAILURES_CSV.exists():
            log.info("  Clone failures  : %d",
                     len(pd.read_csv(CLONE_FAILURES_CSV)))
