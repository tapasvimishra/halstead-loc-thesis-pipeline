# =============================================================================
# src/utils.py — Shared helpers: file deletion, logging, GitHub requests
# =============================================================================

import os
import stat
import time
import logging
import requests
from pathlib import Path


# ── Logging setup ─────────────────────────────────────────────────────────────

def setup_logging(log_file: Path, level=logging.INFO) -> logging.Logger:
    """
    Configure root logger to write to both the console and a log file.
    Call once at the start of each script.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger()


# ── Safe directory deletion (Windows-safe) ────────────────────────────────────

def _on_rm_error(func, path, exc_info):
    """Remove read-only flag and retry on Windows permission errors."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def safe_rmtree(path: Path, retries: int = 6, sleep: float = 0.5) -> bool:
    """
    Reliably delete a directory on Windows.
    Retries to survive antivirus / Git file-handle locks (WinError 5).
    """
    import shutil
    for _ in range(retries):
        try:
            shutil.rmtree(path, onerror=_on_rm_error)
            return True
        except PermissionError:
            time.sleep(sleep)
    shutil.rmtree(path, onerror=_on_rm_error)
    return True


# ── GitHub HTTP helpers ───────────────────────────────────────────────────────

def make_headers(token: str) -> dict:
    return {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "tapasvi-thesis-2026",
    }


def gh_get(url: str, headers: dict, params: dict = None,
           logger: logging.Logger = None) -> requests.Response:
    """
    GET request with automatic rate-limit back-off.
    Raises on non-rate-limit HTTP errors.
    """
    log = logger or logging.getLogger()
    while True:
        r = requests.get(url, headers=headers, params=params, timeout=30)

        if r.status_code == 403 and "rate limit" in r.text.lower():
            reset = int(r.headers.get("X-RateLimit-Reset", "0"))
            wait  = max(0, reset - int(time.time()) + 5)
            log.warning("Rate limit hit — sleeping %d s", wait)
            time.sleep(wait)
            continue

        if r.status_code == 422:
            log.error("422 for %s | %s", url, r.json())
            r.raise_for_status()

        r.raise_for_status()
        return r


def check_rate_limit(headers: dict, logger: logging.Logger = None):
    """Print current GitHub rate-limit status."""
    log = logger or logging.getLogger()
    r = requests.get("https://api.github.com/rate_limit",
                     headers=headers, timeout=10)
    r.raise_for_status()
    d = r.json()["resources"]
    log.info("Core API  — remaining: %d / %d  reset: %s",
             d["core"]["remaining"], d["core"]["limit"],
             time.strftime("%H:%M:%S",
                           time.localtime(d["core"]["reset"])))
    log.info("Search API— remaining: %d / %d  reset: %s",
             d["search"]["remaining"], d["search"]["limit"],
             time.strftime("%H:%M:%S",
                           time.localtime(d["search"]["reset"])))
