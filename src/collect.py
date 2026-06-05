# =============================================================================
# src/collect.py — Collect GitHub repo candidates and save to CSV
#
# Strategy: star-bucketed search to bypass GitHub's 1000-result search cap.
# Filters: Python-primary, open-source license, recent activity, size bounds,
#          Python byte-share ≥ 50%.
# Output:  data/candidates.csv  (ready for extract.py)
# =============================================================================

import os
import math
import logging
import time

import pandas as pd
from tqdm import tqdm

from config import (
    STAR_BUCKETS, MAX_PER_BUCKET, LANGUAGE, PUSHED_SINCE,
    MIN_PYTHON_SHARE, MIN_SIZE_KB, MAX_SIZE_KB,
    CANDIDATES_CSV, LOG_DIR,
    GITHUB_API_BASE,
)
from src.utils import setup_logging, make_headers, gh_get, check_rate_limit

log = logging.getLogger(__name__)


# ── GitHub API helpers ────────────────────────────────────────────────────────

def _build_query(star_low: int, star_high: int) -> str:
    stars = (f"stars:{star_low}..{star_high}"
             if star_high < 500_000 else f"stars:>={star_low}")
    return (
        f"language:{LANGUAGE} {stars} "
        f"pushed:>={PUSHED_SINCE} fork:false archived:false"
    )


def _fetch_bucket(q: str, headers: dict, max_repos: int) -> list[dict]:
    items = []
    per_page = 100
    pages = math.ceil(max_repos / per_page)

    for page in range(1, pages + 1):
        r = gh_get(
            f"{GITHUB_API_BASE}/search/repositories",
            headers=headers,
            params={"q": q, "sort": "stars", "order": "desc",
                    "per_page": per_page, "page": page},
            logger=log,
        )
        batch = r.json().get("items", [])
        if not batch:
            break
        items.extend(batch)
        if len(batch) < per_page:
            break
        # Respect secondary rate limit between search pages
        time.sleep(1.2)

    return items[:max_repos]


def _simplify(repo: dict) -> dict:
    lic = repo.get("license") or {}
    return {
        "full_name":     repo["full_name"],
        "clone_url":     repo["clone_url"],
        "languages_url": repo["languages_url"],
        "stars":         repo["stargazers_count"],
        "forks":         repo["forks_count"],
        "size_kb":       repo["size"],
        "language":      repo.get("language"),
        "archived":      repo.get("archived"),
        "fork":          repo.get("fork"),
        "created_at":    repo.get("created_at"),
        "pushed_at":     repo.get("pushed_at"),
        "license_key":   lic.get("key"),
    }


def _python_share(languages_url: str, headers: dict) -> float:
    """Return Python byte-share for a repo (0.0–1.0)."""
    try:
        r = gh_get(languages_url, headers=headers, logger=log)
        langs = r.json()
        total = sum(langs.values())
        if total == 0:
            return 0.0
        return langs.get("Python", 0) / total
    except Exception:
        return 0.0


# ── Main collection function ──────────────────────────────────────────────────

def run(token: str):
    setup_logging(LOG_DIR / "collect.log")
    log.info("Starting candidate collection")

    headers = make_headers(token)
    check_rate_limit(headers, log)

    # ── Step 1: Fetch raw repos from all star buckets ─────────────────────────
    all_repos: list[dict] = []
    for lo, hi in tqdm(STAR_BUCKETS, desc="Star buckets"):
        q = _build_query(lo, hi)
        log.info("Bucket [%d, %d] — query: %s", lo, hi, q)
        batch = _fetch_bucket(q, headers, MAX_PER_BUCKET)
        log.info("  → %d repos fetched", len(batch))
        all_repos.extend(batch)

    df = (
        pd.DataFrame([_simplify(r) for r in all_repos])
          .drop_duplicates(subset=["full_name"])
    )

    # ── Step 2: Basic filters ─────────────────────────────────────────────────
    df = df[df["language"].fillna("") == LANGUAGE]
    df = df[df["license_key"].notna()]
    df = df.sort_values(["stars", "pushed_at"],
                        ascending=[False, False]).reset_index(drop=True)
    log.info("After dedup + license filter: %d repos", len(df))

    # ── Step 3: Python byte-share filter (requires one API call per repo) ─────
    log.info("Fetching language shares (%d repos) ...", len(df))
    shares = []
    for url in tqdm(df["languages_url"], desc="Language shares"):
        shares.append(_python_share(url, headers))
        time.sleep(0.05)   # gentle pacing
    df["python_share"] = shares

    # ── Step 4: All filters combined ──────────────────────────────────────────
    df_final = df[
        (df["python_share"] >= MIN_PYTHON_SHARE) &
        (df["size_kb"]      >= MIN_SIZE_KB)       &
        (df["size_kb"]      <= MAX_SIZE_KB)
    ].copy()

    df_final = df_final.sort_values(
        ["stars", "pushed_at"], ascending=[False, False]
    ).reset_index(drop=True)

    log.info("Final candidate pool: %d repos", len(df_final))

    CANDIDATES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(CANDIDATES_CSV, index=False)
    log.info("Saved → %s", CANDIDATES_CSV)

    # Summary
    log.info("Star range: %d – %d",
             df_final["stars"].min(), df_final["stars"].max())
    log.info("Python share range: %.2f – %.2f",
             df_final["python_share"].min(), df_final["python_share"].max())
    log.info("License breakdown:\n%s",
             df_final["license_key"].value_counts().to_string())
