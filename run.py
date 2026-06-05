#!/usr/bin/env python3
# =============================================================================
# run.py — Single CLI entrypoint for the thesis pipeline
#
# Usage:
#   python run.py collect              # collect candidates from GitHub
#   python run.py extract              # clone + compute metrics (parallelized)
#   python run.py analyze              # run full statistical analysis
#   python run.py all                  # run all three stages in sequence
#
# Set your GitHub token before running:
#   Windows PowerShell:  $env:GITHUB_TOKEN = "ghp_..."
#   Windows CMD:         set GITHUB_TOKEN=ghp_...
# =============================================================================

import sys
import os
import time


def _require_token() -> str:
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        print(
            "\n[ERROR] GITHUB_TOKEN environment variable not set.\n"
            "  Windows PowerShell:  $env:GITHUB_TOKEN = 'ghp_...'\n"
            "  Windows CMD:         set GITHUB_TOKEN=ghp_...\n"
        )
        sys.exit(1)
    return token


def cmd_collect():
    print("=" * 60)
    print("STAGE 1: Collecting GitHub candidates")
    print("=" * 60)
    token = _require_token()
    from src.collect import run
    run(token)


def cmd_extract():
    print("=" * 60)
    print("STAGE 2: Extracting metrics (clone + radon)")
    print("=" * 60)
    from src.extract import run
    run()


def cmd_analyze():
    print("=" * 60)
    print("STAGE 3: Statistical analysis")
    print("=" * 60)
    from src.analyze import run
    run()


def cmd_all():
    print("\n Running full pipeline: collect → extract → analyze\n")
    token = _require_token()

    from src.collect import run as collect_run
    from src.extract import run as extract_run
    from src.analyze import run as analyze_run

    t0 = time.time()
    collect_run(token)
    print(f"\n[collect done — {time.time()-t0:.0f}s]\n")

    t1 = time.time()
    extract_run()
    print(f"\n[extract done — {time.time()-t1:.0f}s]\n")

    t2 = time.time()
    analyze_run()
    print(f"\n[analyze done — {time.time()-t2:.0f}s]\n")

    print(f"Total pipeline time: {(time.time()-t0)/60:.1f} minutes")


COMMANDS = {
    "collect": cmd_collect,
    "extract": cmd_extract,
    "analyze": cmd_analyze,
    "all":     cmd_all,
}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(
            "\nUsage: python run.py <command>\n"
            "\nCommands:\n"
            "  collect   Fetch repo candidates from GitHub API\n"
            "  extract   Clone repos and compute LOC + Halstead Volume\n"
            "  analyze   Run statistical analysis and generate plots\n"
            "  all       Run all three stages in sequence\n"
        )
        sys.exit(1)

    COMMANDS[sys.argv[1]]()
