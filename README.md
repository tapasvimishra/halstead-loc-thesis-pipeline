# Halstead Volume vs LOC: Empirical Analysis Pipeline

**Tapasvi Mishra | Master Thesis | Schmalkalden University of Applied Sciences**

Relationship between Halstead Program Volume and Lines of Code in open-source Python projects, measured for applications,
packages, files, and classes. Volume is counted twice with the same formula: as reported by `radon`, and over all tokens.

## Current study (second measurement, December 2026)

744 candidates, 734 measured in their state of 5 March 2026, 619 applications with at least 1,000 LOC.

| Step | Command | Output |
|---|---|---|
| 1. Collect (already done, do not repeat: a new search returns other repositories) | `python run.py collect` | `data/candidates.csv` |
| 2. Measure | `python -u src/extract_v2.py <empty temp folder>` | `data_v2/repo.csv`, `files.csv`, `classes.csv` |
| 3. Check against an earlier run | `python src/check_repeat.py` | console |
| 4. Statistics | `python src/analyze_v2.py --count radon` and `--count tokens` | `results_v2/radon`, `results_v2/tokens` |
| 5. Further results | `src/extra_v2.py`, `src/strata_check.py`, `src/slope_check.py`, `src/examples_v2.py` | `results_v2/` |
| 6. Figures and tables | `src/figures_v2.py`, `src/figures_extra.py` | `results_v2/figures`, `results_v2/tables` |

Step 1 needs a GitHub token in the environment variable `GITHUB_TOKEN`. Never write the token into a file.

## Old files

`src/extract.py`, `src/analyze.py`, `data/metrics/`, and `results/` belong to the first measurement. It had a time limit per
repository and lost files of large projects. Its numbers are not used in the thesis.
