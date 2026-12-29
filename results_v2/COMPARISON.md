# Old and new results (measured 2026-12-29)

## Projects
| | Old | New |
|---|---|---|
| Candidates | 744 | 744 |
| Measured | 723 | 734 (6 no longer public, 4 without a commit before 2026-03-05) |
| No eligible Python file | - | 5 |
| Below 1,000 LOC | 336 | 108 |
| **Applications analysed** | **387** | **619** |
| Packages / files / classes | 1,199 / 36,355 / - | 2,622 / 73,528 / 134,042 |

Left out of both LOC and Volume: 2,828 files that Python 3 cannot parse, 27 timeouts (very large generated or data files), 1 unreadable.
3,055 empty files carry no lines.

## Spearman correlation of LOC and Volume
| Level | Old (Radon) | New (Radon) | New (all tokens) |
|---|---|---|---|
| Application | 0.841 | 0.897 | 0.973 |
| Package | 0.913 | 0.919 | 0.966 |
| File | 0.824 | 0.799 | 0.953 |
| Class | not measured | 0.719 | 0.943 |
| Small applications | 0.540 (n=242) | 0.638 (n=237) | 0.871 |
| Medium applications | 0.804 (n=105) | 0.715 (n=303) | 0.902 |
| Large applications | 0.783 (n=40) | 0.649 (n=79) | 0.801 |

## Volume per line, applications
| | Old (Radon) | New (Radon) | New (all tokens) |
|---|---|---|---|
| Median | 2.09 | 2.10 | 34.5 |
| IQR / median | 0.86 | 0.89 | 0.37 |
| Log-log slope | 1.011 | 1.020 | 0.999 |
| Log-log R2 | 0.757 | 0.798 | 0.946 |
| Typical (median) error when Volume is predicted from LOC | - | factor 1.57 | factor 1.20 |

The CV is not usable for the all-token count: a few data files with extremely long lines dominate it (facebookresearch/Detic: 547 per line).

## Files with Volume 0
Radon: 19,525 of 73,528 files (26.6 %), 9,355 of them contain classes or functions. All tokens: 1,026 files (1.4 %).
