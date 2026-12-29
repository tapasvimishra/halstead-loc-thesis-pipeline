"""Reliability check: compares data_v2/parts with the earlier, stopped run in data_v2/first_run/parts."""
import csv, sys
from pathlib import Path
csv.field_size_limit(10**7)
D = Path(__file__).resolve().parent.parent / "data_v2"
def rows(p):
    with open(p, encoding="utf-8", newline="") as f:
        return [[r[k] for k in ("file_path", "status", "loc", "volume")] for r in csv.DictReader(f)]
n = same = 0
for p in sorted((D / "parts").glob("*.files.csv")):
    q = D / "first_run/parts" / p.name
    if q.exists():
        n += 1
        if rows(p) == rows(q): same += 1
        else: print("differs:", p.name)
print(f"identical: {same} of {n} repositories")
