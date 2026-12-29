"""Every number with decimals or >= 4 digits in Ch1, Ch4-7 and the abstract must exist in the result CSVs (rounded). Prints the rest for a manual look."""
import re, glob
import pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parent.parent; V = []
for f in glob.glob(str(R / "results_v2/**/*.csv"), recursive=True):
    if "applications" in f or "old_vs_new" in f: continue
    d = pd.read_csv(f, header=None, dtype=str)
    V += [float(x) for x in pd.to_numeric(d.values.ravel(), errors="coerce") if x == x]
ok = set()
for v in V:
    for w in (v, v * 100, 10 ** v if abs(v) < 6 else v, 100 - 100 * v): 
        for k in range(5): ok.add(f"{abs(w):.{k}f}")
for f in ["Ch1_Introduction.tex", "main_chapters/abstract.tex"] + [f"chapter_bodies/ch{n}.tex" for n in (4, 5, 6, 7)]:
    s = (R / f).read_text(encoding="utf-8"); s = re.sub(r"(?m)(?<!\\)%.*$", "", s).split(r"\begin{document}")[-1].replace("{,}", "").replace("\\,", " ")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s); s = re.sub(r"\\cite(\[.*?\])?\{.*?\}|Sections?~?[\d., and~]+|p\{[\d.]+cm\}|\\(input|label|includegraphics|ref|renewcommand).*", "", s, flags=re.S if False else 0)
    miss = [(m.group(), re.sub(r"\s+", " ", s[max(0, m.start() - 45):m.end() + 25])) for m in re.finditer(r"\d+\.\d+|\d{4,}", s) if m.group() not in ok]
    print("==", f, len(miss)); [print("  ", a, "|", b) for a, b in miss]
