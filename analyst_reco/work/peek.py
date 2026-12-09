"""Compact evidence for AI review: python work/peek.py <run> <file stem> [metrics]"""
import csv
import re
import sys

sys.path.insert(0, ".")
import metrics as M
import tables
from config import RUNS_DIR
from pdftext import pages

run, stem = sys.argv[1], sys.argv[2]
want = set((sys.argv[3] if len(sys.argv) > 3 else "revenue,ebitda,dep,ebit,pat,eps,premium,nii").split(","))
row = next(r for r in csv.DictReader(open(RUNS_DIR / run / "new_rows.csv", encoding="utf-8-sig")) if r["file"].startswith(stem + "."))
pgs = pages(row["path"])
t = re.sub(r"\s+", " ", " ".join(pgs[:8]))
print("##", stem, len(pgs), "pages")
for pat in (r"[^.]{0,60}\b(?:TP|target price)\b[^.]{0,90}", r"(?:CMP|Rating|Recommendation|Stance)[^.]{0,60}"):
    for m in list(re.finditer(pat, t, re.I))[:3]:
        print("  >", m.group(0).strip()[:160])
for tb in tables.parse_tables(pgs):
    rows = [(r.label, r.values) for r in tb.rows if M.classify(r.label)[0] in want]
    if rows:
        print(f"  p{tb.page + 1} unit={tb.unit} {[y.label for y in tb.years]}")
        for lab, v in rows[:8]:
            print("     ", lab[:40], v)
