"""Add 'sheet kept' overrides for fix changes that look like unit misreads (Rev/EBIT/Mcap off by 50x or more).
python work/keep_unit_errors.py <fix_changes.csv>"""
import csv, sys
from pathlib import Path
OV = Path(__file__).with_name("overrides.csv")
have = {(r["file"], r["field"]) for r in csv.DictReader(open(OV, encoding="utf-8-sig"))}
out = []
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")):
    f = r["field"]
    if r["kind"] != "fix" or not (f.startswith(("Rev", "EBIT ")) or f == "Mcap (Cr)") or (r["file"], f) in have:
        continue
    try:
        o, n = abs(float(r["old"])), abs(float(r["new"]))
    except ValueError:
        continue
    if o and n and (n / o > 50 or o / n > 50):
        out.append([r["file"], f, r["old"], "sheet kept: PDF value looks like a unit misread"])
with open(OV, "a", newline="", encoding="utf-8") as fh:
    csv.writer(fh).writerows(out)
print(len(out), "overrides added")
