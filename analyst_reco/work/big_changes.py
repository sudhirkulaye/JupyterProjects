"""List the fix changes worth a look before --apply: Rev/EBIT/EPS moves of 30%+ or sign flips, and any Mcap/Price/Target/Reco/Date change.
python work/big_changes.py <fix_changes.csv>"""
import csv, sys
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")):
    f = r["field"]
    if r["kind"] != "fix" or not (f.startswith(("Rev", "EBIT ", "EPS")) or f in ("Mcap (Cr)", "Price", "Target", "Reco", "Date")):
        continue
    try:
        o, n = float(r["old"]), float(r["new"])
        if o and abs(n / o - 1) < 0.3 and n * o > 0:
            continue
    except ValueError:
        pass
    print(r["file"], f, r["old"][:10], "->", r["new"])
