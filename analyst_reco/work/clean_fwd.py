"""Tidy AI Fwd Multiple decisions before apply: trailing stops, '25xFY27' spacing, n/a. python work/clean_fwd.py <glob>"""
import csv, glob, re, sys
for p in glob.glob(sys.argv[1]):
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    for d in rows:
        v = (d.get("value") or "").strip().rstrip(".").strip()
        v = re.sub(r"(\d)x(FY|CY)", r"\1x \2", v)
        d["value"] = "" if v.lower() in ("n/a", "na") else v
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["row", "file", "value", "evidence"])
        w.writeheader(); w.writerows({k: d.get(k, "") for k in w.fieldnames} for d in rows)
