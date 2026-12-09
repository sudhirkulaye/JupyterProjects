"""Which extracted metric matches each sheet column, by industry folder (FY27Q2 rows)."""
import sys
from collections import Counter, defaultdict
sys.path.insert(0, "..")
from report import scan
from pipeline import extract_all, match
from sheet import read_rows

files, _ = scan(["FY27Q2"])
res = extract_all(files)
_, rows = read_rows()
m = match(res, rows)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def close(a, b, pct):
    if a is None or b is None:
        return False
    return abs(a - b) <= (0.006 if pct else 0.02 * abs(b) + 0.05) if pct else abs(a - b) <= 0.02 * abs(b) + 0.05


stats = defaultdict(Counter)
n = Counter()
for rf, rec, row, y3, err in res:
    s = m.get(rf.name)
    if not rec or not s:
        continue
    y = {k: v.get("Y1") for k, v in rec.years.items()}
    der = dict(y)
    rev, ebitda, dep, ebit, pat = (y.get(k) for k in ("revenue", "ebitda", "dep", "ebit", "pat"))
    if ebitda is not None and dep is not None:
        der["ebitda-dep"] = ebitda - abs(dep)
    for k, v in (("ebit", ebit), ("pat", pat), ("ebitda", ebitda), ("ebitda-dep", der.get("ebitda-dep"))):
        if v is not None and rev:
            der[k + "/rev"] = v / rev
    sec = rf.sector.split("-")[-1]
    n[sec] += 1
    for col, pct in (("EBIT Y1", False), ("EBITDA% Y1", True), ("ROCE% Y1", True), ("EV/EBIT Y1", False), ("Rev. Y1", False)):
        sv = num(s.values.get(col))
        if sv is None:
            stats[(sec, col)]["<blank>"] += 1
            continue
        hits = [k for k, v in der.items() if v is not None and close(v, sv, pct)]
        for k in hits:
            stats[(sec, col)][k] += 1
        if not hits:
            stats[(sec, col)]["<none>"] += 1

for sec in sorted(n, key=lambda s: -n[s]):
    print(f"== {sec} ({n[sec]})")
    for col in ("Rev. Y1", "EBIT Y1", "EBITDA% Y1", "ROCE% Y1", "EV/EBIT Y1"):
        print(f"   {col:11}", ", ".join(f"{k}:{c}" for k, c in stats[(sec, col)].most_common(5)))
