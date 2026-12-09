"""Write AI-reviewed Fwd Multiple decisions into the sheet. python work/apply_fwd.py <glob of decided csvs> <log csv>
Each decided csv: row,file,value,evidence. A row is written only if the sheet row's ticker and broker match the file."""
import csv
import glob
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import excel_writer as E
from sheet import read_rows

FIX_SUFFIX = {5207: " (TP/EPS)", 5234: " (TP/EPS)"}   # FY27Q2 APL Apollo MOSL notes: multiple worked out, not stated


def main():
    pattern, out = sys.argv[1], sys.argv[2]
    _, rows = read_rows()
    byrow = {r.row: r.values for r in rows}
    dec = []
    for p in sorted(glob.glob(pattern)):
        dec += list(csv.DictReader(open(p, encoding="utf-8-sig")))
    changes, log, bad = [], [], []
    for d in dec:
        r = int(d["row"])
        v = (d["value"] or "").strip().replace("’", "'")
        cur = byrow.get(r, {})
        tick = str(cur.get("Ticker", "")).upper()
        m = re.match(r"FY\d\dQ\d_(.+?)_(AMBIT|MOSL|PL|AXIS)", d["file"])
        if not m or m.group(1).strip().upper() != tick or m.group(2) != str(cur.get("Broker", "")).upper():
            bad.append((r, d["file"], tick))
            continue
        if r in FIX_SUFFIX and "TP/EPS" not in v and "FY27Q2_APLAPOLLO" in d["file"]:
            v += FIX_SUFFIX[r]
        if not v or v == str(cur.get("Fwd Multiple") or "").strip():
            continue
        changes.append((r, "Fwd Multiple", v, "AI", d["file"]))
        log.append([r, tick, cur.get("Quarter"), cur.get("Broker"), cur.get("Fwd Multiple"), v, d.get("evidence", ""), d["file"]])
    print(len(dec), "decisions;", len(changes), "changes;", len(bad), "row/file mismatches", bad[:5])
    if "--apply" in sys.argv and changes:
        bak, done = E.update_cells(changes, {})
        print(bak, len(done), "cells written")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sheet row", "ticker", "quarter", "broker", "old Fwd Multiple", "new Fwd Multiple", "evidence", "report file"])
        w.writerows(log)


if __name__ == "__main__":
    main()
