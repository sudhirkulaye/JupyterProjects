"""Update AnalystViewTracker.xlsx [AnalystsReco] from the broker report PDFs.

    python run.py extract [--quarters FY26Q4,FY27Q1,FY27Q2]
        scan the quarter folders, extract every report, validate, match to the sheet; writes work/runs/<id>/:
          new_rows.csv      reports with no sheet row yet, with status OK / FLAG / EXCEPTION and the issues
          review_queue.csv  the FLAG / EXCEPTION ones among them (what needs a look)
          audit.csv         reports that already have a sheet row: field-by-field differences
          all_years.csv     every metric for Y0..Y3 of every report (long format)
    python run.py write --run <id> [--apply] [--y3] [--source] [--include-flagged]
        rows of new_rows.csv with status OK (plus rows cleared in work/overrides.csv) -> appended to the sheet.
        Without --apply it only prints what it would write.

work/overrides.csv (columns: file, field, value, note) fixes a field of a report before writing;
field '__status' with value OK clears a flagged report, '__skip' leaves it out. Overridden rows get Source = AI.
"""
import argparse
import csv
import json
import sys
from datetime import datetime

from config import QUARTERS, RUNS_DIR, WORK_DIR
import excel_writer
from pipeline import extract_all, match
from report import scan
from sheet import read_rows
from sheetmap import COLS, Y3_COLS
import validate

OVERRIDES = WORK_DIR / "overrides.csv"
ROW_FIELDS = (["Ticker", "Quarter", "Date", "Mcap (Cr)", "Price", "Broker", "Reco", "Target"]
              + [c for cols in COLS.values() for c in cols] + list(Y3_COLS.values())
              + ["Analysts Name", "Fwd Multiple"])
AUDIT_FIELDS = ["Date", "Price", "Reco", "Target", "Mcap (Cr)", "Rev Y0", "Rev. Y1", "Rev. Y2", "EBIT Y0", "EBIT Y1",
                "EBIT Y2", "EBITDA% Y1", "EBITDA% Y2", "ROCE% Y1", "EV/EBIT Y1", "AUM Y1 (Cr)", "GNPA% Y1",
                "EPS Y0", "EPS Y1", "EPS Y2"]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _same(field, a, b):
    if field == "Date":
        return isinstance(a, datetime) and isinstance(b, datetime) and abs((a - b).days) <= 3
    if field == "Reco":
        return str(a).strip().lower() == str(b).strip().lower()
    x, y = _num(a), _num(b)
    if x is None or y is None:
        return False
    if "%" in field:
        return abs(x - y) <= 0.0051 or abs(x - y) <= 0.006 * abs(y)
    return abs(x - y) <= 0.02 * max(abs(y), 1e-9) + 0.051


def cmd_extract(args):
    qs = args.quarters.split(",") if args.quarters else QUARTERS
    files, skipped = scan(qs)
    print(f"{len(files)} report files in {', '.join(qs)} ({len(skipped)} other files skipped)")
    results = extract_all(files)
    header, sheet_rows = read_rows()
    matched = match(results, sheet_rows)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RUNS_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)

    records = []
    for rf, rec, row, y3, err in results:
        if err or row is None:
            row = {"Ticker": rf.ticker, "Quarter": rf.quarter_label, "Broker": rf.broker}
            status, issues = "EXCEPTION", [err or "no text in PDF"]
        else:
            status, issues = validate.check_row(row, rec.profile, rec.notes)
        records.append({"name": rf.name, "path": str(rf.path), "profile": rec.profile if rec else "",
                        "row": row, "status": status, "issues": issues, "sheet": matched.get(rf.name),
                        "rec": rec})
    validate.cross_check(records)

    new = [r for r in records if r["sheet"] is None]
    have = [r for r in records if r["sheet"] is not None]
    cols = ["file", "status", "issues", "profile"] + ROW_FIELDS + ["path"]
    with open(out / "new_rows.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in sorted(new, key=lambda r: (r["status"], r["name"])):
            w.writerow([r["name"], r["status"], " | ".join(r["issues"]), r["profile"]]
                       + [_fmt(r["row"].get(c)) for c in ROW_FIELDS] + [r["path"]])
    with open(out / "review_queue.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["file", "status", "issues", "path"])
        for r in sorted(new, key=lambda r: r["name"]):
            if r["status"] != "OK":
                w.writerow([r["name"], r["status"], " | ".join(r["issues"]), r["path"]])
    n_diff = 0
    with open(out / "audit.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "sheet_row", "verified", "field", "pdf_value", "sheet_value", "extract_status", "extract_issues"])
        for r in have:
            s = r["sheet"]
            for fld in AUDIT_FIELDS:
                a, b = r["row"].get(fld), s.values.get(fld)
                if a in (None, "") or b in (None, "") or _same(fld, a, b):
                    continue
                n_diff += 1
                w.writerow([r["name"], s.row, s.verified, fld, _fmt(a), _fmt(b), r["status"], " | ".join(r["issues"])])
    with open(out / "all_years.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["file", "ticker", "quarter", "broker", "metric", "Y0", "Y1", "Y2", "Y3", "y1_source"])
        for r in records:
            rec = r["rec"]
            if not rec:
                continue
            for m, ser in sorted(rec.years.items()):
                w.writerow([r["name"], rec.rf.ticker, rec.rf.quarter_label, rec.rf.broker, m]
                           + [ser.get(y) for y in ("Y0", "Y1", "Y2", "Y3")] + [rec.src.get(m, "")])
    json.dump({"quarters": qs, "files": len(files)}, open(out / "run.json", "w"))
    counts = {s: sum(1 for r in new if r["status"] == s) for s in ("OK", "FLAG", "EXCEPTION")}
    print(f"run {run_id}: {len(have)} reports already in the sheet ({n_diff} field differences in audit.csv); "
          f"{len(new)} new: {counts}")
    print(f"outputs: {out}")


def _fmt(v):
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d")
    return "" if v is None else v


def _load_overrides():
    ov = {}
    if OVERRIDES.exists():
        with open(OVERRIDES, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                ov.setdefault(r["file"].strip(), []).append(r)
    return ov


def _cast(field, v):
    if v in ("", None):
        return None
    if field == "Date":
        return datetime.strptime(v[:10], "%Y-%m-%d")
    if field in ("Ticker", "Quarter", "Broker", "Reco", "Analysts Name", "Fwd Multiple", "Source", "Report File"):
        return v
    try:
        return float(v)
    except ValueError:
        return v


def cmd_write(args):
    out = RUNS_DIR / args.run
    ov = _load_overrides()
    rows, held = [], []
    with open(out / "new_rows.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            fixes = ov.get(r["file"], [])
            status = r["status"]
            if any(x["field"] == "__skip" for x in fixes):
                continue
            if any(x["field"] == "__status" and x["value"].upper() == "OK" for x in fixes):
                status = "OK"
            if status != "OK" and not (args.include_flagged and status == "FLAG"):
                held.append((r["file"], r["status"], r["issues"]))
                continue
            row = {k: _cast(k, r[k]) for k in ROW_FIELDS if not (k in Y3_COLS.values() and not args.y3)}
            for x in fixes:
                if not x["field"].startswith("__"):
                    row[x["field"]] = _cast(x["field"], x["value"])
            row["Source"] = "AI" if fixes else "auto"
            row["Report File"] = r["file"]
            rows.append(row)
    rows.sort(key=lambda r: (r.get("Date") or datetime(1900, 1, 1), r["Ticker"]))
    print(f"{len(rows)} rows to append ({sum(1 for r in rows if r['Source'] == 'AI')} reviewed by AI); {len(held)} held back")
    for h in held[:40]:
        print("  held:", *h)
    if not args.apply:
        print("dry run: nothing written (add --apply)")
        return
    if not rows:
        return
    bak, a, b = excel_writer.append_rows(rows, add_y3=args.y3, add_source=args.source)
    print(f"backup: {bak}\nappended rows {a}-{b} to AnalystsReco")
    with open(WORK_DIR / "ledger.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for i, r in enumerate(rows):
            w.writerow([datetime.now().isoformat(timespec="seconds"), args.run, r["Report File"], a + i, r["Source"]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--quarters")
    w = sub.add_parser("write"); w.add_argument("--run", required=True); w.add_argument("--apply", action="store_true")
    w.add_argument("--y3", action="store_true"); w.add_argument("--source", action="store_true")
    w.add_argument("--include-flagged", action="store_true")
    a = ap.parse_args()
    {"extract": cmd_extract, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
