"""Update AnalystViewTracker.xlsx [AnalystsReco] from the broker report PDFs.

    python run.py extract [--quarters FY26Q4,FY27Q1,FY27Q2] [--latest]
        --latest: the two newest quarter folders (daily runs: in results season fresh reports land in the new
        quarter folder as FYyyQn_TICKER_BROKER.pdf while updates still go to the previous one as ..._n.pdf)
        scan the quarter folders, extract every report, validate, match to the sheet; writes work/runs/<id>/:
          new_rows.csv      reports with no sheet row yet, with status OK / FLAG / EXCEPTION and the issues
          review_queue.csv  the FLAG / EXCEPTION ones among them (what needs a look)
          audit.csv         reports that already have a sheet row: field-by-field differences
          all_years.csv     every metric for Y0..Y3 of every report (long format)
    python run.py write --run <id> [--apply] [--y3] [--source] [--include-flagged]
        rows of new_rows.csv with status OK (plus rows cleared in work/overrides.csv) -> appended to the sheet.
        Without --apply it only prints what it would write.

    python run.py daily
        one-click run (daily_update.bat): extract --latest, write the OK rows white with Source UNVERIFIED
        (no AI check), hold FLAG / EXCEPTION reports back. Claude checks the white rows later.

    python run.py fix --run <id> [--quarters FY27Q2] [--remapped] [--apply]
        existing rows of those quarters (and, with --remapped, every row of the re-mapped sectors) whose report
        passed validation: blanks filled, differing values replaced by the PDF's, row marked yellow with Source.
        Writes fix_changes.csv (every change) and fix_held.csv (rows left for review).

work/overrides.csv (columns: file, field, value, note) fixes a field of a report before writing;
field '__status' with value OK clears a flagged report, '__skip' leaves it out. Overridden rows get Source = AI.
"""
import argparse
import re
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
    if args.latest:
        from config import latest_quarters
        qs = latest_quarters(2)
    else:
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
    with open(out / "matched.json", "w", encoding="utf-8") as f:   # input of `fix`
        json.dump([{"file": r["name"], "path": r["path"], "row": r["sheet"].row, "status": r["status"],
                    "issues": r["issues"], "profile": r["profile"], "verified": r["sheet"].verified,
                    "pdf": {k: _fmt(r["row"].get(k)) for k in ROW_FIELDS},
                    "sheet": {k: _fmt(r["sheet"].values.get(k)) for k in ROW_FIELDS}} for r in have], f)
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
    return run_id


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
        try:
            return datetime.strptime(str(v)[:10], "%Y-%m-%d")
        except ValueError:
            return None                      # a typo in the sheet ('20261-10-1'): treated as blank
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
            if args.only and not any(r["file"].startswith(x.strip()) for x in args.only.split(",")):
                continue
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
            row["Source"] = "UNVERIFIED" if args.unverified else ("AI" if fixes else "auto")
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
    bak2, moved = excel_writer.sort_sheet()
    print(f"rows put in report-date order (latest at the bottom): {moved} rows moved")


REMAPPED = ("realestate", "finserv", "life", "general")   # sector rules changed on 2026-12-09
FILL_ONLY = ("AUM", "GNPA", "NNPA", "Cr. Cost", "Analysts Name", "Fwd Multiple")   # definitions vary: never overwrite
NO_TOUCH = ("Ticker", "Quarter", "Broker")


FRONT = ("Date", "Price", "Reco", "Target", "Analysts Name", "Fwd Multiple")
# per-share fields split_bonus rescales after a bonus / split ('Adj. Factor' column): PDF values are compared on that basis
ADJUSTED = ("Price", "Target", "EPS Y0", "EPS Y1", "EPS Y2", "EPS Y3")


def _implicated(issues):
    """Field prefixes a held report's issues cast doubt on; () means 'only the front-page fields are safe'."""
    text = " ".join(issues)
    if re.search(r"unit|Mcap|-page report|no text", text, re.I):
        return ()
    out = set()
    for name, prefixes in (("Rev", ("Rev",)), ("EBIT", ("EBIT", "EV/EBIT")), ("EPS", ("EPS",)),
                           ("PAT", ("EBIT", "EBITDA%")), ("EBITDA%", ("EBITDA%",)), ("ROCE", ("ROCE",)),
                           ("Price", ("Price",)), ("Target", ("Target",)), ("Reco", ("Reco",)),
                           ("upside", ("Reco", "Target")), ("date", ("Date",))):
        if name.lower() in text.lower():
            out.update(prefixes)
    if "Rev" in out:                     # margins are per unit of revenue
        out.update(("EBITDA%",))
    return tuple(out) or ("__none__",)


def cmd_fix(args):
    """Correct existing rows from their PDFs: fill blanks, replace values that differ, mark the row verified."""
    out = RUNS_DIR / args.run
    ov = _load_overrides()
    quarters = tuple(args.quarters.split(","))
    recs = json.load(open(out / "matched.json", encoding="utf-8"))
    changes, verified, held, log = [], {}, [], []
    for r in recs:
        q = r["sheet"]["Quarter"] or ""
        in_scope = q.startswith(quarters) or (args.remapped and r["profile"] in REMAPPED)
        if not in_scope:
            continue
        fixes = ov.get(r["file"], [])
        if any(x["field"] == "__skip" for x in fixes):
            continue
        cleared = any(x["field"] == "__status" and x["value"].upper() == "OK" for x in fixes)
        partial = None
        if r["status"] != "OK" and not cleared:
            held.append(r)
            if not args.partial:
                continue
            partial = _implicated(r["issues"])
        pdf = dict(r["pdf"])
        for x in fixes:
            if not x["field"].startswith("__"):
                pdf[x["field"]] = x["value"]
        adj = _num(r["sheet"].get("Adj. Factor"))     # split/bonus multiplier applied by split_bonus
        if adj and adj > 0 and abs(adj - 1) > 1e-9:
            for fld in ADJUSTED:
                v = _num(pdf.get(fld))
                if v is not None:
                    pdf[fld] = round(v * adj, 3)
        n = 0
        for fld in ROW_FIELDS:
            if fld in NO_TOUCH or fld in Y3_COLS.values():
                continue
            if partial is not None and (fld.startswith(partial) if partial else fld not in FRONT):
                continue
            a, b = pdf.get(fld), r["sheet"].get(fld)
            if a in ("", None):
                continue
            av, bv = _cast(fld, a), _cast(fld, b) if b not in ("", None) else None
            mcap = _num(r["sheet"].get("Mcap (Cr)"))
            if fld.startswith("AUM") and r["profile"] == "finserv" and mcap and _num(av) and _num(av) < mcap:
                continue                         # an AMC's AUM is far above its market cap; this is another figure
            if bv is None:
                kind = "fill"
            elif fld.startswith(FILL_ONLY) or _same(fld, av, bv):
                continue
            else:
                kind = "fix"
            changes.append((r["row"], fld, av, "", r["file"]))
            log.append([r["file"], r["row"], r["sheet"]["Ticker"], q, r["sheet"]["Broker"], fld, b, a, kind])
            n += 1
        if partial is None:
            verified[r["row"]] = ("AI-fix" if fixes else ("auto-fix" if n else "auto-check"), r["file"])
    with open(out / "fix_changes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "sheet_row", "ticker", "quarter", "broker", "field", "old", "new", "kind"])
        w.writerows(log)
    with open(out / "fix_held.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["file", "sheet_row", "status", "issues", "path"])
        for r in held:
            w.writerow([r["file"], r["row"], r["status"], " | ".join(r["issues"]), r["path"]])
    kinds = {k: sum(1 for x in log if x[-1] == k) for k in ("fix", "fill")}
    print(f"{len(verified)} rows checked: {kinds['fix']} values corrected, {kinds['fill']} blanks filled "
          f"in {len({x[1] for x in log})} rows; {len(held)} rows held for review (fix_held.csv)")
    if not args.apply:
        print("dry run: nothing written (add --apply); see fix_changes.csv")
        return
    bak, done = excel_writer.update_cells(changes, verified)
    print(f"backup: {bak}\n{len(done)} cells written; {len(verified)} rows marked verified")


def cmd_daily(_):
    """One-click run without Claude: new reports in the two newest quarter folders -> sheet, left white."""
    if excel_writer.excel_is_open():
        print("AnalystViewTracker.xlsx is open in Excel: close it and run again")
        return 1
    run_id = cmd_extract(argparse.Namespace(latest=True, quarters=None))
    cmd_write(argparse.Namespace(run=run_id, apply=True, y3=True, source=True, include_flagged=False,
                                 only=None, unverified=True))
    print(f"\nRows added now are white with Source = UNVERIFIED: ask Claude to check run {run_id}.")
    print(f"Reports held back (not written) are listed above and in work/runs/{run_id}/review_queue.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--quarters"); e.add_argument("--latest", action="store_true")
    w = sub.add_parser("write"); w.add_argument("--run", required=True); w.add_argument("--apply", action="store_true")
    w.add_argument("--y3", action="store_true"); w.add_argument("--source", action="store_true")
    w.add_argument("--include-flagged", action="store_true")
    w.add_argument("--unverified", action="store_true", help="rows left white with Source UNVERIFIED (no AI check yet)")
    w.add_argument("--only", help="comma-separated report file stems (e.g. FY27Q2_MARUTI_MOSL_1); others are left out")
    x = sub.add_parser("fix"); x.add_argument("--run", required=True); x.add_argument("--apply", action="store_true")
    x.add_argument("--quarters", default="FY27Q2"); x.add_argument("--remapped", action="store_true")
    x.add_argument("--partial", action="store_true", help="held rows: fix only the fields their issues do not touch")
    sub.add_parser("daily", help="unattended update: extract --latest, then write the clean new rows unverified")
    sub.add_parser("sort", help="put all rows in report-date order, latest at the bottom")
    a = ap.parse_args()
    {"extract": cmd_extract, "write": cmd_write, "daily": cmd_daily, "fix": cmd_fix, "sort": lambda _: print("backup %s, %d rows moved" % excel_writer.sort_sheet())}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
