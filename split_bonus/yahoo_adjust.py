"""Put the Yahoo weekly consensus CSVs (WeeklyConsensus\\yyyymmdd_YahooConsensus.csv + YahooConsensusHistory.csv)
on today's share basis after a bonus / split.

Each row carries the 'Current Price' of its download date, so the row says itself which basis it is on: next to
the NSE close of that date (raw, as traded) times the multipliers of the events after it -> already on the new
basis; next to the raw close -> old basis, so TP / EPS / Year Ago EPS / Current Price are multiplied. Growth and
% columns are ratios and stay. A second run finds every row on the new basis and changes nothing.
Rows whose price fits neither basis are left alone and listed.

Admin > Process Yahoo Consensus still works on adjusted files: its own rescaling only acts where it finds the
TP/EPS jump of the split, which is gone.
"""
import csv
import math
import shutil
from datetime import date, datetime
from pathlib import Path

from excel_adjust import FIT, _raw_on

WEEKLY_DIR = Path(r"C:\MyDocuments\03Business\05ResearchAndAnalysis\StockInvestments\ResearchReports"
                  r"\YahooConsensus\WeeklyConsensus")
OLD_DIR = WEEKLY_DIR.parent / "Old"          # where YahooFinance\ticker_change.py keeps its backups too
PER_SHARE = ["TP(Avg)", "TP(Min)", "TP(Max)", "EPS(Avg)", "EPS(Min)", "EPS(Max)", "Year Ago EPS", "Current Price"]


def files():
    return sorted(WEEKLY_DIR.glob("*_YahooConsensus.csv")) + [WEEKLY_DIR / "YahooConsensusHistory.csv"]


def symbols():
    """YAHOO Ticker values in the history file (every weekly file is appended to it)."""
    p = WEEKLY_DIR / "YahooConsensusHistory.csv"
    out = set()
    for q in [p] + sorted(WEEKLY_DIR.glob("*_YahooConsensus.csv"))[-1:]:
        if q.exists():
            with open(q, newline="", encoding="utf-8-sig") as f:
                r = csv.reader(f)
                next(r, None)
                out.update(row[0].strip().upper() for row in r if row)
    return out


def _fmt(x):
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


def plan_file(path, events_by_symbol, raw):
    """-> (rows as lists, header, list of (row index, symbol, date, k, kind, detail))"""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    ix = {h: i for i, h in enumerate(header)}
    out = []
    for n, r in enumerate(rows[1:], 1):
        if len(r) < len(header):
            continue
        sym = r[ix["YAHOO Ticker"]].strip().upper()
        evs = events_by_symbol.get(sym)
        if not evs:
            continue
        try:
            d = date.fromisoformat(r[ix["Date"]][:10])
            price = float(r[ix["Current Price"]])
        except ValueError:
            continue
        after = [e for e in evs if e[0] > d]
        if not after:
            continue
        cum = math.prod(e[1] for e in after)
        rc = _raw_on(raw.get(sym, []), d)
        what = " & ".join(f"{e[2]} ex {e[0]}" for e in after)
        if price <= 0:
            continue                                   # empty row (no coverage that week): nothing to scale
        if not rc:
            out.append((n, sym, d, cum, "review", f"{what}; no price/NSE close to check"))
        elif abs(math.log(price / (rc * cum))) < FIT:
            continue                                   # already on the new basis
        elif abs(math.log(price / rc)) < FIT:
            out.append((n, sym, d, cum, "adjust", what))
        else:
            out.append((n, sym, d, cum, "review", f"{what}; price {price} vs NSE close {rc:.2f}"))
    return rows, header, out


def run(events_by_symbol, raw, do_apply, log=print):
    todo, plans = [], []
    for p in files():
        if not p.exists():
            continue
        rows, header, ch = plan_file(p, events_by_symbol, raw)
        if ch:
            plans.append((p, rows, header, ch))
            todo += [(p.name,) + c for c in ch]
    n_adj = sum(1 for c in todo if c[5] == "adjust")
    log(f"WeeklyConsensus: {n_adj} rows to rescale in {sum(1 for p in plans if any(c[4] == 'adjust' for c in p[3]))} "
        f"files, {len(todo) - n_adj} to review")
    if not do_apply or not n_adj:
        return todo, None
    bak = OLD_DIR / f"SplitBonus_{datetime.now():%Y%m%d_%H%M%S}"
    bak.mkdir(parents=True, exist_ok=True)
    for p, rows, header, ch in plans:
        adj = [c for c in ch if c[4] == "adjust"]
        if not adj:
            continue
        shutil.copy2(p, bak / p.name)
        ix = {h: i for i, h in enumerate(header)}
        for n, sym, d, k, kind, _ in adj:
            for h in PER_SHARE:
                i = ix.get(h)
                if i is None or rows[n][i].strip() in ("", "nan", "NaN"):
                    continue
                try:
                    rows[n][i] = _fmt(float(rows[n][i]) * k)
                except ValueError:
                    pass
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\r\n").writerows(rows)
        tmp.replace(p)
    log(f"backup of the changed files: {bak}")
    return todo, bak
