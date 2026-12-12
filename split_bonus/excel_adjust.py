"""Put AnalystViewTracker.xlsx per-share numbers (price at report, target, EPS) on today's share basis.

Each row records in the 'Adj. Factor' column (far right; consumers read the sheets by header name) the multiplier
already applied to it. The multiplier a row should carry is the product of the NSE bonus / split multipliers with an
ex-date after the row's report date. A row is changed only by (should carry) / (already carries), so running this
again, on either laptop's copy, changes nothing. Before changing a row its Price is checked against the NSE close
of the report date (raw, as traded): a report that already quoted the new basis is only marked, and a row whose
price fits neither basis is left alone and listed for review.
"""
import math
import shutil
from datetime import date, datetime
from pathlib import Path

import openpyxl

from config import ADJ_HEADER, TRACKER_BACKUP_DIR, TRACKER_SHEETS, TRACKER_XLSX

FIT = 0.2          # |ln(price / expected)| below this = the row's price fits that basis


def _d(v):
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return None


def _raw_on(series, day):
    """raw close on the last trading day <= day"""
    lo, hi, best = 0, len(series) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        if series[mid][0] <= day:
            best, lo = series[mid][1], mid + 1
        else:
            hi = mid - 1
    return best


def _scale(v, k, digits):
    if isinstance(v, bool) or v is None:
        return v, False
    if isinstance(v, (int, float)):
        return round(v * k, digits), True
    if isinstance(v, str) and v.startswith("=") and len(v) > 1:
        return f"=({v[1:]})*{k:.10g}", True
    return v, False


def plan(wb, events_by_ticker, raw, symbol_of):
    """-> list of changes (sheet, row, ticker, date, kind, k, cum, detail) and the column maps."""
    changes, cols = [], {}
    for sheet, (date_h, heads) in TRACKER_SHEETS.items():
        if sheet not in wb.sheetnames:
            continue
        ws = wb[sheet]
        header = [c.value for c in ws[1]]
        col = {str(h).strip(): i + 1 for i, h in enumerate(header) if h not in (None, "")}
        cols[sheet] = col
        if "Ticker" not in col or date_h not in col:
            continue
        adj_c = col.get(ADJ_HEADER)
        price_h = heads[0]
        for r in range(2, ws.max_row + 1):
            t = ws.cell(r, col["Ticker"]).value
            d = _d(ws.cell(r, col[date_h]).value)
            if not t or not d:
                continue
            t = str(t).strip().upper()
            evs = [e for e in events_by_ticker.get(t, []) if e[0] > d]
            cum = math.prod(e[1] for e in evs) if evs else 1.0
            cur = ws.cell(r, adj_c).value if adj_c else None
            cur = float(cur) if isinstance(cur, (int, float)) and cur > 0 else 1.0
            if abs(cum / cur - 1) < 1e-6:
                continue
            k = cum / cur
            price = ws.cell(r, col[price_h]).value if price_h in col else None
            series = raw.get(symbol_of.get(t, t), [])
            rc = _raw_on(series, d) if series else None
            what = " & ".join(f"{e[2]} ex {e[0]}" for e in evs) or "no event after the report date"
            if not isinstance(price, (int, float)) or not price or not rc:
                changes.append((sheet, r, t, d, "review", k, cum, f"{what}; no price/NSE close to check"))
                continue
            expected = rc * cum
            if abs(math.log(price * k / expected)) < FIT:
                changes.append((sheet, r, t, d, "adjust", k, cum, what))
            elif abs(math.log(price / expected)) < FIT:
                changes.append((sheet, r, t, d, "mark", k, cum, f"{what}; report already on the new basis"))
            else:
                changes.append((sheet, r, t, d, "review", k, cum,
                                f"{what}; price {price} vs NSE close {rc:.2f} x {cum:.4g} = {expected:.2f}"))
    return changes, cols


def apply(wb, changes, cols):
    done = 0
    for sheet, (date_h, heads) in TRACKER_SHEETS.items():
        if sheet not in cols:
            continue
        ws, col = wb[sheet], cols[sheet]
        mine = [c for c in changes if c[0] == sheet and c[4] in ("adjust", "mark")]
        if not mine:
            continue
        if ADJ_HEADER not in col:
            last = max(col.values())
            c = ws.cell(1, last + 1, ADJ_HEADER)
            c._style = ws.cell(1, last)._style
            col[ADJ_HEADER] = last + 1
        for _, r, t, d, kind, k, cum, _ in mine:
            if kind == "adjust":
                for h in heads:
                    if h in col:
                        cell = ws.cell(r, col[h])
                        cell.value, _ = _scale(cell.value, k, 2 if h in ("Price", "Target", "TP") else 3)
            ws.cell(r, col[ADJ_HEADER]).value = round(cum, 8)
            done += 1
    return done


def sheet_tickers():
    """Upper-case tickers in the tracked sheets (read-only pass)."""
    wb = openpyxl.load_workbook(TRACKER_XLSX, read_only=True)
    out = set()
    for sheet in TRACKER_SHEETS:
        if sheet not in wb.sheetnames:
            continue
        rows = wb[sheet].iter_rows(values_only=True)
        header = [str(h).strip() if h else "" for h in next(rows)]
        if "Ticker" not in header:
            continue
        i = header.index("Ticker")
        out.update(str(r[i]).strip().upper() for r in rows if i < len(r) and r[i])
    wb.close()
    return out


def is_open(path=TRACKER_XLSX):
    return (Path(path).parent / ("~$" + Path(path).name)).exists()


def run(events_by_ticker, raw, symbol_of, do_apply, log=print):
    if do_apply and is_open():
        raise RuntimeError(f"{TRACKER_XLSX.name} is open in Excel: close it and run again")
    wb = openpyxl.load_workbook(TRACKER_XLSX)
    changes, cols = plan(wb, events_by_ticker, raw, symbol_of)
    n = {k: sum(1 for c in changes if c[4] == k) for k in ("adjust", "mark", "review")}
    log(f"{TRACKER_XLSX.name}: {n['adjust']} rows to rescale, {n['mark']} already on the new basis (mark only), "
        f"{n['review']} to review")
    if not do_apply or not (n["adjust"] or n["mark"]):
        return changes, None
    TRACKER_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    bak = TRACKER_BACKUP_DIR / f"{TRACKER_XLSX.stem}_{datetime.now():%Y%m%d_%H%M%S}{TRACKER_XLSX.suffix}"
    shutil.copy2(TRACKER_XLSX, bak)
    apply(wb, changes, cols)
    tmp = TRACKER_XLSX.with_name(TRACKER_XLSX.stem + "_writing.xlsx")
    wb.save(tmp)
    wb.close()
    shutil.move(tmp, TRACKER_XLSX)
    log(f"backup: {bak}\nwritten: {TRACKER_XLSX}")
    return changes, bak
