"""One-time catch-up: open / high / low / last price in nse_price_history for every bonus or split whose close
was adjusted while the other prices were left as traded (the tool adjusted close only until 2026-12-20).

    python ohlc_catchup.py            -> BonusSplitIPO\\scripts\\<stamp>_ohlc_catchup.sql + _report.txt

Reads MySQL only. How a row's factor is found (no event list needed):
  previous_close_price is never adjusted, so close(d) / previous_close_price(next trading day) is the factor already
  applied to day d's close. NSE gives the ex-date an adjusted previous close, so that ratio jumps one row early;
  the row where it jumps takes the factor of the row before it.
How a row is known to be still raw (and why a rerun changes nothing):
  after a split (factor F < 1) a raw row's low sits far above its adjusted close (low > close x 1.02, plus the
  row's mid price sqrt(high x low) within 0.08 log of close / F). Once scaled, low <= close again, so the same test
  never passes twice. For F > 1 (consolidation) the test is high < close x 0.98.
  Where open/high/low were already scaled by hand for some events (e.g. WIPRO, RELIANCE before 2016), the factor
  still missing is the clean ratio between the row's mid price and its close (between F and 1).
Traded quantity is not touched here (new events scale it from now on).
"""
import math
import sys
from datetime import datetime
from pathlib import Path

import config
import dbstate

MIN_LOG = 0.08      # |ln F| below this is not a bonus / split (1:10 bonus is 0.095)
BAND = 0.08         # mid price vs close / F (raw rows sit within 0.05; wider ones are partly adjusted by hand or odd days)
MARGIN = 0.02       # low > close x (1 + MARGIN) / high < close x (1 - MARGIN)
SNAP = 0.06        # factor steps smaller than this are noise (missing days), not an event
SEG = 0.01          # rows whose factor differs by less than this (log) share one UPDATE


def factors(rows):
    """rows: (date, open, high, low, close, last, prevclose) ascending -> list of F per row (None if unknown)."""
    n = len(rows)
    k = [None] * n
    for i in range(n - 1):
        c, pc_next = rows[i][4], rows[i + 1][6]
        if c and pc_next and c > 0 and pc_next > 0:
            k[i] = c / pc_next
    F = list(k)
    for i in range(1, n):
        if k[i] is not None and k[i - 1] is not None and abs(math.log(k[i] / k[i - 1])) > SEG:
            F[i] = k[i - 1]                       # ratio jumps one row early (adjusted previous close on the ex-date)
    if n > 1 and F[-1] is None:
        F[-1] = F[-2]
    for i in range(1, n):                         # a day after missing days gives a ratio a few % off: the
        if F[i] and F[i - 1] and abs(math.log(F[i] / F[i - 1])) < SNAP:   # smallest real step (1:10 bonus) is 0.095
            F[i] = F[i - 1]
    return F


def is_raw(row, f):
    _, o, h, l, c, last, _ = row
    if not (f and h and l and c) or min(h, l, c) <= 0:
        return False
    g = math.log(math.sqrt(h * l) / c)
    if abs(g + math.log(f)) >= BAND:
        return False
    if h * f < c * (1 - MARGIN) or l * f > c * (1 + MARGIN):
        return False                                # scaled row would not bracket its close: wrong factor, leave it
    return l > c * (1 + MARGIN) if f < 1 else h < c * (1 - MARGIN)


def partial(row, f):
    """Factor still missing when open/high/low were adjusted by hand for some events: the clean ratio between the
    row's mid price and its close, if it lies between F and 1 (else None)."""
    _, o, h, l, c, last, _ = row
    if not (h and l and c) or min(h, l, c) <= 0:
        return None
    g = dbstate.snap(c / math.sqrt(h * l))
    if not g or abs(math.log(g)) < MIN_LOG or abs(math.log(g) - math.log(math.sqrt(h * l) / c) * -1) >= BAND:
        return None
    if (f < 1 and f * 0.98 <= g <= 1) or (f > 1 and 1 <= g <= f * 1.02):
        return g
    return None


def gate(f):
    lf = f"{math.log(f):.6f}"
    side = f"low_price > close_price * {1 + MARGIN}" if f < 1 else f"high_price < close_price * {1 - MARGIN}"
    return (f"high_price > 0 AND low_price > 0 AND close_price > 0 AND {side} "
            f"AND high_price * {f:.8f} >= close_price * {1 - MARGIN} AND low_price * {f:.8f} <= close_price * {1 + MARGIN} "
            f"AND ABS(LN(SQRT(high_price * low_price) / close_price) + {lf}) < {BAND}")


def main():
    stamp = datetime.now()
    conn = dbstate.connect()
    cur = conn.cursor()
    cur.execute("SELECT DATABASE(), @@hostname")
    db_label = "database {} on {}".format(*cur.fetchone())
    cur.execute("SELECT DISTINCT nse_ticker FROM nse_price_history")
    tickers = sorted(t for (t,) in cur.fetchall())
    stmts, rep, total, left, left_by = [], [], 0, 0, {}
    for t in tickers:
        cur.execute("SELECT date, open_price, high_price, low_price, close_price, last_price, previous_close_price "
                    "FROM nse_price_history WHERE nse_ticker = %s ORDER BY date", (t,))
        rows = [(r[0],) + tuple(float(x) if x is not None else 0.0 for x in r[1:]) for r in cur.fetchall()]
        if len(rows) < 2:
            continue
        F = factors(rows)
        segs = []                                   # [first date, last date, factors, count]
        for row, f in zip(rows, F):
            if not f or abs(math.log(f)) < MIN_LOG:
                continue
            if not is_raw(row, f):
                g = partial(row, f)                 # open/high/low already scaled for some of the events by hand
                if g:
                    f = g
            if not is_raw(row, f):
                lo, hi, c = row[3], row[2], row[4]
                if c > 0 and lo > 0 and hi > 0 and (lo > c * (1 + MARGIN) if f < 1 else hi < c * (1 - MARGIN)):
                    left += 1                       # low/high off the close, but not by the factor F: partly
                    left_by[t] = left_by.get(t, 0) + 1   # adjusted by hand earlier, or an odd day - left alone
                continue
            s = segs[-1] if segs else None
            if s and abs(math.log(f / s[2][0])) < SEG:
                s[1] = row[0]
                s[2].append(f)
            else:
                segs.append([row[0], row[0], [f]])
        for a, b, fs in segs:
            f = sorted(fs)[len(fs) // 2]
            stmts.append(f"UPDATE nse_price_history SET open_price = open_price * {f:.8f}, high_price = high_price * {f:.8f}, "
                         f"low_price = low_price * {f:.8f}, last_price = last_price * {f:.8f} "
                         f"WHERE nse_ticker = {dbstate_q(t)} AND date BETWEEN '{a}' AND '{b}' AND {gate(f)};")
            rep.append(f"  {t:<14} {a} .. {b}  x{f:.4f}  {len(fs)} rows")
            total += len(fs)
    config.SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    base = config.SCRIPTS_DIR / f"{stamp:%Y%m%d_%H%M}_ohlc_catchup"
    head = [f"-- One-time catch-up: open/high/low/last price for past bonuses and splits, generated {stamp:%Y-%m-%d %H:%M}",
            f"-- by JupyterProjects\\split_bonus\\ohlc_catchup.py, checked against {db_label}.",
            f"-- {total} rows in {len(stmts)} ranges still have open/high/low as traded around an adjusted close.",
            f"-- {left} more rows have low/high off the close but not by the expected factor (partly adjusted by hand",
            "-- before, or odd days): left alone, listed by stock at the end of the report.",
            "-- Every UPDATE tests each row (low far above close after a split), so a scaled row never passes again:",
            "-- safe to run any number of times, and on the other laptop. Run it after the split_bonus scripts.",
            "-- 1. Run the SELECT: rows still raw.  2. Run everything between /* sql updates and sql updates */.",
            "-- 3. Run the SELECT again: low_above_close drops by the rows fixed (the rest are the rows left alone).", ""]
    check = ("SELECT SUM(low_price > close_price * 1.02) AS low_above_close, SUM(high_price < close_price * 0.98) "
             "AS high_below_close FROM nse_price_history WHERE high_price > 0 AND low_price > 0 AND close_price > 0;")
    body = ["/* sql updates", "SET SQL_SAFE_UPDATES = 0;", "START TRANSACTION;"] + stmts + ["COMMIT;", "sql updates */", ""]
    base.with_suffix(".sql").write_text("\r\n".join(head + [check, ""] + body), encoding="utf-8", newline="")
    Path(str(base) + "_report.txt").write_text("\n".join(head + ["Ranges:"] + rep + ["", "Left alone (rows):"] +
        [f"  {t:<14} {n}" for t, n in sorted(left_by.items(), key=lambda x: -x[1])]) + "\n", encoding="utf-8")
    print(f"{total} rows in {len(stmts)} ranges; {left} uncertain left alone")
    print(f"SQL script: {base.with_suffix('.sql')}")
    return base


def dbstate_q(v):
    return "'" + str(v).replace("'", "''") + "'"


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
