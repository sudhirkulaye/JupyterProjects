"""Write the MySQL Workbench script for the bonus / split events that still need work.

Every change is guarded by a test on the data, so the script can be run any number of times, on either laptop's
database, and each price is scaled once:
  nse_price_history   close, open, high, low, last x m and traded quantity / m, in one statement;
                      @go = 1 only while the close before the ex-date is still on the old basis (see dbstate.py)
  daily_data_s        updated before the NSE closes: while @go = 1 a row is scaled if its cmp is at the NSE close;
                      once NSE is done, only if its cmp still sits at 1/m of it. Same band both times (a third of
                      the gap, at most TOL_ROW), so a row scaled once never passes again; far-off cmps stay as they are
  stock_analyst_reco  same test with the NSE close on or before the report date
  stock_split_probability  row added if missing; marked YES with the NSE note only if it was not YES already
"""
import math
from datetime import datetime

from dbstate import TOL_ROW, TOL_SPLIT as TOL_NSE


def q(v):
    return "'" + str(v).replace("\\", "\\\\").replace("'", "''") + "'"


def a_expr(sym, D, P):
    """SQL scalar: multiplier applied at P divided by the one applied at D (1 = not adjusted, m = adjusted)."""
    s, d, p = q(sym), q(D), q(P)
    return (f"(SELECT (p.close_price / d.previous_close_price) / IFNULL((SELECT d.close_price / n.previous_close_price "
            f"FROM nse_price_history n WHERE n.nse_ticker = {s} AND n.date = (SELECT MIN(x.date) FROM nse_price_history x "
            f"WHERE x.nse_ticker = {s} AND x.date > {d})), 1) FROM nse_price_history p, nse_price_history d "
            f"WHERE p.nse_ticker = {s} AND p.date = {p} AND d.nse_ticker = {s} AND d.date = {d})")


def rename_expr(new, old):
    """SQL scalar: multiplier applied to the old symbol's last close / the one applied to the new symbol's first
    close (1 = consistent; 1/m = the new symbol was adjusted and the old history not)."""
    n, o = q(new), q(old)
    return (f"(SELECT (o.close_price / f.previous_close_price) / IFNULL((SELECT f.close_price / n.previous_close_price "
            f"FROM nse_price_history n WHERE n.nse_ticker = {n} AND n.date = (SELECT MIN(x.date) FROM nse_price_history x "
            f"WHERE x.nse_ticker = {n} AND x.date > f.date)), 1) FROM nse_price_history o, nse_price_history f "
            f"WHERE o.nse_ticker = {o} AND o.date = (SELECT MAX(y.date) FROM nse_price_history y WHERE y.nse_ticker = {o}) "
            f"AND f.nse_ticker = {n} AND f.date = (SELECT MIN(z.date) FROM nse_price_history z WHERE z.nse_ticker = {n}))")


def _frac(m):
    return f"{m.numerator} / {m.denominator}"


def price_set(m):
    """SET list for nse_price_history: every price column x m, traded quantity / m (traded value and
    previous_close_price stay as traded: previous_close_price is what tells an adjusted row from a raw one)."""
    f, inv = _frac(m), f"{m.denominator} / {m.numerator}"
    return (f"close_price = close_price * {f}, open_price = open_price * {f}, high_price = high_price * {f}, "
            f"low_price = low_price * {f}, last_price = last_price * {f}, "
            f"total_traded_quantity = ROUND(total_traded_quantity * {inv})")


def row_test(r, m):
    """SQL test for a daily_data_s / stock_analyst_reco row, run BEFORE the NSE update of the same event.
    While @go = 1 the old-basis rows sit at the NSE close (ratio 1); once NSE is done (@go = 0) they sit at 1/m
    of it. Both tests use the same band (a third of the gap between the two bases, at most TOL_ROW), so a row
    scaled on one run can never pass the test again on a later run."""
    f, inv = _frac(m), f"{m.denominator} / {m.numerator}"
    tight = f"{min(TOL_ROW, abs(math.log(float(m))) / 3):.4f}"
    return (f"((@go = 1 AND ABS(LN({r})) < {tight}) OR "
            f"(@go = 0 AND ABS(LN({r}) - LN({inv})) < {tight}))")


def event_block(i, ev):
    m = ev["mult"]
    s, D = ev["symbol"], ev["D"]
    f, inv = _frac(m), f"{m.denominator} / {m.numerator}"
    lines = [f"-- [{i}] {s}  {ev['note']}  ex {D}  closes before it x {f}"
             f"  (ex-day move after the ratio {ev['day_move']:+.1%})"]
    pct = ev["raw_close_d"] / ev["raw_prev_d"] - 1
    lines.append(f"INSERT IGNORE INTO stock_split_probability (ticker, date, close_price, previous_close_price, "
                 f"day_percent_change, is_processed, note) VALUES ({q(s)}, {q(D)}, {ev['raw_close_d']:.3f}, "
                 f"{ev['raw_prev_d']:.3f}, {pct:.4f}, 'NO', '');")
    lines.append(f"SET @a := {a_expr(s, D, ev['P'])};")
    lines.append(f"SET @go := IF(@a > 0 AND ABS(LN(@a)) < {TOL_NSE} AND ABS(LN(@a)) < ABS(LN(@a) - LN({f})), 1, 0);")
    if ev.get("ticker5"):
        lines.append(f"UPDATE daily_data_s a JOIN nse_price_history n ON n.nse_ticker = {q(s)} AND n.date = a.date "
                     f"SET a.cmp = a.cmp * {f} WHERE a.name = {q(ev['ticker5'])} AND a.date < {q(D)} AND a.cmp > 0 "
                     f"AND n.close_price > 0 AND {row_test('a.cmp / n.close_price', m)};")
    if ev.get("ticker"):
        near = (f"(SELECT n.close_price FROM nse_price_history n WHERE n.nse_ticker = {q(s)} AND n.date <= r.date "
                f"ORDER BY n.date DESC LIMIT 1)")
        lines.append(f"UPDATE stock_analyst_reco r SET r.cmp = r.cmp * {f}, r.target = r.target * {f} "
                     f"WHERE r.ticker = {q(ev['ticker'])} AND r.date < {q(D)} AND r.cmp > 0 "
                     f"AND {row_test('r.cmp / ' + near, m)};")
    lines.append(f"UPDATE nse_price_history SET {price_set(m)} "
                 f"WHERE nse_ticker = {q(s)} AND date < {q(D)} AND @go = 1;")
    for old in ev.get("old_todo", []):             # renamed stock: history under the earlier symbol moves too,
        lines.append(f"SET @r := {rename_expr(s, old)};")   # while it is still 1/m away from the new symbol's
        lines.append(f"UPDATE nse_price_history SET {price_set(m)} "
                     f"WHERE nse_ticker = {q(old)} AND date < {q(D)} AND ABS(LN(@r) + LN({f})) < {TOL_NSE};")
    lines.append(f"UPDATE stock_split_probability SET is_processed = 'YES', note = {q(ev['note'])} "
                 f"WHERE ticker = {q(s)} AND date = {q(D)} AND is_processed <> 'YES';")
    return "\n".join(lines)


def check_query(evs):
    parts = []
    for ev in evs:
        m = ev["mult"]
        a = a_expr(ev["symbol"], ev["D"], ev["P"])
        parts.append(f"SELECT {q(ev['symbol'])} AS symbol, {q(ev['D'])} AS ex_date, {q(ev['note'])} AS action, "
                     f"{float(m):.6f} AS multiplier, {a} AS applied")
    if not parts:
        return ""
    return ("SELECT c.*, CASE WHEN ABS(LN(c.applied) - LN(c.multiplier)) < 0.12 THEN 'adjusted' "
            "WHEN ABS(LN(c.applied)) < 0.12 THEN 'NOT adjusted' ELSE 'check' END AS state FROM (\n  "
            + "\n  UNION ALL ".join(parts) + "\n) c;")


def write_script(path, todo, report_lines, db_label):
    now = datetime.now()
    out = [f"-- Bonus / split adjustments generated {now:%Y-%m-%d %H:%M} by JupyterProjects\\split_bonus "
           f"(checked against {db_label})",
           "--",
           "-- 1. Run the SELECT below: 'NOT adjusted' rows are the ones this script will fix.",
           "-- 2. Select everything between the /* sql updates and the closing */ lines (not the comment lines) and",
           "--    run it. Every UPDATE tests the data first, so running it again (or on the other laptop's",
           "--    database) changes only what is still on the old basis: nothing is scaled twice.",
           "-- 3. Run the SELECT again: every row should say 'adjusted'.",
           "-- nse_price_history: close, open, high, low and last price x ratio, traded quantity / ratio (traded value and previous_close_price stay as traded).",
           "--"]
    out += ["-- " + l for l in report_lines]
    out += ["", check_query(todo), "", "/* sql updates", "SET SQL_SAFE_UPDATES = 0;", "START TRANSACTION;", ""]
    for i, ev in enumerate(todo, 1):
        out += [event_block(i, ev), ""]
    out += ["COMMIT;", "sql updates */", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    return path
