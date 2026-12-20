"""Read-only checks against MySQL: is each bonus / split already reflected in the price tables?

The check uses the data itself, so it does not matter who adjusted what before (by hand, an old script, or this
program). nse_price_history keeps previous_close_price as NSE published it (never adjusted), so around an ex-date D
with P = last trading day before D and N = first trading day after D:

    applied(P) = close_price(P) / previous_close_price(D)        multiplier already applied to P's close
    applied(D) = close_price(D) / previous_close_price(N)        (1 when D is the latest day)
    A = applied(P) / applied(D)    ~ 1 -> not adjusted yet,   ~ m -> adjusted (m = the event's multiplier)

Later events multiply both P and D, so they cancel out. The generated SQL repeats this test before it changes
anything, which is what makes running it twice harmless.
"""
import math
from datetime import date, timedelta

import db_config
import nse

TOL_SPLIT = 0.12      # |ln A - ln m| or |ln A| within this -> clearly one state
TOL_ROW = 0.2         # daily_data_s / stock_analyst_reco row: |ln(price / old-basis level)| must be below this
MAX_DAY_MOVE = 0.25   # price move left after applying m must be smaller than this, else the ratio is doubtful


def connect():
    return db_config.get_connection()


def _rows(cur, sql, args=()):
    cur.execute(sql, args)
    return cur.fetchall()


def universe(cur):
    """NSE symbol -> (stock_universe.ticker, ticker5); an nse_code match wins over a ticker match."""
    out = {}
    for ticker, nse_code, t5 in _rows(cur, "SELECT ticker, nse_code, ticker5 FROM stock_universe"):
        if ticker:
            out.setdefault(ticker.upper(), (ticker, t5))
    for ticker, nse_code, t5 in _rows(cur, "SELECT ticker, nse_code, ticker5 FROM stock_universe"):
        if nse_code:
            out[nse_code.upper()] = (ticker, t5)
    return out


def old_symbols(cur):
    """NSE symbol -> earlier symbols (stock_universe.ticker_old) whose price history continues under it."""
    out = {}
    for ticker, nse_code, old in _rows(cur, "SELECT ticker, nse_code, ticker_old FROM stock_universe "
                                            "WHERE ticker_old IS NOT NULL AND ticker_old <> ''"):
        olds = [o.strip().upper() for o in old.replace(";", ",").split(",") if o.strip()]
        for sym in {(nse_code or ticker).upper(), ticker.upper()}:
            out[sym] = [o for o in olds if o != sym]
    return out


def split_rows(cur):
    """stock_split_probability: (ticker, date) -> dict"""
    out = {}
    for t, d, c, p, pct, done, note in _rows(cur, "SELECT ticker, date, close_price, previous_close_price, "
                                                  "day_percent_change, is_processed, note FROM stock_split_probability"):
        out[(t.upper(), d)] = {"ticker": t, "date": d, "close": c, "prev": p, "pct": pct,
                               "processed": (done or "").upper() == "YES", "note": note or ""}
    return out


def price_window(cur, symbol, ex):
    ex = date.fromisoformat(ex) if isinstance(ex, str) else ex
    return _rows(cur, "SELECT date, close_price, previous_close_price FROM nse_price_history "
                      "WHERE nse_ticker = %s AND date BETWEEN %s AND %s ORDER BY date",
                 (symbol, ex - timedelta(days=25), ex + timedelta(days=25)))


def snap(ratio):
    """Nearest clean multiplier (1/10 .. 10) to a raw price ratio, for unexplained drops."""
    clean = [1 / 10, 1 / 8, 1 / 6, 1 / 5, 1 / 4, 1 / 3, 2 / 5, 1 / 2, 3 / 5, 2 / 3, 3 / 4, 4 / 5, 5 / 6]
    best = min(clean, key=lambda c: abs(math.log(ratio / c)))
    return best if abs(math.log(ratio / best)) < 0.08 else None


def check_event(cur, ev, uni, ssp):
    """Fill ev with the price state around its ex-date. ev: dict from nse.events()."""
    m = float(ev["mult"])
    rows = price_window(cur, ev["symbol"], ev["ex_date"])
    ex = date.fromisoformat(ev["ex_date"])
    ev["ticker"], ev["ticker5"] = uni.get(ev["symbol"], (None, None))
    after = [r for r in rows if r[0] >= ex]
    before = [r for r in rows if r[0] < ex]
    if not rows:
        ev["state"] = "no NSE prices"
        return ev
    if not after:
        ev["state"] = "upcoming" if ex > date.today() - timedelta(days=3) else "no NSE prices on/after ex-date"
        return ev
    if not before:
        ev["state"] = "no NSE prices before ex-date"
        return ev
    d_row, p_row = after[0], before[-1]
    n_row = after[1] if len(after) > 1 else None
    if (d_row[0] - ex).days > 7:
        ev["state"] = "no NSE prices near ex-date"
        return ev
    D, P = d_row[0], p_row[0]
    close_p, close_d, prev_d = (float(x or 0) for x in (p_row[1], d_row[1], d_row[2]))
    raw_d = float(n_row[2]) if n_row and n_row[2] else close_d
    if min(close_p, close_d, prev_d, raw_d) <= 0:
        ev["state"] = "zero price"
        return ev
    applied_d = close_d / raw_d if n_row else 1.0
    a = (close_p / prev_d) / applied_d
    move = raw_d / prev_d                         # raw price change on the ex-date, as traded
    best = nse.choose(ev.get("cands") or [(ev["mult"], ev["note"])], move)
    if best and best[0] != ev["mult"]:               # NSE text read the other way fits the price gap better
        ev["nse_note"], ev["mult"], ev["note"] = ev["note"], best[0], best[1][:50]
        m = float(ev["mult"])
    ev.update(D=D, P=P, A=a, raw_close_d=raw_d, raw_prev_d=prev_d, raw_move=move - 1, day_move=move / m - 1)
    la, lm = math.log(a), math.log(m)
    clean = snap(move)                                # the clean ratio the price gap itself points to
    if abs(ev["day_move"]) > MAX_DAY_MOVE:
        ev["state"] = "ratio does not explain the price gap" + (f" (gap looks like x{clean:.4g})" if clean else "")
    elif clean and abs(math.log(clean / m)) > 0.01 and abs(math.log(move / clean)) < abs(math.log(move / m)) - 0.1:
        ev["state"] = f"NSE ratio x{m:.4g} does not match the price gap (looks like x{clean:.4g})"
    elif abs(la) < TOL_SPLIT:
        ev["state"] = "pending"
    elif abs(la - lm) < TOL_SPLIT:
        ev["state"] = "done"
    else:
        ev["state"] = f"partly adjusted? (applied x{a:.4g}, expected x{m:.4g})"
    ev["ssp"] = ssp.get((ev["symbol"], D))
    return ev


def accept_ratio(ev):
    """NSE's ratio confirmed by hand although the ex-date gap points elsewhere: judge the state by @a alone."""
    la, lm = math.log(ev["A"]), math.log(float(ev["mult"]))
    ev["accepted"] = ev["state"]
    if abs(la) < TOL_SPLIT:
        ev["state"] = "pending"
    elif abs(la - lm) < TOL_SPLIT:
        ev["state"] = "done"
    return ev


def rename_ratio(cur, new, old):
    """Python twin of sqlgen.rename_expr: (old last close / new first prev close) / multiplier applied at new's first day."""
    r = _rows(cur, "SELECT date, close_price, previous_close_price FROM nse_price_history WHERE nse_ticker = %s "
                   "ORDER BY date LIMIT 2", (new,))
    o = _rows(cur, "SELECT date, close_price FROM nse_price_history WHERE nse_ticker = %s ORDER BY date DESC LIMIT 1",
              (old,))
    if not r or not o or o[0][0] >= r[0][0] or not r[0][2] or not o[0][1]:
        return None
    applied_first = float(r[0][1]) / float(r[1][2]) if len(r) > 1 and r[1][2] else 1.0
    return float(o[0][1]) / float(r[0][2]) / applied_first


def old_todo(cur, ev, olds):
    """Earlier symbols whose history still needs this event's multiplier (gap of exactly 1/m at the rename)."""
    out = []
    for o in olds:
        r = rename_ratio(cur, ev["symbol"], o)
        if r and abs(math.log(r) + math.log(float(ev["mult"]))) < TOL_SPLIT:
            out.append(o)
    return out


def count_secondary(cur, ev):
    """Rows of daily_data_s / stock_analyst_reco before D still on the old basis (same test as the SQL)."""
    m = float(ev["mult"])
    # nse already adjusted -> old-basis rows sit at 1/m of the nse close; nse still pending -> at 1
    target = 0.0 if ev["state"] == "pending" else -math.log(m)
    ev["daily_todo"] = ev["reco_todo"] = 0
    if ev.get("ticker5"):
        rows = _rows(cur, "SELECT a.cmp / n.close_price FROM daily_data_s a JOIN nse_price_history n "
                          "ON n.nse_ticker = %s AND n.date = a.date WHERE a.name = %s AND a.date < %s "
                          "AND a.cmp > 0 AND n.close_price > 0", (ev["symbol"], ev["ticker5"], ev["D"]))
        ev["daily_todo"] = sum(1 for (r,) in rows if r and _old_basis(float(r), target, m))
        ev["daily_rows"] = len(rows)
    if ev.get("ticker"):
        rows = _rows(cur, "SELECT r.cmp / (SELECT n.close_price FROM nse_price_history n WHERE n.nse_ticker = %s "
                          "AND n.date <= r.date ORDER BY n.date DESC LIMIT 1) FROM stock_analyst_reco r "
                          "WHERE r.ticker = %s AND r.date < %s AND r.cmp > 0", (ev["symbol"], ev["ticker"], ev["D"]))
        vals = [float(r) for (r,) in rows if r]
        ev["reco_todo"] = sum(1 for r in vals if _old_basis(r, target, m))
    return ev


def _old_basis(ratio, target, m):
    """ratio = row price / nse close: closer to the old-basis level (target) than to the new one (target + ln m)."""
    lr = math.log(ratio)
    return abs(lr - target) < min(TOL_ROW, abs(math.log(m)) / 3)   # same band as sqlgen.row_test


def holdings(cur, ticker):
    """Rows of the portfolio tables holding this ticker (quantity / rate are not changed by the script)."""
    out = []
    for table in ("portfolio_holdings", "wealth_details"):
        n = _rows(cur, f"SELECT COUNT(*) FROM {table} WHERE ticker = %s AND quantity > 0", (ticker,))[0][0]
        if n:
            out.append(f"{table}: {n} rows")
    return out


def raw_closes(cur, symbols, start, olds=None):
    """symbol -> sorted list of (date, raw close) from start: raw close of a day = next day's previous_close_price
    (the latest day: its own close, which no later event has touched). olds: symbol -> earlier symbols, whose rows
    before the first row of the new symbol are joined in front (renamed stocks)."""
    out = {}
    if not symbols:
        return out
    olds = olds or {}
    syms = sorted(set(symbols) | {o for s in symbols for o in olds.get(s, [])})
    marks = ",".join(["%s"] * len(syms))
    rows = _rows(cur, f"SELECT nse_ticker, date, close_price, previous_close_price FROM nse_price_history "
                      f"WHERE nse_ticker IN ({marks}) AND date >= %s ORDER BY nse_ticker, date", (*syms, start))
    by = {}
    for s, d, c, p in rows:
        by.setdefault(s.upper(), []).append((d, float(c or 0), float(p or 0)))
    for s in symbols:
        lst = by.get(s, [])
        first = lst[0][0] if lst else None
        for o in olds.get(s, []):
            prev = [r for r in by.get(o, []) if first is None or r[0] < first]
            if prev and lst and lst[0][2] > 0 and prev[-1][1] > 0:
                gap = prev[-1][1] / lst[0][2]          # same stock: 1, or a clean ratio once adjusted
                if abs(math.log(gap)) > 0.25 and snap(min(gap, 1 / gap)) is None:
                    continue                           # a merger or another company: do not join
            lst = prev + lst
        lst.sort()
        series = []
        for i, (d, c, p) in enumerate(lst):
            raw = lst[i + 1][2] if i + 1 < len(lst) else c
            if raw > 0:
                series.append((d, raw))
        out[s] = series
    return out
